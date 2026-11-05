#!/usr/bin/env python3
"""E5 scoring on the frozen R10 query pools and same-user swaps; no fitting."""
from __future__ import annotations
import argparse, hashlib, json, time, os
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from frozen_e5_encoder import E5TransformersEncoder
from run_pb_r2s10_downstream_query_audit import average_tie_rank, cluster_ci, cluster_mean
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write_json(p, value):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,indent=2)+"\n")

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/processed/pb_r2s62_semantic_query_swap'
REPORT=ROOT/'reports/review_followup_20261028'
PRED=ROOT/'data/processed/pb_r2s10_query_suggestion_predictions.parquet'
INST=ROOT/'data/processed/pb_r2s10_query_suggestion_instances.parquet'
NOTES=Path(os.environ['QILIN_SNAPSHOT'])/'notes'
MODEL=Path(os.environ['E5_MODEL'])
KEYS=['user_idx','anchor_event_id','search_event_id']

def load_inputs():
    old=pd.read_parquet(PRED)
    instances=pd.read_parquet(INST)
    test=instances[instances.split.eq('test')].reset_index(drop=True)
    pd.testing.assert_frame_equal(old[KEYS],test[KEYS],check_dtype=False)
    assert len(old)==1504 and old.has_same_user_swap.sum()==1023
    assert all(len(x)==50 and len(set(x))==50 for x in old.candidate_queries)
    assert all(q in cs for q,cs in zip(old.true_query,old.candidate_queries))
    swap=test[test.same_user_swap_query.ne('')]
    assert (swap.same_user_swap_time<swap.anchor_time).all()
    assert (test.search_time>test.anchor_time).all() and (test.time_to_search<=28800).all()
    donor=old.shuffled_context_source_index.to_numpy(dtype=int)
    assert len(set(donor))==len(test) and np.all(donor!=np.arange(len(test)))
    return old,test,instances

def note_texts(ids):
    result={}
    for p in sorted(NOTES.glob('train-*.parquet')):
        for batch in pq.ParquetFile(p).iter_batches(batch_size=10000,columns=['note_idx','note_title','note_content']):
            f=batch.to_pandas(); f=f[f.note_idx.isin(ids)]
            for r in f.itertuples(index=False):
                title='' if r.note_title is None else str(r.note_title)
                content='' if r.note_content is None else str(r.note_content)[:360]
                result[int(r.note_idx)]=f'{title} {content}'
    if not result: raise RuntimeError('no matched note texts')
    return result

def encoded(model, texts, path, meta, batch_size):
    text_hash=hashlib.sha256(json.dumps(texts,ensure_ascii=False).encode()).hexdigest()
    identity={'text_sha256':text_hash,**meta}
    if path.exists() and path.with_suffix('.json').exists():
        if json.loads(path.with_suffix('.json').read_text())!=identity:raise RuntimeError('embedding cache identity mismatch')
        return np.load(path)
    partial=path.with_suffix('.partial.npy');progress=path.with_suffix('.progress.json')
    if partial.exists() and progress.exists():
        state=json.loads(progress.read_text())
        if state['identity']!=identity:raise RuntimeError('partial embedding cache identity mismatch')
        begin=state['done'];result=np.lib.format.open_memmap(partial,mode='r+')
        assert result.shape==(len(texts),model.dim)
    else:
        begin=0;result=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=(len(texts),model.dim))
    for start in range(begin,len(texts),batch_size):
        result[start:start+batch_size]=model.encode_batch(texts[start:start+batch_size])
        if (start-begin)%(batch_size*20)==0:
            result.flush();write_json(progress,{'identity':identity,'done':min(start+batch_size,len(texts))})
            if model.device.type=='mps':torch.mps.synchronize();torch.mps.empty_cache()
            print(json.dumps({'encoding':path.name,'done':min(start+batch_size,len(texts)),'total':len(texts)}),flush=True)
    if not np.isfinite(result).all() or not np.allclose(np.linalg.norm(result,axis=1),1,atol=1e-4): raise RuntimeError('invalid embeddings')
    result.flush();del result
    partial.replace(path);write_json(path.with_suffix('.json'),identity)
    return np.load(path)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--device',default='mps',choices=['cpu','mps','cuda']);ap.add_argument('--batch-size',type=int,default=8);a=ap.parse_args()
    torch.set_num_threads(4)
    old,test,instances=load_inputs();count=3 if a.smoke else len(test)
    active=test.iloc[:count]
    donors=old.shuffled_context_source_index.iloc[:count].to_numpy(dtype=int)
    ids=set(int(n) for row in pd.concat([active,test.iloc[donors]]).slate_note_ids for n in row)
    texts=note_texts(ids);note_ids=sorted(texts)
    queries=sorted(set(str(q) for pool in old.candidate_queries.iloc[:count] for q in pool))
    assert all(any(int(n) in texts for n in row) for row in pd.concat([active,test.iloc[donors]]).slate_note_ids)
    out=OUT/('smoke' if a.smoke else 'full');out.mkdir(parents=True,exist_ok=True)
    model_files={p.name:digest(p) for p in MODEL.iterdir() if p.is_file() and (p.suffix in ['.json','.safetensors','.bin','.txt'])}
    meta={'model_path':str(MODEL),'model_sha256':model_files,'pooling':'masked_mean_l2_normalized','max_tokens':512,'text':'title plus first360 content characters'}
    started=time.time();encoder=E5TransformersEncoder(str(MODEL),batch_size=a.batch_size,device=a.device)
    qmat=encoded(encoder,['query: '+q for q in queries],out/'query.npy',meta,a.batch_size)
    nmat=encoded(encoder,['passage: '+texts[n] for n in note_ids],out/'note.npy',meta,a.batch_size)
    qmap={q:i for i,q in enumerate(queries)};nmap={n:i for i,n in enumerate(note_ids)}
    results=[]
    for i,row in active.iterrows():
        cs=list(old.iloc[i].candidate_queries);qs=qmat[[qmap[q] for q in cs]]
        def score_slate(slate):
            idx=[nmap[int(n)] for n in slate if int(n) in nmap]
            return (qs @ nmat[idx].T).max(axis=1)
        actual=score_slate(row.slate_note_ids); shuffled=score_slate(test.iloc[donors[i]].slate_note_ids)
        true=cs.index(row.true_query); scores=dict(zip(cs,map(float,actual))); shscores=dict(zip(cs,map(float,shuffled)))
        record={k:int(row[k]) for k in KEYS}
        record.update(e5_rr=1/average_tie_rank(scores,row.true_query),e5_shuffled_rr=1/average_tie_rank(shscores,row.true_query),
            recent_rr=float(old.iloc[i].user_recent_query_rr),lexical_rr=float(old.iloc[i].slate_text_retrieval_rr),
            e5_true_score=float(actual[true]),e5_swap_delta=np.nan)
        if row.same_user_swap_query:
            assert row.same_user_swap_query in cs
            record['e5_swap_delta']=float(actual[true]-actual[cs.index(row.same_user_swap_query)])
        results.append(record)
    f=pd.DataFrame(results); f['e5_vs_recent']=f.e5_rr-f.recent_rr;f['e5_vs_shuffle']=f.e5_rr-f.e5_shuffled_rr
    f.to_csv(out/'scores.csv',index=False)
    summary={}
    for col in ['e5_vs_recent','e5_vs_shuffle','e5_swap_delta']:
        eligible=f.dropna(subset=[col]);summary[col]={'n':len(eligible),'users':int(eligible.user_idx.nunique()),'user_macro_mean':cluster_mean(eligible,col),'ci95':list(cluster_ci(eligible,col)), 'row_mean':float(eligible[col].mean())}
    if not a.smoke:assert summary['e5_swap_delta']['n']==1023
    report={'status':'SMOKE_PASS_NON_CLAIM_BEARING' if a.smoke else 'RUN_COMPLETE','model':meta,'cohort_sha256':{str(PRED):digest(PRED),str(INST):digest(INST)},'source_sha256':digest(Path(__file__)),
        'elapsed_sec':time.time()-started,'query_count':len(queries),'note_count':len(note_ids),'missing_note_ids':len(ids-set(note_ids)),
        'ranking_row_mean_mrr':{c:float(f[c].mean()) for c in ['e5_rr','e5_shuffled_rr','recent_rr','lexical_rr']},
        'contrasts':summary,'bootstrap':'2000 user-macro resamples seed20260617, fixed encoder and scores; same as R10',
        'scope':'existing E5-base-v2 encoder; not a test of all semantic encoders or causal triggering',
        'score_file':str(out/'scores.csv')}
    write_json(REPORT/('R62_SMOKE.json' if a.smoke else 'R62_SEMANTIC_QUERY_SWAP.json'),report)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
