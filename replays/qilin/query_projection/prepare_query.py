"""Freeze mature supervised pairs and incrementally reuse the audited E5 cache."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
from run_pb_r2s10_downstream_query_audit import candidate_set


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def text_hash(values):return hashlib.sha256(json.dumps(values,ensure_ascii=False).encode()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    inst_path=ROOT/'data/processed/pb_r2s10_query_suggestion_instances.parquet'
    pred_path=ROOT/'data/processed/pb_r2s10_query_suggestion_predictions.parquet'
    full=pd.read_parquet(inst_path);old=pd.read_parquet(pred_path);oldtest=full[full.split.eq('test')].reset_index(drop=True)
    keys=['user_idx','anchor_event_id','search_event_id'];pd.testing.assert_frame_equal(old[keys],oldtest[keys],check_dtype=False)
    val_start=float(full[full.split.eq('validation')].anchor_time.min());test_start=float(oldtest.anchor_time.min())
    mature=(full.split.eq('train')&(full.search_time<val_start)) | (full.split.eq('validation')&(full.search_time<test_start)) | full.split.eq('test')
    f=full[mature].reset_index(drop=True);train=f[f.split.eq('train')]
    assert (train.search_time<val_start).all()
    assert (f[f.split.eq('validation')].search_time<test_start).all()
    assert len(f[f.split.eq('test')])==1504
    counts=Counter(train.true_query);popular=[q for q,_ in counts.most_common()];vocab=sorted(counts)
    rng=random.Random(20260617);candidate_lists=[];ti=0
    for _,row in f.iterrows():
        if row.split=='train':candidate_lists.append([row.true_query])
        elif row.split=='validation':candidate_lists.append(candidate_set(row,popular,vocab,rng)[0])
        else:
            candidate_lists.append(list(old.iloc[ti].candidate_queries));ti+=1
    queries=sorted(set(str(q) for cs in candidate_lists for q in cs));qmap={q:i for i,q in enumerate(queries)}
    ids=set(int(n) for row in f.slate_note_ids for n in row)
    notes={}
    for path in sorted((Path(os.environ['QILIN_SNAPSHOT'])/'notes').glob('train-*.parquet')):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=10000,columns=['note_idx','note_title','note_content']):
            b=batch.to_pandas();b=b[b.note_idx.isin(ids)]
            for row in b.itertuples(index=False):
                notes[int(row.note_idx)]=f"{'' if row.note_title is None else str(row.note_title)} {'' if row.note_content is None else str(row.note_content)[:360]}"
    note_ids=sorted(notes);nmap={n:i for i,n in enumerate(note_ids)}
    cache=ROOT/'data/processed/pb_r2s62_semantic_query_swap/full'
    oq=sorted(set(str(q) for cs in old.candidate_queries for q in cs))
    old_ids=sorted(set(int(n) for row in oldtest.slate_note_ids for n in row) & set(notes))
    qmeta=json.loads((cache/'query.json').read_text());nmeta=json.loads((cache/'note.json').read_text())
    assert text_hash(['query: '+q for q in oq])==qmeta['text_sha256']
    assert text_hash(['passage: '+notes[n] for n in old_ids])==nmeta['text_sha256']
    assert qmeta['model_sha256']==nmeta['model_sha256']
    qm=np.load(cache/'query.npy',mmap_mode='r');nm=np.load(cache/'note.npy',mmap_mode='r')
    assert qm.shape==(len(oq),768) and nm.shape==(len(old_ids),768)
    qarr=np.zeros((len(queries),768),dtype='float32');narr=np.zeros((len(note_ids),768),dtype='float32')
    qknown=set();nknown=set()
    for i,q in enumerate(oq):
        if q in qmap:qarr[qmap[q]]=qm[i];qknown.add(q)
    for i,n in enumerate(old_ids):narr[nmap[n]]=nm[i];nknown.add(n)
    missing=[]
    for q in queries:
        if q not in qknown:missing.append({'kind':'query','index':qmap[q],'text':'query: '+q})
    for n in note_ids:
        if n not in nknown:missing.append({'kind':'note','index':nmap[n],'text':'passage: '+notes[n]})
    np.save(a.out/'query.npy',qarr);np.save(a.out/'note.npy',narr)
    with (a.out/'missing_texts.jsonl').open('w') as out:
        for row in missing:out.write(json.dumps(row,ensure_ascii=False)+'\n')
    slate=np.full((len(f),20),-1,dtype='int64');candidates=np.full((len(f),50),-1,dtype='int64')
    for i,row in f.iterrows():
        ns=[nmap[int(n)] for n in row.slate_note_ids[:20] if int(n) in nmap]
        assert ns;slate[i,:len(ns)]=ns
        cs=[qmap[q] for q in candidate_lists[i]];candidates[i,:len(cs)]=cs
    test_indices=np.flatnonzero(f.split.eq('test'))
    donors=old.shuffled_context_source_index.to_numpy(dtype='int64')
    assert len(np.unique(donors))==1504 and np.all(donors!=np.arange(1504))
    swap=np.array([qmap.get(q,-1) if q else -1 for q in f.same_user_swap_query],dtype='int64')
    assert int((swap[test_indices]>=0).sum())==1023
    assert (f.loc[swap>=0,'same_user_swap_time']<f.loc[swap>=0,'anchor_time']).all()
    np.savez_compressed(a.out/'pairs.npz',slate=slate,candidates=candidates,
        query=np.array([qmap[q] for q in f.true_query]),split=np.array([{'train':0,'validation':1,'test':2}[s] for s in f.split]),
        swap=swap,user=f.user_idx.to_numpy(),anchor=f.anchor_event_id.to_numpy(),search=f.search_event_id.to_numpy(),
        anchor_time=f.anchor_time.to_numpy(),search_time=f.search_time.to_numpy(),
        test_donor=test_indices[donors],recent_rr=old.user_recent_query_rr.to_numpy(),
        frozen_rr=pd.read_csv(cache/'scores.csv').e5_rr.to_numpy())
    report={'status':'PARTIAL_EMBEDDINGS_READY','source_sha256':digest(Path(__file__)),
        'original_split_counts':full.split.value_counts().to_dict(),'mature_split_counts':f.split.value_counts().to_dict(),
        'cutoffs':{'train_target_before':val_start,'validation_target_before':test_start},
        'pairs_sha256':digest(a.out/'pairs.npz'),'instances_sha256':digest(inst_path),'test_predictions_sha256':digest(pred_path),
        'test_targets':len(test_indices),'test_swaps':1023,'queries':len(queries),'notes':len(note_ids),
        'reused_queries':len(qknown),'reused_notes':len(nknown),'missing_texts':len(missing),
        'query_cache_sha256':digest(cache/'query.npy'),'note_cache_sha256':digest(cache/'note.npy'),
        'model_sha256':qmeta['model_sha256'],'max_tokens':512,'pooling':'masked mean then L2 normalize',
        'missing_texts_sha256':digest(a.out/'missing_texts.jsonl'),
        'arrays_sha256':{name:digest(a.out/name) for name in ['query.npy','note.npy']}}
    (a.out/'INPUTS.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
