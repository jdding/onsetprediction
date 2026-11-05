"""Complete missing frozen E5 rows only, with verified resumable progress."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def save_json(p,d):
    tmp=p.with_suffix('.partial.json');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(p)


def load_rows(path):
    # Text can contain Unicode paragraph separators; only literal newlines delimit JSONL.
    with path.open() as f:return [json.loads(line) for line in f if line.strip()]


def encode(model,tokenizer,texts,device):
    enc=tokenizer(texts,padding=True,truncation=True,max_length=512,return_tensors='pt')
    enc={k:v.to(device) for k,v in enc.items()}
    with torch.no_grad():
        last=model(**enc).last_hidden_state;mask=enc['attention_mask'].unsqueeze(-1).float()
        pooled=(last*mask).sum(1)/mask.sum(1).clamp_min(1.)
        result=torch.nn.functional.normalize(pooled,p=2,dim=1)
    return result.cpu().numpy()


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--batch-size',type=int,default=32);p.add_argument('--canary-only',action='store_true')
    p.add_argument('--stop-after-rows',type=int)
    args=p.parse_args();torch.set_num_threads(4)
    meta=json.loads((args.data/'INPUTS.json').read_text());identity={'source':digest(Path(__file__)),
        'missing_texts':digest(args.data/'missing_texts.jsonl'),'inputs':digest(args.data/'INPUTS.json'),
        'model':{name:digest(args.model/name) for name in ['model.safetensors','config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt']}}
    for name,h in identity['model'].items():assert h==meta['model_sha256'][name],name
    state_path=args.data/'ENCODING_PROGRESS.json'
    progress=json.loads(state_path.read_text()) if state_path.exists() else {'identity':identity,'done':0}
    assert progress['identity']==identity
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModel.from_pretrained(args.model,local_files_only=True,attn_implementation='eager').to(args.device).eval()
    canary=json.loads((args.data/'canary.json').read_text());expected=np.load(args.data/'canary.npy')
    start=time.time();actual=encode(model,tokenizer,canary,args.device);elapsed=time.time()-start
    error=float(np.max(np.abs(expected-actual)));assert error<1e-4,error
    rows=load_rows(args.data/'missing_texts.jsonl')
    long_texts=[r['text'] for r in rows if r['kind']=='note'][:args.batch_size]
    st=time.time();probe=encode(model,tokenizer,long_texts,args.device);long_elapsed=time.time()-st
    assert np.isfinite(probe).all()
    canary_result={'status':'PASS','max_abs_error':error,'n':len(canary),'elapsed_sec':elapsed,
        'note_batch_size':len(long_texts),'note_batch_sec':long_elapsed,
        'projected_encoding_sec':len(rows)/len(long_texts)*long_elapsed,
        'peak_vram_bytes':torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else 0,
        'torch':torch.__version__,'input_identity':identity,'method':'fp32, eager attention, masked mean, normalized; cached MPS rows versus current device'}
    save_json(args.data/'ENCODING_CANARY.json',canary_result);print(json.dumps(canary_result),flush=True)
    if args.canary_only:return
    arrays={k:np.load(args.data/(k+'.npy'),mmap_mode='r+') for k in ['query','note']}
    if progress['done']==0:
        for k in arrays:assert digest(args.data/(k+'.npy'))==meta['arrays_sha256'][k+'.npy']
    for at in range(progress['done'],len(rows),args.batch_size):
        batch=rows[at:at+args.batch_size];v=encode(model,tokenizer,[x['text'] for x in batch],args.device)
        assert np.isfinite(v).all() and np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-4)
        for row,value in zip(batch,v):arrays[row['kind']][row['index']]=value
        stop=args.stop_after_rows and at+args.batch_size>=args.stop_after_rows
        if at//args.batch_size%20==0 or at+args.batch_size>=len(rows) or stop:
            for a in arrays.values():a.flush()
            progress={'identity':identity,'done':min(at+args.batch_size,len(rows))};save_json(state_path,progress)
            print(json.dumps({'encoded':progress['done'],'total':len(rows),'elapsed_sec':time.time()-start}),flush=True)
        if stop:return
    for name,a in arrays.items():
        assert np.isfinite(a).all() and np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-4),name
        a.flush()
    save_json(args.data/'EMBEDDINGS_COMPLETE.json',{'status':'PASS','identity':identity,'rows_encoded':len(rows),
        'elapsed_sec':time.time()-start,'sha256':{k:digest(args.data/(k+'.npy')) for k in arrays}})


if __name__=='__main__':main()
