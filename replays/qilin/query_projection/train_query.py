"""A shared linear E5 projection, fitted only on mature training pairs."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEEDS=[20261028,20261029,20261030]
LEARNING_RATES=[1e-3,1e-4]


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def save_json(path,value):
    tmp=path.with_suffix('.partial.json');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def save_state(path,state):
    tmp=path.with_suffix('.partial.pt')
    with tmp.open('wb') as out:torch.save(state,out);out.flush();os.fsync(out.fileno())
    tmp.replace(path)


def cpu_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


class Projection(nn.Module):
    def __init__(self,dim=768,width=128):
        super().__init__();self.linear=nn.Linear(dim,width,bias=False)
    def forward(self,x):return F.normalize(self.linear(x),dim=-1)


def contrastive_loss(model,q,n,query,slate,temperature=.07):
    mask=slate.ge(0);assert mask.any(1).all()
    qs=model(q[query]);ns=model(n[slate.clamp_min(0)])
    scores=torch.einsum('bmd,qd->bqm',ns,qs).masked_fill(~mask[:,None,:],-torch.inf).amax(-1)/temperature
    positive=query[:,None].eq(query[None,:])
    return (torch.logsumexp(scores,dim=1)-torch.logsumexp(scores.masked_fill(~positive,-torch.inf),dim=1)).mean()


def reciprocal_rank(scores):
    # Candidate zero is the true query; midpoint ranks preserve the frozen rule.
    true=scores[:,0:1]
    return 1/(1+(scores>true).sum(1)+.5*((scores==true).sum(1)-1))


@torch.no_grad()
def score_rows(model,q,n,data,indices,slates=None):
    result=[];model.eval()
    for begin in range(0,len(indices),64):
        ix=indices[begin:begin+64]
        slate=data['slate'][ix] if slates is None else slates[begin:begin+64]
        cs=data['candidates'][ix];assert np.all(cs>=0)
        st=torch.as_tensor(slate,device=q.device);ct=torch.as_tensor(cs,device=q.device)
        mask=st.ge(0);assert mask.any(1).all()
        ns=model(n[st.clamp_min(0)]);qs=model(q[ct])
        values=torch.einsum('bcd,bmd->bcm',qs,ns).masked_fill(~mask[:,None,:],-torch.inf).amax(-1)
        result.append(values.cpu().numpy())
    return np.concatenate(result)


def user_mean(user,values):
    units,ix=np.unique(user,return_inverse=True)
    return float(np.mean(np.bincount(ix,weights=values)/np.bincount(ix)))


def fit(model,q,n,data,run_dir,identity,epochs=20,patience=4,stop_after_epoch=None):
    run_dir.mkdir(parents=True,exist_ok=True);path=run_dir/'last.pt'
    opt=torch.optim.AdamW(model.parameters(),lr=identity['lr'],weight_decay=1e-4)
    rng=np.random.default_rng(identity['seed']);start_epoch=0;best=-np.inf;stale=0;best_weights=None;trace=[];best_epoch=0
    if path.exists():
        s=torch.load(path,map_location=q.device,weights_only=False);assert s['identity']==identity
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);rng.bit_generator.state=s['rng']
        start_epoch=s['epoch'];best=s['best'];stale=s['stale'];best_weights=s['best_weights'];trace=s['trace'];best_epoch=s['best_epoch']
    train=np.flatnonzero(data['split']==0);valid=np.flatnonzero(data['split']==1)
    assert len(train) and len(valid)
    for epoch in range(start_epoch,epochs):
        if stale>=patience:break
        model.train();order=rng.permutation(train);loss_sum=0.
        for begin in range(0,len(order),32):
            rows=order[begin:begin+32]
            query=torch.as_tensor(data['query'][rows],device=q.device)
            slate=torch.as_tensor(data['slate'][rows],device=q.device)
            opt.zero_grad(set_to_none=True);loss=contrastive_loss(model,q,n,query,slate)
            assert torch.isfinite(loss);loss.backward();opt.step();loss_sum+=float(loss)*len(rows)
        scores=score_rows(model,q,n,data,valid);rr=reciprocal_rank(scores)
        metric=user_mean(data['user'][valid],rr)
        if metric>best:
            best=metric;stale=0;best_weights=cpu_state(model);best_epoch=epoch+1
        else:stale+=1
        trace.append({'epoch':epoch+1,'train_loss':loss_sum/len(train),'validation_user_mrr':metric})
        save_state(path,{'identity':identity,'model':cpu_state(model),'optimizer':opt.state_dict(),
            'rng':rng.bit_generator.state,'epoch':epoch+1,'best':best,'stale':stale,'best_epoch':best_epoch,
            'best_weights':best_weights,'trace':trace})
        print(json.dumps({'seed':identity['seed'],'lr':identity['lr'],**trace[-1]}),flush=True)
        if stop_after_epoch and epoch+1>=stop_after_epoch:return None
    model.load_state_dict(best_weights)
    save_state(run_dir/'best.pt',{'identity':identity,'model':best_weights,'selected_epoch':best_epoch,'validation_user_mrr':best})
    receipt={'status':'FIT_COMPLETE','identity':identity,'selected_epoch':best_epoch,'epochs':len(trace),
             'validation_user_mrr':best,'best_sha256':digest(run_dir/'best.pt'),'last_sha256':digest(path),'trace':trace}
    save_json(run_dir/'complete.json',receipt);return receipt


def bootstrap_users(users,values,seed=20260617):
    units,ix=np.unique(users,return_inverse=True)
    # values: seeds by targets; user means first, seed mean within each draw.
    means=np.stack([np.bincount(ix,weights=v)/np.bincount(ix) for v in values])
    rng=np.random.default_rng(seed);draws=np.empty(2000)
    for i in range(2000):draws[i]=means[:,rng.integers(len(units),size=len(units))].mean()
    return {'mean':float(means.mean()),'per_seed':means.mean(1).tolist(),'ci95':np.quantile(draws,[.025,.975]).tolist(),'users':len(units)}


def verify_frozen_baseline(folder,data,test):
    q=np.load(folder/'query.npy',mmap_mode='r');n=np.load(folder/'note.npy',mmap_mode='r');scores=[]
    canonical=json.loads((folder/'FROZEN_BASELINE_CANONICAL.json').read_text())
    assert canonical['status']=='PASS' and canonical['canonical_rr_max_error']<1e-12
    assert digest(folder/'pairs.npz')==canonical['pairs_sha256']
    reference=folder/'FROZEN_BASELINE_CANONICAL.npz'
    assert digest(reference)==canonical['canonical_score_sha256']
    for name,values,ids in [('query',q,np.unique(data['candidates'][test])),('note',n,np.unique(data['slate'][test]))]:
        ids=ids[ids>=0]
        assert hashlib.sha256(np.ascontiguousarray(values[ids]).tobytes()).hexdigest()==canonical['test_vector_sha256'][name]
    for row in test:
        ids=data['slate'][row];ids=ids[ids>=0]
        values=(q[data['candidates'][row]]@n[ids].T).max(axis=1)
        scores.append(values)
    scores=np.stack(scores);rr=reciprocal_rank(scores)
    with np.load(reference) as r:
        np.testing.assert_allclose(r['rr'],data['frozen_rr'],rtol=0,atol=1e-12)
        score_error=float(np.max(np.abs(scores-r['score'])))
        np.testing.assert_allclose(scores,r['score'],rtol=0,atol=1e-6)
    save_json(folder/'FROZEN_BASELINE_VERIFIED.json',{'status':'PASS','targets':len(test),
        'canonical_rr_max_error':canonical['canonical_rr_max_error'],'test_vector_hashes':'exact match',
        'native_score_max_error':score_error,'native_rr_changed':int((np.abs(rr-data['frozen_rr'])>1e-12).sum()),
        'scope':'Canonical archived ranks verified; native BLAS can split exact fp32 ties. No model selection uses frozen ranks.'})


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda');args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    complete=json.loads((args.data/'EMBEDDINGS_COMPLETE.json').read_text())
    assert complete['status']=='PASS'
    hashes={name:digest(args.data/name) for name in ['pairs.npz','query.npy','note.npy']}
    for name in ['query','note']:assert hashes[name+'.npy']==complete['sha256'][name]
    meta=json.loads((args.data/'INPUTS.json').read_text());assert hashes['pairs.npz']==meta['pairs_sha256']
    with np.load(args.data/'pairs.npz') as z:data=dict(z)
    train=data['split']==0;valid=data['split']==1;test=np.flatnonzero(data['split']==2)
    assert len(test)==1504 and (data['swap'][test]>=0).sum()==1023
    assert np.all(data['search_time'][train]<meta['cutoffs']['train_target_before'])
    assert np.all(data['search_time'][valid]<meta['cutoffs']['validation_target_before'])
    assert np.all(data['candidates'][test,0]==data['query'][test])
    verify_frozen_baseline(args.data,data,test)
    q=torch.as_tensor(np.load(args.data/'query.npy'),device=args.device)
    n=torch.as_tensor(np.load(args.data/'note.npy'),device=args.device)
    identity={'source_sha256':digest(Path(__file__)),'inputs':hashes,'dimension':128,'temperature':.07,
              'runtime':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__}}
    selected=[]
    for seed in SEEDS:
        candidates=[]
        for lr in LEARNING_RATES:
            torch.manual_seed(seed);model=Projection().to(args.device);folder=args.out/f'seed{seed}_lr{lr}'
            receipt=fit(model,q,n,data,folder,{**identity,'seed':seed,'lr':lr})
            candidates.append((receipt['validation_user_mrr'],lr,folder,receipt))
        chosen=max(candidates,key=lambda x:x[0]);selected.append(chosen)
    actual=[];shuffled=[];margins=[];selected_info=[]
    for seed,(_,lr,folder,receipt) in zip(SEEDS,selected):
        model=Projection().to(args.device)
        state=torch.load(folder/'best.pt',map_location=args.device,weights_only=False)
        assert digest(folder/'best.pt')==receipt['best_sha256'];model.load_state_dict(state['model'])
        scores=score_rows(model,q,n,data,test)
        swap_scores=score_rows(model,q,n,data,test,slates=data['slate'][data['test_donor']])
        a=reciprocal_rank(scores);s=reciprocal_rank(swap_scores);delta=np.full(len(test),np.nan)
        for i,row in enumerate(test):
            if data['swap'][row]>=0:
                ix=np.flatnonzero(data['candidates'][row]==data['swap'][row]);assert len(ix)==1
                delta[i]=scores[i,0]-scores[i,ix[0]]
        np.savez_compressed(args.out/f'seed{seed}_scores.npz',user=data['user'][test],anchor=data['anchor'][test],search=data['search'][test],
            score=scores,shuffled_score=swap_scores,rr=a,shuffled_rr=s,swap_delta=delta,recent_rr=data['recent_rr'])
        actual.append(a);shuffled.append(s);margins.append(delta)
        selected_info.append({'seed':seed,'lr':lr,'selected_epoch':receipt['selected_epoch'],'validation_user_mrr':receipt['validation_user_mrr'],
                              'checkpoint_sha256':receipt['best_sha256'],'score_sha256':digest(args.out/f'seed{seed}_scores.npz')})
    actual=np.stack(actual);shuffled=np.stack(shuffled);margins=np.stack(margins)
    eligible=np.isfinite(margins).all(0);users=data['user'][test]
    report={'status':'RUN_COMPLETE','identity':identity,'selected':selected_info,'test_targets':1504,'swap_targets':int(eligible.sum()),
        'mean_seed_user_mrr':float(np.mean([user_mean(users,a) for a in actual])),
        'seed_sd_user_mrr':float(np.std([user_mean(users,a) for a in actual],ddof=1)),
        'mean_seed_row_mrr':float(actual.mean()),'contrasts':{
            'vs_recent':bootstrap_users(users,actual-data['recent_rr']),
            'vs_shuffle':bootstrap_users(users,actual-shuffled),
            'same_user_score_margin':bootstrap_users(users[eligible],margins[:,eligible])},
        'scope':'One shared trained projection over frozen E5, max-item score; fixed 1504/1023 populations; no causal claim.'}
    save_json(args.out/'BATCH_COMPLETE.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
