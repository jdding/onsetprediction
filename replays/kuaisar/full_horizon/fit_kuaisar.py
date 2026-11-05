"""Recoverable CPU fits for full and sampled fixed-horizon KuaiSAR controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import resource
import time

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score,roc_auc_score

CONFIGS={'aligned':dict(max_iter=180,max_leaf_nodes=15,learning_rate=.04,l2_regularization=.08),
         'legacy':dict(max_iter=150,max_leaf_nodes=15,learning_rate=.07,l2_regularization=.1)}


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def atomic(path,value):
    tmp=path.with_name(path.name+'.partial')
    with tmp.open('wb') as f:pickle.dump(value,f);f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def json_out(path,value):
    tmp=path.with_name(path.name+'.partial');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def fit_one(x,y,config,path,identity,stop_after=None):
    if path.exists():
        state=pickle.loads(path.read_bytes());assert state['identity']==identity
        model=state['model']
        for key,value in config.items():
            if key!='max_iter':assert model.get_params()[key]==value
        assert 0<model.n_iter_<=config['max_iter'] and model.max_iter==model.n_iter_
    else:
        model=HistGradientBoostingClassifier(**{**config,'max_iter':1},early_stopping=False,
             warm_start=True,random_state=20261028)
    done=getattr(model,'n_iter_',0)
    if stop_after is not None and done>=stop_after:
        raise RuntimeError('Canary ceiling already reached; reuse a bound timing receipt, not a new timing estimate')
    while done<config['max_iter']:
        target=min(config['max_iter'],done+20)
        model.set_params(max_iter=target);model.fit(x,y);done=model.n_iter_
        atomic(path,{'identity':identity,'model':model})
        print(json.dumps({'checkpoint':str(path),'trees':done}),flush=True)
        if stop_after is not None and done>=stop_after:return None
    return model


def run_canary(x,y,config,path,identity,receipt_path):
    if receipt_path.exists():
        receipt=json.loads(receipt_path.read_text());assert receipt['identity']==identity
        assert digest(path)==receipt['checkpoint_sha256']
        saved=pickle.loads(path.read_bytes())
        assert saved['identity']=={**identity,'arm':'timing'} and saved['model'].n_iter_==receipt['trees']==20
        return receipt
    if path.exists():raise RuntimeError('Canary checkpoint has no timing receipt; use a fresh output directory')
    started=time.time();fit_one(x,y,config,path,{**identity,'arm':'timing'},stop_after=20)
    elapsed=time.time()-started;saved=pickle.loads(path.read_bytes());assert saved['model'].n_iter_==20
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    receipt={'status':'PASS_CANARY_NOT_FULL_RESULT','elapsed_sec':elapsed,'trees':saved['model'].n_iter_,
        'peak_rss_bytes':int(rss if platform.system()=='Darwin' else rss*1024),
        'identity':identity,'checkpoint_sha256':digest(path)}
    json_out(receipt_path,receipt);return receipt


def prepared(y,s):
    order=np.argsort(s,kind='mergesort')[::-1]
    return order,y[order].astype(float),np.r_[np.flatnonzero(np.diff(s[order])),len(y)-1]


def weighted_ap(p,weights):
    order,y,end=p;w=weights[order];pos=y*w
    if pos.sum()<=0:raise ValueError('no positive targets in bootstrap draw')
    total=np.cumsum(w)[end];tp=np.cumsum(pos)[end]
    precision=np.divide(tp,total,out=np.zeros_like(tp),where=total>0)
    return float(np.sum(np.diff(np.r_[0.,tp/pos.sum()])*precision))


def budgets(y,s):
    result={}
    for frac in [.01,.05]:
        n=max(1,int(np.ceil(len(y)*frac)));ix=np.argsort(-s,kind='stable')[:n]
        hits=int(y[ix].sum());precision=hits/n
        result[str(frac)]={'precision':precision,'recall':hits/int(y.sum()),'lift':precision/float(y.mean())}
    return result


def case_identity(pop,cfg,input_sha,receipt_sha,n_boot):
    return {'input_sha256':input_sha,'preprocessing_receipt_sha256':receipt_sha,
        'source_sha256':digest(Path(__file__)),'population':pop,'config':CONFIGS[cfg],
        'seed':20261028,'bootstrap_replicates':n_boot,
        'runtime':{'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__}}


def verify_completed(out,identity):
    receipt=json.loads((out/'complete.json').read_text());assert receipt['identity']==identity
    assert digest(out/'scores.npz')==receipt['score_sha256']
    for arm,h in receipt['model_sha256'].items():
        path=out/(arm+'.pkl');assert digest(path)==h
        state=pickle.loads(path.read_bytes());assert state['identity']=={**identity,'arm':arm}
        assert state['model'].n_iter_==identity['config']['max_iter']
        for key,value in identity['config'].items():assert state['model'].get_params()[key]==value
    return receipt


def evaluate_case(a,pop,cfg,out,input_sha,receipt_sha,n_boot):
    out.mkdir(parents=True,exist_ok=True)
    identity=case_identity(pop,cfg,input_sha,receipt_sha,n_boot)
    if (out/'complete.json').exists():
        return verify_completed(out,identity)
    select=np.ones(len(a['label']),dtype=bool) if pop=='full' else a['user']%32==0
    train=select&a['train'];test=select&a['test'];y=a['label'];scores={};fit_times={}
    assert a['resolves'][train].max()<a['time'][test].min()
    started=time.time()
    for name in ['timing','official','strict']:
        x=a['timing'] if name=='timing' else np.column_stack([a['timing'],a[name]])
        st=time.time();model=fit_one(x[train],y[train],CONFIGS[cfg],out/(name+'.pkl'),{**identity,'arm':name})
        scores[name]=model.predict_proba(x[test])[:,1];fit_times[name]=time.time()-st
        print(json.dumps({'population':pop,'config':cfg,'arm':name,'ap':average_precision_score(y[test],scores[name]),'fit_sec':fit_times[name]}),flush=True)
    np.savez_compressed(out/'scores.npz',keys=np.column_stack([a['user'][test],a['time'][test]]),label=y[test],**scores)
    units,inverse=np.unique(a['user'][test],return_inverse=True)
    cached={k:prepared(y[test],s) for k,s in scores.items()};draws={k:np.empty(n_boot) for k in scores}
    aps={k:float(average_precision_score(y[test],s)) for k,s in scores.items()}
    for k,p in cached.items():assert abs(weighted_ap(p,np.ones(test.sum()))-aps[k])<1e-12
    rng=np.random.default_rng(20261028)
    for i in range(n_boot):
        w=np.bincount(rng.integers(len(units),size=len(units)),minlength=len(units))[inverse]
        for k,p in cached.items():draws[k][i]=weighted_ap(p,w)
        if (i+1)%250==0:print(json.dumps({'bootstrap':i+1,'population':pop,'config':cfg}),flush=True)
    report={'status':'RUN_COMPLETE','identity':identity,'n_test_users':len(units),
        'counts':{s:{'n':int((select&a[s]).sum()),'positives':int(y[select&a[s]].sum())} for s in ['train','valid','test']},
        'test_ap':aps,'test_auc':{k:float(roc_auc_score(y[test],s)) for k,s in scores.items()},
        'ap_ci95':{k:np.quantile(v,[.025,.975]).tolist() for k,v in draws.items()},
        'contrasts':{f'{l}_minus_{r}':{'delta_ap':aps[l]-aps[r],'ci95':np.quantile(draws[l]-draws[r],[.025,.975]).tolist()}
                     for l,r in [('official','strict'),('strict','timing')]},
        'budgets':{k:budgets(y[test],s) for k,s in scores.items()},'fit_sec':fit_times,
        'model_sha256':{k:digest(out/(k+'.pkl')) for k in scores},'score_sha256':digest(out/'scores.npz'),
        'elapsed_sec':time.time()-started}
    json_out(out/'complete.json',report);return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--canary-only',action='store_true')
    p.add_argument('--budget-gate',type=Path);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    with np.load(args.data,allow_pickle=False) as z:a=dict(z)
    known=a['strict']>=0
    assert np.array_equal(np.isnan(a['official']),np.isnan(a['strict']))
    assert np.array_equal(a['official'][known],a['strict'][known])
    assert np.array_equal(known,a['timing'][:,10:20].astype(bool))
    input_sha=digest(args.data);receipt_path=args.data.with_name('INPUTS.json');receipt_sha=digest(receipt_path)
    assert json.loads(receipt_path.read_text())['input_sha256']==input_sha
    if args.canary_only:
        case=args.out/'full_aligned';case.mkdir(exist_ok=True)
        identity=case_identity('full','aligned',input_sha,receipt_sha,args.bootstrap)
        run_canary(a['timing'][a['train']],a['label'][a['train']],CONFIGS['aligned'],case/'timing.pkl',
                   identity,args.out/'CANARY.json')
        return
    assert args.budget_gate is not None,'Formal run requires one-fit timing/resource decision'
    gate=json.loads(args.budget_gate.read_text());assert gate['status']=='PASS'
    assert gate['input_sha256']==input_sha and gate['source_sha256']==digest(Path(__file__))
    reports={}
    # Sample canary runs first; every arm is fitted under both frozen configurations.
    for pop in ['slice32','full']:
        for cfg in ['aligned','legacy']:
            key=pop+'_'+cfg;reports[key]=evaluate_case(a,pop,cfg,args.out/key,input_sha,receipt_sha,args.bootstrap)
            json_out(args.out/'PROGRESS.json',{'completed':list(reports),'status':'RUNNING'})
    json_out(args.out/'BATCH_COMPLETE.json',{'status':'RUN_COMPLETE','reports':reports})


if __name__=='__main__':main()
