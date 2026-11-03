#!/usr/bin/env python3
"""Three-seed mean metrics, seed SD, and conditional paired user bootstrap.

No seed selection, score ensembling, or test-based tuning. Bootstrap draws
resample users identically for every saved predictor, then average seed APs.
Training variation is reported separately as sample SD and per-seed results.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/review_followup_20261028'
MODELS=['official','strict','sasrec','tisasrec','thp','sahp']
SEEDS=[20261028,20261029,20261030]
KEYS=['user_id','request_time_ms','label']

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare(y, score):
    order=np.argsort(score,kind='mergesort')[::-1]
    return order,y[order].astype(float),np.r_[np.flatnonzero(np.diff(score[order])),len(y)-1]

def weighted_ap(prepared, weights):
    order,y,end=prepared;w=weights[order];p=y*w
    if p.sum()<=0:raise ValueError('bootstrap draw has no positive targets')
    t=np.cumsum(w)[end];tp=np.cumsum(p)[end]
    precision=np.divide(tp,t,out=np.zeros_like(tp),where=t>0)
    return float(np.sum(np.diff(np.r_[0.,tp/p.sum()])*precision))

def self_test():
    # Ties and zero-weight clusters must agree with explicit row replication.
    y=np.array([0,1,1,0,1,0]);s=np.array([.5,.5,.1,.9,.7,.1])
    for w in [np.ones(6,dtype=int),np.array([3,0,2,1,2,0]),np.array([0,2,1,4,1,2])]:
        ix=np.repeat(np.arange(len(y)),w)
        assert abs(weighted_ap(prepare(y,s),w)-average_precision_score(y[ix],s[ix]))<1e-12
    print('PASS weighted AP matches sklearn with ties and repeated/omitted clusters')

def main(nhp_only=False):
    refpath=ROOT/'reports/pb_r2s55_asof_replay/test_scores.csv'
    ref=pd.read_csv(refpath).sort_values(KEYS[:2]).reset_index(drop=True)
    assert len(ref)==13934 and ref.label.sum()==2832 and ref.user_id.nunique()==3070
    y=ref.label.to_numpy();units,inverse=np.unique(ref.user_id,return_inverse=True)
    banks={}; rows=[];hashes={str(refpath.relative_to(ROOT)):sha(refpath)}
    selected_models=MODELS[:2] if nhp_only else MODELS
    for model in selected_models:
        bank=[]
        for seed in SEEDS:
            p=OUT/'runs'/f'{model}_seed_{seed}.json'
            d=json.loads(p.read_text());assert d['status']=='RUN_COMPLETE'
            assert d['model']==model and d['seed']==seed
            r=d['result'];t=r.get('training',r)
            assert t['checkpoint_selection']=='best_valid'
            checkpoint=Path(d['config']['checkpoint_path'])
            assert sha(checkpoint)==d['checkpoint_sha256']
            hashes[str(p.relative_to(ROOT))]=sha(p)
            f=Path(r['score_files']['test']);sc=pd.read_csv(f).sort_values(KEYS[:2]).reset_index(drop=True)
            pd.testing.assert_frame_equal(sc[KEYS],ref[KEYS],check_dtype=False)
            assert not sc.duplicated(KEYS[:2]).any() and np.isfinite(sc.score).all()
            score=sc.score.to_numpy();bank.append(score)
            ap=average_precision_score(y,score);auc=roc_auc_score(y,score)
            assert abs(ap-r['test']['ap'])<1e-12 and abs(auc-r['test']['auc'])<1e-12
            trace=t.get('trace',t.get('history'));best=max(z['valid']['ap'] for z in trace)
            assert abs(r['valid']['ap']-best)<1e-7
            selected=t['selected_epoch']
            assert abs(next(z['valid']['ap'] for z in trace if z['epoch']==selected)-best)<1e-7
            hashes[str(f.relative_to(ROOT))]=sha(f)
            rows.append(dict(model=model,seed=seed,ap=ap,auc=auc,valid_ap=r['valid']['ap'],selected_epoch=selected,epochs_completed=t.get('epochs_completed',t.get('epochs_trained')),elapsed_sec=d['elapsed_sec']))
        banks[model]=bank
    for name,col in [('timing','hgbdt__timing_only'),('hgbdt_official','hgbdt__timing_plus_official_state'),('hgbdt_strict','hgbdt__timing_plus_strict_state')]:
        banks[name]=[ref[col].to_numpy()]
    prefix='R61_NHP' if nhp_only else 'R61'
    per_seed=pd.DataFrame(rows);per_seed.to_csv(OUT/f'{prefix}_PER_SEED_METRICS.csv',index=False)
    prepared={m:[prepare(y,s) for s in ss] for m,ss in banks.items()}
    for model,bank in banks.items():
        for s,pr in zip(bank,prepared[model]):
            assert abs(weighted_ap(pr,np.ones(len(y)))-average_precision_score(y,s))<1e-12
    rng=np.random.default_rng(20261028);draws={m:[] for m in banks}
    for _ in range(2000):
        counts=np.bincount(rng.integers(0,len(units),len(units)),minlength=len(units))
        weights=counts[inverse]
        for m,ps in prepared.items():draws[m].append(np.mean([weighted_ap(p,weights) for p in ps]))
    draws={m:np.asarray(v) for m,v in draws.items()}
    def ci(v):return list(map(float,np.quantile(v,[.025,.975])))
    metrics={}
    for model,bank in banks.items():
        aps=[average_precision_score(y,s) for s in bank];aucs=[roc_auc_score(y,s) for s in bank]
        metrics[model]={'ap_mean':float(np.mean(aps)),'ap_seed_sd':float(np.std(aps,ddof=1)) if len(aps)>1 else None,
            'ap_ci95':ci(draws[model]),'auc_mean':float(np.mean(aucs)),'auc_seed_sd':float(np.std(aucs,ddof=1)) if len(aucs)>1 else None,
            'per_seed_ap':list(map(float,aps)),'per_seed_auc':list(map(float,aucs))}
    contrasts={}
    for left,right in [('official','strict'),('official','timing'),('strict','timing'),('hgbdt_official','hgbdt_strict')]+[(m,'timing') for m in selected_models[2:]]:
        delta=np.array(metrics[left]['per_seed_ap'])-np.array(metrics[right]['per_seed_ap'])
        contrasts[f'{left}_minus_{right}']={'delta_ap':float(delta.mean()),'ci95':ci(draws[left]-draws[right]),'per_seed_delta':delta.tolist(),
            'seed_delta_sd':float(delta.std(ddof=1)) if len(delta)>1 else None}
    report={'status':'PASS','model_scope':selected_models,'rows':13934,'positives':2832,'users':3070,'seeds':SEEDS,
        'estimand':'mean of per-seed APs, not AP of averaged scores','bootstrap':{'unit':'user','replicates':2000,'seed':20261028,'training_variance':'not included in conditional CI; sample SD and all seeds reported separately'},
        'checks':[f'all {len(selected_models)*3} scoped completed runs','same target keys and labels','checkpoint hashes','validation-selected checkpoint restored','metrics independently recomputed','weighted AP with ties verified'],
        'models':metrics,'contrasts':contrasts,'source_sha256':hashes}
    (OUT/f'{prefix}_NEURAL_SUMMARY.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    pd.DataFrame([{'model':m,**{k:v for k,v in r.items() if not isinstance(v,list)},'ap_ci_low':r['ap_ci95'][0],'ap_ci_high':r['ap_ci95'][1]} for m,r in metrics.items()]).to_csv(OUT/f'{prefix}_MODEL_SUMMARY.csv',index=False)
    print(json.dumps({'status':report['status'],'models':metrics,'contrasts':contrasts},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--nhp-only',action='store_true');a=p.parse_args()
    if a.self_test:self_test()
    else:self_test();main(a.nhp_only)
