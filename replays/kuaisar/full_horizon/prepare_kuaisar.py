"""Build the complete fixed-horizon population, preserving the original endpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

HORIZON_MS = 30 * 60 * 1000
HISTORY = 10


def row_features(t, searches, endpoint):
    idx = np.arange(len(t))
    previous_search = np.searchsorted(searches, t, side="left")
    last_search = np.insert(searches, 0, -1)[previous_search]
    prior = idx[:, None] - np.arange(1, HISTORY + 1)
    exists = prior >= 0
    selected = prior.clip(min=0)
    outcome = np.append(searches, np.iinfo("int64").max)[
        np.searchsorted(searches, t, side="right")]
    deadline = t + HORIZON_MS
    label = outcome <= deadline
    resolves = np.minimum(outcome, deadline)
    known = exists & (resolves[selected] <= t[:, None])
    age = np.where(exists, np.log1p((t[:, None] - t[selected]) / 1000), np.nan)
    official = np.where(exists, label[selected], np.nan)
    strict = np.where(known, official, np.where(exists, -1., np.nan))
    assert np.array_equal(np.isnan(official), np.isnan(strict))
    assert np.array_equal(official[known], strict[known])
    seconds_in_day = (t % 86_400_000) / 1000
    angle = seconds_in_day * (2 * np.pi / 86400)
    features = np.column_stack([
        age, known, np.log1p(idx), np.log1p(previous_search),
        np.log1p(idx - np.searchsorted(t, t - HORIZON_MS)),
        np.log1p(previous_search - np.searchsorted(searches, t - HORIZON_MS)),
        np.where(last_search >= 0, np.log1p((t - last_search) / 1000), np.nan),
        np.sin(angle), np.cos(angle),
    ])
    valid = deadline <= endpoint
    return [v[valid] for v in (t, label, resolves, features, official, strict)]


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def stream(path,column):
    pieces=[];latest=0;rows=0
    for b in pd.read_csv(path,usecols=['user_id',column],chunksize=250000):
        b=b.dropna().rename(columns={column:'time'})
        assert b.time.between(10**12,10**13).all()
        assert np.equal(b.time,np.floor(b.time)).all()
        rows+=len(b);latest=max(latest,int(b.time.max()))
        pieces.append(b.astype({'user_id':'int64','time':'int64'}))
    result=pd.concat(pieces,ignore_index=True).drop_duplicates().sort_values(['user_id','time'])
    return result,latest,rows


def counts(a,select):
    return {split:{'n':int((select&a[split]).sum()),
                   'positives':int(a['label'][select&a[split]].sum()),
                   'users':int(np.unique(a['user'][select&a[split]]).size)}
            for split in ('train','valid','test')}


def unambiguous_anchors(t,searches):
    # The log does not establish search/feed order at equal timestamps.
    return ~np.isin(t,searches)


def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False);start=time.time()
    rec,last_rec,rec_rows=stream(args.raw/'rec_inter.csv','timestamp')
    search,last_search,search_rows=stream(args.raw/'src_inter.csv','search_session_timestamp')
    end=min(last_rec,last_search)
    sgroup={int(u):g.time.to_numpy() for u,g in search.groupby('user_id',sort=False)}
    chunks=[];eligible=[]
    for u,g in rec.groupby('user_id',sort=False):
        vals=row_features(g.time.to_numpy(),sgroup.get(int(u),np.empty(0,dtype='int64')),end)
        if len(vals[0]):
            chunks.append([np.full_like(vals[0],int(u)),*vals])
            eligible.append(unambiguous_anchors(vals[0],sgroup.get(int(u),np.empty(0,dtype='int64'))))
    user,t,y,resolves,timing,official,strict=[np.concatenate(v) for v in zip(*chunks)]
    c60,c70=np.quantile(t,[.6,.7],method='higher')
    eligible=np.concatenate(eligible)
    raw_splits=dict(train=(t<=c60)&(resolves<=c60),valid=(t>c60)&(t<=c70)&(resolves<=c70),test=t>c70)
    a=dict(user=user,time=t,label=y,resolves=resolves,timing=timing.astype('float32'),
           official=official.astype('float32'),strict=strict.astype('float32'),
           eligible=eligible,**{k:v&eligible for k,v in raw_splits.items()})
    assert not np.any(a['train']&a['valid']) and not np.any(a['valid']&a['test'])
    assert np.all(t+1800000<=end)
    assert np.array_equal(np.isnan(a['official']),np.isnan(a['strict']))
    known=a['strict']>=0
    assert np.array_equal(a['official'][known],a['strict'][known])
    assert np.array_equal(known,a['timing'][:,10:20].astype(bool))
    np.savez_compressed(args.out/'inputs.npz',**a)
    report={'status':'INPUTS_READY_NOT_FITTED','source_sha256':digest(Path(__file__)),
       'raw_sha256':{name:digest(args.raw/name) for name in ('rec_inter.csv','src_inter.csv')},
       'raw_rows':{'rec':rec_rows,'search':search_rows},'right_followup_bound_ms':end,
       'right_followup_bound_scope':'minimum of the two recorded stream maxima, not asserted collection end',
       'cutoffs_ms':[int(c60),int(c70)],'total_anchors':len(t),'matrix_bytes':sum(v.nbytes for v in a.values()),
       'timing_dimensions':timing.shape[1],'label_slots':official.shape[1],
       'timestamp_policy':'Exclude prediction anchors with a co-timestamp search; retain prior events. Counts use searches before t. Negative timeout equality is clock-observable.',
       'co_timestamp_exclusions':{k:int((v&~eligible).sum()) for k,v in raw_splits.items()},
       'populations':{'full':counts(a,np.ones(len(t),dtype=bool)), 'slice32':counts(a,user%32==0)},
       'slice_scope':'same global full-population cutoffs, not the historical slice-specific cutoffs',
       'input_sha256':digest(args.out/'inputs.npz'),'elapsed_sec':time.time()-start}
    (args.out/'INPUTS.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
