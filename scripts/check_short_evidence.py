"""Verify the Short readouts against packaged aggregates; no fits or inference."""
from pathlib import Path
import hashlib,json,math
P=Path(__file__).resolve().parents[1]
def read(f):return json.loads((P/f).read_text())
s=read('results/current/wsdm_short_summary.json')
for f,h in s['source_sha256'].items():assert hashlib.sha256((P/f).read_bytes()).hexdigest()==h,f
modes={'event_time':'official','resolved':'strict','timing':'timing'}
features={'event_time':'timing_plus_official_state','resolved':'timing_plus_strict_state','timing':'timing_only'}
def close(a,b):assert math.isclose(a,b,abs_tol=1e-12)
assert len(s['paired_populations'])==4
for r in s['paired_populations']:
 x=read(r['source'])
 if r['reader']=='NHP-OAM':
  assert r['n']==x['n'] and r['fits']==len(x['seeds'])==3
  for k,v in modes.items():
   close(r['ap'][k],x['models'][v]['mean_ap']);close(r['auc'][k],x['models'][v]['auc_mean'])
  delta=x['contrasts']['official_minus_strict']['mean_ap'];ci=x['contrasts']['official_minus_strict']['ci95']
 elif r['id']=='qilin_start':
  assert r['n']==x['maturity_counts']['test']['rows']
  rr={z['feature_set']:z for z in x['rows'] if z['model']=='hgbdt'}
  for k,v in features.items():close(r['ap'][k],rr[v]['ap']);close(r['auc'][k],rr[v]['auc'])
  dd=next(z for z in x['paired_deltas'] if z['model']=='hgbdt' and z['contrast']=='official_minus_strict')
  delta=dd['delta_ap'];ci=dd['delta_ap_ci95']
  assert x['state_audit']['test']['unresolved_slots']==0
  assert r['ap']['event_time']==r['ap']['resolved']
 else:
  assert r['n']==x['counts']['test']['n']
  for k,v in modes.items():close(r['ap'][k],x['test_ap'][v]);close(r['auc'][k],x['test_auc'][v])
  delta=x['contrasts']['official_minus_strict']['delta_ap'];ci=x['contrasts']['official_minus_strict']['ci95']
 close(r['event_minus_resolved']['delta_ap'],delta);assert r['event_minus_resolved']['ci95']==ci
 close(r['ap']['event_time']-r['ap']['resolved'],delta)
h=s['qilin_dense_hgbdt'];x=read(h['source']);rr={z['feature_set']:z for z in x['rows'] if z['model']=='hgbdt'}
for k,v in features.items():close(h['ap'][k],rr[v]['ap']);close(h['auc'][k],rr[v]['auc'])
r=s['paired_populations'][0]
assert r['ap']['event_time']>r['ap']['timing']>r['ap']['resolved']
assert r['auc']['event_time']>r['auc']['timing']>r['auc']['resolved']
print('SHORT_EVIDENCE_PASS')
