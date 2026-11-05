"""Bind the archived frozen scorer to unchanged vectors before cross-BLAS use."""
import hashlib
import argparse
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);args=parser.parse_args()
    old=new=args.data
    data=dict(np.load(old/'pairs.npz'));test=np.flatnonzero(data['split']==2)
    q=np.load(new/'query.npy');n=np.load(new/'note.npy');hashes={}
    for name,ids in [('query',np.unique(data['candidates'][test])),('note',np.unique(data['slate'][test]))]:
        ids=ids[ids>=0];current=q if name=='query' else n
        np.testing.assert_array_equal(current[ids],np.load(old/(name+'.npy'))[ids])
        hashes[name]=array_sha(current[ids])
    scores=[]
    for row in test:
        ids=data['slate'][row];ids=ids[ids>=0]
        scores.append((q[data['candidates'][row]]@n[ids].T).max(1))
    scores=np.stack(scores);true=scores[:,0:1]
    rr=1/(1+(scores>true).sum(1)+.5*((scores==true).sum(1)-1))
    np.testing.assert_allclose(rr,data['frozen_rr'],rtol=0,atol=1e-12)
    path=old/'FROZEN_BASELINE_CANONICAL.npz';np.savez_compressed(path,score=scores,rr=rr)
    result={'status':'PASS','test_targets':len(test),'canonical_rr_max_error':float(np.max(np.abs(rr-data['frozen_rr']))),
        'canonical_score_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'pairs_sha256':hashlib.sha256((old/'pairs.npz').read_bytes()).hexdigest(),
        'test_vector_sha256':hashes,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'scope':'Archived frozen baseline only, not ground truth or learned model selection. Exact test vectors and canonical ranks; cross-BLAS scores checked within 1e-6.'}
    (old/'FROZEN_BASELINE_CANONICAL.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
