import tempfile
import hashlib
import json
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
import unittest
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from fit_kuaisar import fit_one,prepared,weighted_ap,verify_completed,digest,run_canary


class TreeChecks(unittest.TestCase):
    def test_interrupted_pickle_resume_is_exact(self):
        x,y=make_classification(n_samples=500,n_features=8,random_state=7)
        cfg=dict(max_iter=45,max_leaf_nodes=7,learning_rate=.04,l2_regularization=.08)
        ref=HistGradientBoostingClassifier(**cfg,early_stopping=False,random_state=20261028).fit(x,y)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'last.pkl';ident={'data':'fixture','cfg':cfg}
            self.assertIsNone(fit_one(x,y,cfg,path,ident,stop_after=20))
            child=Path(d)/'child.pkl';shutil.copy2(path,child)
            np.savez(Path(d)/'data.npz',x=x,y=y)
            source="import sys,json,numpy as np;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from fit_kuaisar import fit_one;z=np.load(sys.argv[2]);fit_one(z['x'],z['y'],json.loads(sys.argv[4]),Path(sys.argv[3]),json.loads(sys.argv[5]))"
            subprocess.run([sys.executable,'-c',source,str(Path(__file__).parent),str(Path(d)/'data.npz'),str(child),json.dumps(cfg),json.dumps(ident)],check=True)
            np.testing.assert_array_equal(pickle.loads(child.read_bytes())['model'].predict_proba(x),ref.predict_proba(x))
            actual=fit_one(x,y,cfg,path,ident)
            np.testing.assert_array_equal(actual.predict_proba(x),ref.predict_proba(x))
            with self.assertRaises(AssertionError):fit_one(x,y,cfg,path,{'changed':True})

    def test_completed_cache_rejects_missing_and_replaced_model(self):
        x,y=make_classification(n_samples=100,n_features=8,random_state=7)
        cfg=dict(max_iter=2,max_leaf_nodes=7,learning_rate=.04,l2_regularization=.08)
        ident={'config':cfg,'fixture':True}
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);model_path=out/'timing.pkl'
            fit_one(x,y,cfg,model_path,{**ident,'arm':'timing'})
            np.savez(out/'scores.npz',score=np.ones(3))
            receipt={'identity':ident,'score_sha256':digest(out/'scores.npz'),'model_sha256':{'timing':digest(model_path)}}
            (out/'complete.json').write_text(json.dumps(receipt))
            verify_completed(out,ident);original=model_path.read_bytes();model_path.unlink()
            with self.assertRaises(FileNotFoundError):verify_completed(out,ident)
            model_path.write_bytes(b'replaced checkpoint')
            with self.assertRaises(AssertionError):verify_completed(out,ident)
            model_path.write_bytes(original);verify_completed(out,ident)

    def test_canary_retry_preserves_timing_and_rejects_orphan_checkpoint(self):
        x,y=make_classification(n_samples=100,n_features=8,random_state=7)
        cfg=dict(max_iter=45,max_leaf_nodes=7,learning_rate=.04,l2_regularization=.08)
        ident={'fixture':True,'config':cfg}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'timing.pkl';receipt=Path(d)/'canary.json'
            first=run_canary(x,y,cfg,path,ident,receipt);raw=receipt.read_bytes()
            again=run_canary(x,y,cfg,path,ident,receipt)
            self.assertEqual(first,again);self.assertEqual(raw,receipt.read_bytes())
            with self.assertRaises(RuntimeError):fit_one(x,y,cfg,path,{**ident,'arm':'timing'},stop_after=20)
            receipt.unlink()
            with self.assertRaises(RuntimeError):run_canary(x,y,cfg,path,ident,receipt)

    def test_bootstrap_matches_replicated_rows_with_ties(self):
        y=np.array([0,1,1,0,1,0]);s=np.array([.5,.5,.1,.9,.7,.1]);w=np.array([3,0,2,1,2,0])
        ix=np.repeat(np.arange(len(y)),w)
        self.assertAlmostEqual(weighted_ap(prepared(y,s),w),average_precision_score(y[ix],s[ix]),places=12)


if __name__=='__main__':unittest.main()
