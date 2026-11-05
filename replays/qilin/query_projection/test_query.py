import tempfile
import os
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from train_query import Projection,contrastive_loss,fit,reciprocal_rank


class QueryChecks(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(7)
        device=os.environ.get('ONSET_TEST_DEVICE','cpu')
        q=torch.tensor(rng.normal(size=(10,8)),dtype=torch.float32,device=device)
        n=torch.tensor(rng.normal(size=(30,8)),dtype=torch.float32,device=device)
        ids=np.arange(18)%10
        d={'query':ids,'slate':np.column_stack([np.arange(18),np.arange(18)+1,np.full(18,-1)]),
            'split':np.array([0]*10+[1]*4+[2]*4),'candidates':(ids[:,None]+np.arange(5))%10,
            'user':np.arange(18)%8}
        return q,n,d

    def test_padding_and_duplicate_positives(self):
        q,n,d=self.fixture();model=Projection(8,4).to(q.device)
        slate=torch.tensor(d['slate'][:4],device=q.device);query=torch.tensor(d['query'][:4],device=q.device)
        a=contrastive_loss(model,q,n,query,slate)
        b=contrastive_loss(model,q,n,query,torch.cat([slate,torch.full((4,3),-1,device=q.device)],1))
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertAlmostEqual(float(contrastive_loss(model,q,n,torch.zeros(4,dtype=torch.long,device=q.device),slate)),0,places=6)

    def test_epoch_checkpoint_resume_and_best_restore(self):
        torch.set_num_threads(2);q,n,d=self.fixture();identity={'seed':7,'lr':1e-3}
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);torch.manual_seed(5);initial=Projection(8,4).state_dict()
            one=Projection(8,4).to(q.device);one.load_state_dict(initial)
            a=fit(one,q,n,d,out/'continuous',identity,epochs=3,patience=8)
            two=Projection(8,4).to(q.device);two.load_state_dict(initial)
            self.assertIsNone(fit(two,q,n,d,out/'resume',identity,epochs=3,patience=8,stop_after_epoch=1))
            two=Projection(8,4).to(q.device);b=fit(two,q,n,d,out/'resume',identity,epochs=3,patience=8)
            self.assertEqual(a['trace'],b['trace']);self.assertEqual(a['selected_epoch'],b['selected_epoch'])
            for key in one.state_dict():torch.testing.assert_close(one.state_dict()[key],two.state_dict()[key],rtol=0,atol=0)

    def test_midpoint_rank(self):
        a=np.array([[.8,.8,.1],[.1,.2,.2]])
        np.testing.assert_allclose(reciprocal_rank(a),[1/1.5,1/3])

    def test_jsonl_unicode_paragraph_separator(self):
        from encode_missing import load_rows
        value={'text':'a\u2028b\u2029c'}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.jsonl';p.write_text(json.dumps(value,ensure_ascii=False)+'\n')
            self.assertEqual(load_rows(p),[value])


if __name__=='__main__':unittest.main()
