"""No-fit replay of all selected best projection checkpoints in their runtime."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from train_query import Projection,score_rows,digest,save_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    report=json.loads((a.run/'BATCH_COMPLETE.json').read_text())
    assert report['status']=='RUN_COMPLETE'
    for name,h in report['identity']['inputs'].items():assert digest(a.data/name)==h,name
    with np.load(a.data/'pairs.npz') as z:data=dict(z)
    test=np.flatnonzero(data['split']==2)
    q=torch.as_tensor(np.load(a.data/'query.npy'),device='cuda')
    n=torch.as_tensor(np.load(a.data/'note.npy'),device='cuda');checks=[]
    for selected in report['selected']:
        checkpoint=a.run/f"seed{selected['seed']}_lr{selected['lr']}"/'best.pt'
        assert digest(checkpoint)==selected['checkpoint_sha256']
        model=Projection().cuda();state=torch.load(checkpoint,map_location='cuda',weights_only=False)
        model.load_state_dict(state['model'])
        scores=score_rows(model,q,n,data,test)
        shuffled=score_rows(model,q,n,data,test,slates=data['slate'][data['test_donor']])
        with np.load(a.run/f"seed{selected['seed']}_scores.npz") as saved:
            np.testing.assert_array_equal(scores,saved['score'])
            np.testing.assert_array_equal(shuffled,saved['shuffled_score'])
        checks.append({'seed':selected['seed'],'status':'PASS','max_abs_error':0})
    result={'status':'PASS','checks':checks,'scope':'Best-checkpoint inference only; exact actual and shuffled score replay.',
        'source_sha256':digest(Path(__file__)),'training_source_sha256':digest(Path(__file__).with_name('train_query.py'))}
    save_json(a.out,result);print(json.dumps(result))


if __name__=='__main__':main()
