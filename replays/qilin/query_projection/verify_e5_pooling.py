"""Independent pooling oracle: gather valid tokens, including empty bodies."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from transformers import AutoModel,AutoTokenizer
from encode_missing import encode,save_json,digest


class FixedBatch:
    def __init__(self,values):self.values=values
    def __call__(self,*args,**kwargs):return {k:v.clone() for k,v in self.values.items()}


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    model=AutoModel.from_pretrained(a.model,local_files_only=True,attn_implementation='eager').cuda().eval()
    texts=['','query: ','passage: ','query: winter coat','passage: '+('a longer note about clothing '*15)]
    tokens=tokenizer(texts,padding=True,truncation=True,max_length=512,return_tensors='pt')
    with torch.no_grad():
        h=model(**{k:v.cuda() for k,v in tokens.items()}).last_hidden_state
        expected=[]
        for i in range(len(texts)):
            # Boolean gather rather than multiply/reduce implements an independent oracle.
            valid=h[i][tokens['attention_mask'][i].cuda().bool()]
            v=valid.mean(0);expected.append((v/torch.linalg.vector_norm(v)).cpu().numpy())
    expected=np.stack(expected);actual=encode(model,tokenizer,texts,'cuda')
    oracle_error=float(np.max(np.abs(actual-expected)));assert oracle_error<1e-6
    extra={}
    for key,v in tokens.items():
        value=tokenizer.pad_token_id if key=='input_ids' else 0
        extra[key]=torch.cat([v,torch.full((len(texts),7),value,dtype=v.dtype)],dim=1)
    padded=encode(model,FixedBatch(extra),texts,'cuda')
    padding_error=float(np.max(np.abs(actual-padded)));assert padding_error<1e-5
    assert np.isfinite(actual).all() and np.allclose(np.linalg.norm(actual,axis=1),1,atol=1e-5)
    all_masked={k:v.clone() for k,v in extra.items()};all_masked['attention_mask'][-1]=0
    empty_result=encode(model,FixedBatch(all_masked),texts,'cuda')
    assert np.isfinite(empty_result).all();np.testing.assert_array_equal(empty_result[-1],np.zeros(model.config.hidden_size))
    result={'status':'PASS','cases':['empty string','query prefix only','passage prefix only','nonempty query','long note','extra masked padding','all-masked token row'],
        'masked_mean_oracle_max_error':oracle_error,'extra_padding_max_error':padding_error,
        'all_masked_output':'finite zero vector','source_sha256':digest(Path(__file__)),
        'encoding_source_sha256':digest(Path(__file__).with_name('encode_missing.py')),'torch':torch.__version__}
    a.out.parent.mkdir(parents=True,exist_ok=True);save_json(a.out,result);print(json.dumps(result))


if __name__=='__main__':main()
