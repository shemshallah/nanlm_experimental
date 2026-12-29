#!/usr/bin/env python3
from __future__ import annotations
import argparse,inspect,json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from binarylm.bitfirst_unified import BitFirstUnifiedLM,param_count,param_breakdown,save_unified_checkpoint

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--src',required=True); ap.add_argument('--out',required=True)
 ap.add_argument('--rank',type=int,default=8)
 ap.add_argument('--alpha',type=float,default=1.0)
 ap.add_argument('--targets',default='long_branch.blocks,long_branch.long_blocks,bit_core.blocks,fusion')
 ap.add_argument('--seed',type=int,default=0)
 a=ap.parse_args()
 payload=torch.load(a.src,map_location='cpu',weights_only=False)
 cfg=dict(payload['config']); cfg['lora_rank']=int(a.rank); cfg['lora_alpha']=float(a.alpha); cfg['lora_targets']=str(a.targets)
 sig=inspect.signature(BitFirstUnifiedLM.__init__).parameters
 kwargs={k:cfg[k] for k in sig if k!='self' and k in cfg}
 for k in list(kwargs):
  if isinstance(kwargs[k],list) and ('dilations' in k or 'windows' in k or 'offsets' in k): kwargs[k]=tuple(int(x) for x in kwargs[k])
  if isinstance(kwargs[k],list) and k=='retrieval_channel_mask': kwargs[k]=tuple(float(x) for x in kwargs[k])
 torch.manual_seed(int(a.seed))
 model=BitFirstUnifiedLM(**kwargs)
 src_sd=dict(payload['weights']); tgt_sd=model.state_dict(); new_sd={}; lora_keys=[]
 for k,t in tgt_sd.items():
  if k in src_sd and tuple(src_sd[k].shape)==tuple(t.shape):
   new_sd[k]=src_sd[k].clone()
  else:
   new_sd[k]=t.clone(); lora_keys.append(k)
 res=model.load_state_dict(new_sd,strict=False)
 bad=[k for k in res.missing_keys if 'lora_' not in k]
 if res.unexpected_keys or bad: raise RuntimeError(f'mismatch missing={bad} unexpected={res.unexpected_keys}')
 meta=dict(payload.get('meta') or {}); meta['lora_upgrade']={'source':a.src,'rank':int(a.rank),'alpha':float(a.alpha),'targets':str(a.targets),'lora_keys':len(lora_keys),'identity_init':True}
 params=param_count(model); meta['params']=params; meta['param_breakdown']=param_breakdown(model); meta['model_config']=dict(model.config); meta['eval_units']='bits_per_byte'
 save_unified_checkpoint(a.out,model,meta)
 print('LORA_UPGRADE',json.dumps({'out':a.out,'params':params,'breakdown':param_breakdown(model),'lora_keys':len(lora_keys)}),flush=True)
if __name__=='__main__': main()
