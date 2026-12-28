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
 ap.add_argument('--per-bit-gate',action='store_true')
 ap.add_argument('--dilation-residual-layers',type=int,default=0)
 ap.add_argument('--dilation-residual-windows',default='')
 ap.add_argument('--core-inject',action='store_true')
 ap.add_argument('--retr-lags',type=int,default=0)
 ap.add_argument('--inblock-dilation',action='store_true')
 ap.add_argument('--dilation-mlp-hidden',type=int,default=0)
 ap.add_argument('--core-dilation-residual',action='store_true')
 ap.add_argument('--core-dilation-mode',default='post',choices=('post','pre_norm','logits_only'))
 ap.add_argument('--core-dilation-seed',type=int,default=None)
 ap.add_argument('--dilation-retr-film',action='store_true')
 ap.add_argument('--fusion-hidden-dilation',action='store_true')
 a=ap.parse_args()
 payload=torch.load(a.src,map_location='cpu',weights_only=False)
 cfg=dict(payload['config'])
 if a.per_bit_gate: cfg['long_branch_per_bit_gate']=True
 if a.dilation_residual_layers>0: cfg['long_branch_dilation_residual_layers']=int(a.dilation_residual_layers)
 if str(a.dilation_residual_windows).strip(): cfg['long_branch_dilation_residual_windows']=[int(x) for x in str(a.dilation_residual_windows).split(',') if x.strip()]
 if a.core_inject: cfg['long_branch_core_inject']=True
 if a.retr_lags>0:
  old_lags=max(1,int(cfg.get('long_branch_retrieval_hist_lags',1)))
  cfg['long_branch_retrieval_hist_lags']=max(old_lags,int(a.retr_lags))
 if a.inblock_dilation: cfg['long_branch_inblock_dilation']=True
 if a.dilation_mlp_hidden>0: cfg['long_branch_dilation_residual_mlp_hidden']=int(a.dilation_mlp_hidden)
 if a.dilation_retr_film: cfg['long_branch_dilation_retr_film']=True
 if a.fusion_hidden_dilation: cfg['fusion_hidden_dilation']=True
 if a.core_dilation_residual:
  cc=dict(cfg.get('core_config') or {}); cc['core_dilation_residual']=True; cc['core_dilation_mode']=str(a.core_dilation_mode); cfg['core_config']=cc
 if a.core_dilation_seed is not None:
  import torch; torch.manual_seed(int(a.core_dilation_seed))
 sig=inspect.signature(BitFirstUnifiedLM.__init__).parameters
 kwargs={k:cfg[k] for k in sig if k!='self' and k in cfg}
 for k in list(kwargs):
  if isinstance(kwargs[k],list) and ('dilations' in k or 'windows' in k or 'offsets' in k): kwargs[k]=tuple(int(x) for x in kwargs[k])
  if isinstance(kwargs[k],list) and k=='retrieval_channel_mask': kwargs[k]=tuple(float(x) for x in kwargs[k])
 model=BitFirstUnifiedLM(**kwargs)
 src_sd=dict(payload['weights']); tgt_sd=model.state_dict(); new_sd={}; new_keys=[]
 for k,tens in tgt_sd.items():
  if k in src_sd and tuple(src_sd[k].shape)==tuple(tens.shape):
   new_sd[k]=src_sd[k].clone()
  else:
   # fresh parameters: keep constructor init; enforce zero-impact where needed
   v=tens.clone()
   if k in ('long_branch.res_gate_bits','long_branch.res_bias_bits','long_branch.core_inject_proj.weight') or k.startswith('long_branch.retr_lag_proj.'):
    v.zero_()
   elif k.startswith('long_branch.dilation_residual.'):
    if k.endswith('out_proj.weight') or k.endswith('mlp_out.weight') or '.film.' in k: v.zero_()
   elif k.startswith('long_branch.inblock_dilation.') or k.startswith('bit_core.core_dilation.') or k.startswith('fusion.hidden_dilation.'):
    if k.endswith('out_proj.weight'): v.zero_()
   new_sd[k]=v; new_keys.append(k)
 res=model.load_state_dict(new_sd,strict=False)
 if res.missing_keys or res.unexpected_keys: raise RuntimeError(f'{res}')
 meta=dict(payload.get('meta') or {})
 meta['arch_v66_upgrade']={'source':a.src,'per_bit_gate':bool(a.per_bit_gate),'dilation_residual_layers':int(a.dilation_residual_layers),'dilation_residual_windows':[int(x) for x in str(a.dilation_residual_windows).split(',') if x.strip()],'core_inject':bool(a.core_inject),'retr_lags':int(a.retr_lags),'inblock_dilation':bool(a.inblock_dilation),'dilation_mlp_hidden':int(a.dilation_mlp_hidden),'core_dilation_residual':bool(a.core_dilation_residual),'core_dilation_mode':str(a.core_dilation_mode),'dilation_retr_film':bool(a.dilation_retr_film),'fusion_hidden_dilation':bool(a.fusion_hidden_dilation),'new_keys':new_keys,'identity_init':True}
 params=param_count(model); meta['params']=params; meta['param_breakdown']=param_breakdown(model); meta['model_config']=dict(model.config); meta['eval_units']='bits_per_byte'
 save_unified_checkpoint(a.out,model,meta)
 print('ARCH_V66_UPGRADE',json.dumps({'out':a.out,'params':params,'breakdown':param_breakdown(model),'new_keys':new_keys}),flush=True)
if __name__=='__main__': main()
