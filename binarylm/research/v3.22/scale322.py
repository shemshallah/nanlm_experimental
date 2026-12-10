import argparse,json,math,resource,time,gc
from pathlib import Path
import torch,numpy as np
from field320 import GrowthField
from differentiate321 import expand_field
from associative322 import expand_addresses
from relative_context298 import context_stats
from complement305 import Adaptive
from model import detach
p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=1052);p.add_argument('--target',type=int,default=8000);p.add_argument('--out',required=True);a=p.parse_args();torch.manual_seed(32114);torch.set_num_threads(2);T=8
raw=np.unpackbits(np.frombuffer(Path('corpus/train.bin').read_bytes(),np.uint8));x=raw[100003:100019].astype(np.int64);bits=torch.tensor(x)[None];c=context_stats(x[None]);m=GrowthField(a.width,kind='base');opt=torch.optim.AdamW(m.parameters(),lr=.0003,foreach=False);f=Adaptive('base',128);s=None;hist=[];start=time.monotonic();before=sum(t.numel() for t in m.parameters());parity=None
for i in range(2):
 v=bits[:,i*T:(i+1)*T]
 if i==1:
  with torch.no_grad():old,*_=m(v,s)
  s=expand_addresses(m,s,m.core.banks[0].address*2,opt,'paired_memory',.25);expand_field(m,a.target,'paired',opt,True,.25);gc.collect()
  with torch.no_grad():new,*_=m(v,s)
  parity=float((old-new).abs().max());assert parity<5e-5;print('expansion logp max error',parity,flush=True)
 n,s,e,k,ob=m(v,s);lp=f.forward(n,v,c[:,i*T:(i+1)*T],k);loss=-lp.gather(-1,v[...,None]).mean()-n.gather(-1,v[...,None]).mean()-.25*e[1].gather(-1,v[:,None,:,None].expand(-1,8,-1,-1)).mean();opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);s=detach(s);del n,e,k,ob,lp,loss;hist.append(dict(grad_norm=float(gn)));print('step',i,hist[-1],flush=True)
assert all(torch.isfinite(t).all() for t in m.parameters());d=dict(width=a.width,ff_target=a.target,addresses=m.addresses,before=before,after=sum(t.numel() for t in m.parameters()),training_bits=16,history=hist,logp_max_error=parity,seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024);Path(a.out).write_text(json.dumps(d,indent=2));print('DONE',d,flush=True)
