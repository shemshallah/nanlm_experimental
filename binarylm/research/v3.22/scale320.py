import argparse,json,math,resource,time
from pathlib import Path
import torch,numpy as np
from field320 import GrowthField as ObjectField
from relative_context298 import context_stats
from complement305 import Adaptive
from model import detach
p=argparse.ArgumentParser();p.add_argument('--width',type=int,required=True);p.add_argument('--out',required=True);a=p.parse_args();torch.manual_seed(31614);torch.set_num_threads(2);T=8
raw=np.unpackbits(np.frombuffer(Path('corpus/train.bin').read_bytes(),np.uint8));x=raw[100003:100019].astype(np.int64);bits=torch.tensor(x)[None];c=context_stats(x[None]);m=ObjectField(a.width,kind='joint_growth_routed');opt=torch.optim.AdamW(m.parameters(),lr=.0003,foreach=False);f=Adaptive('base',128);s=None;hist=[];start=time.monotonic()
for i in range(2):
 if i==1:s=m.expand(bits[:,:T],s,opt,12)
 v=bits[:,i*T:(i+1)*T];n,s,e,k,ob=m(v,s);lp=f.forward(n,v,c[:,i*T:(i+1)*T],k);loss=-lp.gather(-1,v[...,None]).mean()-n.gather(-1,v[...,None]).mean()-.25*e[1].gather(-1,v[:,None,:,None].expand(-1,8,-1,-1)).mean()-.5*ob.gather(-1,v[...,None]).mean();opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();s=detach(s);hist.append(dict(loss=float(loss.detach()),grad_norm=float(gn)));print('step',i,hist[-1],flush=True)
opt.zero_grad(set_to_none=True);assert all(torch.isfinite(t).all() for t in m.parameters());d=dict(width=a.width,parameters=sum(t.numel() for t in m.parameters()),training_bits=16,history=hist,seconds=time.monotonic()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024);Path(a.out).write_text(json.dumps(d,indent=2));print('DONE',d,flush=True)
