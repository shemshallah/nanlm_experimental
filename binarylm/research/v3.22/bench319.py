import argparse,math,json,time
import numpy as np,torch
from pathlib import Path
from closure318 import Closure
from manifold319 import Manifold
from objects315 import Objects,ContextObject
from bench315 import make
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=31801);p.add_argument('--steps',type=int,default=200);p.add_argument('--mode',default='closed');p.add_argument('--task',default='dependent');p.add_argument('--H',type=int,default=3);p.add_argument('--aux',type=float,default=0.);p.add_argument('--rank',type=int,default=16);p.add_argument('--out',required=True);a=p.parse_args()
torch.set_num_threads(1);torch.manual_seed(a.seed);r=np.random.default_rng(a.seed)
if a.task=='dependent':tr,_=make(r,12000,True);dv,_=make(r,2000,True)
elif a.task=='iid':tr=r.integers(2,size=60000);dv=r.integers(2,size=10000)
else:
 def markov(n):
  x=r.integers(2,size=n)
  for t in range(3,n):x[t]=x[t-1]^x[t-3]^int(r.random()<.08)
  return x
 tr=markov(60000);dv=markov(10000)
m=Manifold(a.rank,a.mode.split('_')[1]) if a.mode.startswith('manifold_') else Objects(k=24) if a.mode=='flat24' else Objects() if a.mode=='flat' else (ContextObject() if a.mode=='context' else Closure(H=a.H,mode=a.mode));o=torch.optim.AdamW(m.parameters(),lr=.025);ts=time.monotonic();hist=[]
for i in range(a.steps):
 st=r.integers(0,len(tr)-64,16);x=torch.tensor(tr[st[:,None]+np.arange(64)]).long();
 if isinstance(m,Manifold):
  _,s=m.block_logprob(x[:,:8]); ll,_=m.block_logprob(x[:,8:],s);loss=-ll.mean()/56
 else:
  lp,*_=m(x);loss=-lp[:,8:].gather(-1,x[:,8:,None]).mean();
 if a.aux:
  codes=(x.unfold(1,a.H,1)*(2**torch.arange(a.H-1,-1,-1))).sum(-1);loss=loss-a.aux*m.priors[:,:codes.shape[1]].clamp_min(1e-20).log().gather(-1,codes[...,None]).mean()/a.H
 o.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);o.step();hist.append(float(loss.detach()/math.log(2)))
with torch.no_grad():
 state=None;ls=[];acc=[]
 for x in torch.tensor(dv[3:8195])[None].long().split(128,1):
  lp,state,*_=m(x,state);ls.append(-lp.gather(-1,x[...,None]).squeeze(-1)/math.log(2));acc.append(lp.argmax(-1)==x)
 loss=float(torch.cat(ls,1)[:,128:].mean());accuracy=float(torch.cat(acc,1)[:,128:].float().mean())
res=dict(args=vars(a),parameters=sum(p.numel() for p in m.parameters()),train_bits=a.steps*16*64,loss=loss,accuracy=accuracy,seconds=time.monotonic()-ts,history=hist);Path(a.out).write_text(json.dumps(res,indent=2));print(res['loss'],res['accuracy'],res['seconds'],flush=True)
