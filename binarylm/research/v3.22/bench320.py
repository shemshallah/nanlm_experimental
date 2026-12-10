import argparse,math,json,time
import numpy as np,torch
from pathlib import Path
from growth320 import Growing,priority
from bench315 import make
p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--mode',required=True);p.add_argument('--steps',type=int,default=240);p.add_argument('--task',default='dependent');p.add_argument('--early',action='store_true');p.add_argument('--out',required=True);a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(a.seed);r=np.random.default_rng(a.seed)
if a.task=='dependent':tr,_=make(r,12000,True);dv,_=make(r,2000,True)
elif a.task=='iid':tr=r.integers(2,size=60000);dv=r.integers(2,size=10000)
else:
 def markov(n):
  x=r.integers(2,size=n)
  for t in range(3,n):x[t]=x[t-1]^x[t-3]^int(r.random()<.08)
  return x
 tr=markov(60000);dv=markov(10000)
m=Growing(32 if a.mode=='fixed32' else 8);o=torch.optim.AdamW(m.parameters(),lr=.025);hist=[];events=[];ts=time.monotonic();schedule={a.steps//4:12,a.steps//2:16,3*a.steps//4:32}
if a.early:schedule={a.steps//12:12,a.steps//6:16,a.steps//3:32}
for i in range(a.steps):
 st=r.integers(0,len(tr)-64,16);x=torch.tensor(tr[st[:,None]+np.arange(64)]).long()
 if i in schedule:
  target=schedule[i];before=m.block_logprob(x)[0].detach();old=m.rank
  if a.mode in ('evidence','random','exact','restart','routed','bitroute','routed_random'):
   n=target-old;idx=(priority(m,x).argsort(descending=True) if a.mode in ('evidence','routed','bitroute') else torch.randperm(old))[:n];m,parent,w=m.split(idx,noise=0. if a.mode in ('exact','routed','bitroute','routed_random') else .05,routing={'routed':'random','routed_random':'random','bitroute':'bit'}.get(a.mode,'uniform'))
   if a.mode=='restart':m=Growing(target)
  after=m.block_logprob(x)[0].detach();events.append(dict(step=i,old=old,new=m.rank,mean_loss_jump=float((before-after).mean()/64/math.log(2))));o=torch.optim.AdamW(m.parameters(),lr=.025)
 _,s=m.block_logprob(x[:,:8]);ll,_=m.block_logprob(x[:,8:],s);loss=-ll.mean()/56;o.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);o.step();hist.append(float(loss.detach()/math.log(2)))
with torch.no_grad():
 s=None;ls=[]
 for x in torch.tensor(dv[3:8195])[None].long().split(128,1):
  lp,s,*_=m(x,s);ls.append(-lp.gather(-1,x[...,None]).squeeze(-1)/math.log(2))
 loss=float(torch.cat(ls,1)[:,128:].mean())
res=dict(args=vars(a),loss=loss,rank=m.rank,params=sum(p.numel() for p in m.parameters()),events=events,history=hist,bits=a.steps*1024,seconds=time.monotonic()-ts);Path(a.out).write_text(json.dumps(res,indent=2));print(a.mode,a.seed,loss,res['seconds'],flush=True)
