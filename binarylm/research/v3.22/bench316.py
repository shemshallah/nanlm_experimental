import argparse,json,math,time
import numpy as np,torch
from objects315 import Objects
from hierarchy316 import Hierarchy
from pathlib import Path
P=['001','0110','10111','110001','1110101']
def make(r,n,dep=False,switch=False):
 bits=[];end=[];j=int(r.integers(5));q=int(r.integers(2))
 for i in range(n):
  p=P[j];bits.extend(map(int,p));end.extend([0]*(len(p)-1)+[1]);q^=int(r.random()<.04);j=(j+(1 if q==0 else -1))%5 if switch and r.random()<.95 else ((j+1)%5 if dep and r.random()<.9 else int(r.integers(5)))
 return np.array(bits),np.array(end)
def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=31501);p.add_argument('--steps',type=int,default=300);p.add_argument('--mode',default='factor');p.add_argument('--switch',action='store_true');p.add_argument('--dep',action='store_true');p.add_argument('--noise',action='store_true');p.add_argument('--out',required=True);a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(a.seed);r=np.random.default_rng(a.seed);m=Hierarchy(mode=a.mode) if a.mode in ('hier','reset','linked') else Objects(k=16 if a.mode=='flat16' else (9 if a.mode=='flat9' else 8));o=torch.optim.AdamW(m.parameters(),lr=.03);tr,_=make(r,12000,a.dep,a.switch);dv,bd=make(r,1200,a.dep,a.switch);dv=dv[3:4099];bd=bd[3:4099]
 if a.noise:tr=r.integers(2,size=len(tr));dv=r.integers(2,size=len(dv))
 ts=time.monotonic();hist=[]
 for i in range(a.steps):
  st=r.integers(0,len(tr)-64,16);x=torch.tensor(tr[st[:,None]+np.arange(64)]);lp,*_=m(x);loss=-lp[:,8:].gather(-1,x[:,8:,None]).mean();o.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True);o.step();hist.append(float(loss.detach()/math.log(2)))
  if (i+1)%100==0:print(i+1,np.mean(hist[-20:]),flush=True)
 with torch.no_grad():
  s=None;lp=[];b=[]
  for x in torch.tensor(dv)[None].split(128,1):
   l,s,z,_=m(x,s);lp.append(l);b.append(z)
  l=torch.cat(lp,1)[0,128:];z=torch.cat(b,1)[0,128:].numpy();y=dv[128:];t=bd[128:];pred=z>=.5;f1=2*(pred*t).sum()/max(1,pred.sum()+t.sum());loss=float(-l.gather(-1,torch.tensor(y)[:,None]).mean()/math.log(2));res=dict(args=vars(a),loss=loss,accuracy=float((l.argmax(-1).numpy()==y).mean()),f1=float(f1),boundary_rate=float(pred.mean()),params=sum(p.numel() for p in m.parameters()),train_bits=a.steps*16*64,seconds=time.monotonic()-ts,history=hist);Path(a.out).write_text(json.dumps(res,indent=2));print('DONE',loss,f1,res['seconds'],flush=True)
if __name__=='__main__':main()
