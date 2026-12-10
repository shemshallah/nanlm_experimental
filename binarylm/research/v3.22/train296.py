import argparse,hashlib,json,math,time
from pathlib import Path
import numpy as np,torch
from train295 import stats,gaps
from model import detach
from symbiotic293 import Fusion
from simulation296 import DevelopmentalLattice,rollout_loss,state_loss

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['base','direct','branch','feedback','branch_full','state','state_wrong','base_full'],default='base');p.add_argument('--seed',type=int,default=29601);p.add_argument('--width',type=int,default=48);p.add_argument('--steps',type=int,default=100);p.add_argument('--batch',type=int,default=2);p.add_argument('--chunk',type=int,default=128);p.add_argument('--eval-bits',type=int,default=2048);p.add_argument('--horizon',type=int,default=4);p.add_argument('--aux',type=float,default=.5);p.add_argument('--dev',default='corpus/confirmation.bin');p.add_argument('--train',default='corpus/train.bin');p.add_argument('--legacy-screen',action='store_true');p.add_argument('--out',required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);B,T=a.batch,a.chunk
 raw=[Path(f).read_bytes() for f in (a.train,a.dev)];tr,dv=[np.unpackbits(np.frombuffer(r,np.uint8)) for r in raw];starts=np.arange(B)*(len(tr)//B)+rng.integers(0,8,B);assert starts[-1]+a.steps*T<=len(tr)
 arr=np.stack([gaps(tr,i,a.steps*T,rng) for i in starts]);x=torch.tensor(arr).long();t0=time.monotonic();c=stats(arr,'joint_literal');model=DevelopmentalLattice(a.width,mode='branch' if a.mode=='branch_full' else 'base' if a.mode=='base_full' else a.mode,horizon=a.horizon,state_head=not a.legacy_screen);opt=torch.optim.AdamW(model.parameters(),lr=.001);s=None;fusion=Fusion('full' if a.mode in ('branch_full','base_full') else 'base',128);hist=[]
 for i in range(a.steps):
  b=x[:,i*T:(i+1)*T];cc=c[:,i*T:(i+1)*T];n,s,e,k,law=model(b,s);lp=fusion.forward(n,b,cc,k);loss=-lp.gather(-1,b[...,None]).mean()-n.gather(-1,b[...,None]).mean()-.25*e[1].gather(-1,b[:,None,:,None].expand(-1,8,-1,-1)).mean();loss=loss+(a.aux*rollout_loss(law,n,b,a.horizon) if law is not None else 0);loss=loss+(a.aux*state_loss(model.future_state,k,b,a.horizon,a.mode=='state_wrong') if a.mode in ('state','state_wrong') else 0);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();s=detach(s);hist.append(float(-lp.detach().gather(-1,b[...,None]).mean()/math.log(2)))
  if (i+1)%20==0:print(a.mode,i+1,np.mean(hist[-20:]),flush=True)
 results={};model.eval()
 with torch.no_grad():
  for noise in (False,True):
   rows=[]
   for j,off in enumerate([3,32773,65537,98311]):
    L=a.eval_bits;v0=gaps(dv,off,L,np.random.default_rng(99100+j)) if noise else dv[off:off+L];assert len(v0)==L;v=torch.tensor(v0)[None].long();c=stats(v0[None],'joint_literal');s=None;f=Fusion('full' if a.mode in ('branch_full','base_full') else 'base',128);ll=nl=acc=0.
    for i in range(0,L,T):
     b=v[:,i:i+T];n,s,e,k,law=model(b,s);lp=f.forward(n,b,c[:,i:i+T],k);ll+=float(-lp.gather(-1,b[...,None]).sum()/math.log(2));nl+=float(-n.gather(-1,b[...,None]).sum()/math.log(2));acc+=int((lp.argmax(-1)==b).sum())
    rows.append(dict(offset=off,bits=L,bpb=ll/L,neural_bpb=nl/L,accuracy=acc/L))
   results['noise' if noise else 'clean']=dict(rows=rows,**{k:float(np.mean([r[k] for r in rows])) for k in ('bpb','neural_bpb','accuracy')})
 res=dict(args=vars(a),parameters=sum(p.numel() for p in model.parameters()),core_parameters=sum(p.numel() for p in model.core.parameters()),bits=B*T*a.steps,starts=starts.tolist(),train_sha256=hashlib.sha256(raw[0]).hexdigest(),dev_sha256=hashlib.sha256(raw[1]).hexdigest(),seconds=time.monotonic()-t0,results=results,history=hist);Path(a.out).write_text(json.dumps(res,indent=2));print('DONE',[(k,v['bpb'],v['neural_bpb'],v['accuracy']) for k,v in results.items()],res['seconds'],flush=True)
if __name__=='__main__':main()
