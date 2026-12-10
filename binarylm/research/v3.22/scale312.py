"""Matched fresh-width optimizer smoke, CPU. No checkpoint weights retained."""
import argparse, hashlib, json, math, time, resource
from pathlib import Path
import numpy as np
import torch
from model import detach
from superposition312 import Superposed as MultiResolution
from relative_context298 import context_stats
from complement305 import Adaptive as Fusion, MODES as FUSIONS
from train295 import gaps

def main():
 p=argparse.ArgumentParser();p.add_argument('--width',type=int,required=True);p.add_argument('--steps',type=int,default=16);p.add_argument('--chunk',type=int,default=32);p.add_argument('--eval-bits',type=int,default=128);p.add_argument('--seed',type=int,default=30101);p.add_argument('--threads',type=int,default=3);p.add_argument('--mode',default='resonance_local');p.add_argument('--fusion',choices=FUSIONS,default='base');p.add_argument('--out',required=True);a=p.parse_args();torch.set_num_threads(a.threads);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);T=a.chunk
 train=Path('corpus/train.bin').read_bytes();dev=Path('corpus/confirmation.bin').read_bytes();tr=np.unpackbits(np.frombuffer(train,np.uint8));dv=np.unpackbits(np.frombuffer(dev,np.uint8));x=torch.tensor(gaps(tr,100003,a.steps*T,rng))[None].long();c=context_stats(x.numpy());model=MultiResolution(a.width,a.mode); opt=torch.optim.AdamW(model.parameters(),lr=.0003,foreach=False);count=sum(p.numel() for p in model.parameters());print('model',count,flush=True)
 def audit():
  result={};model.eval()
  with torch.no_grad():
   for cond in ('clean','noise'):
    rows=[]
    for j,off in enumerate((3,32773)):
     L=a.eval_bits;v=torch.tensor(dv[off:off+L] if cond=='clean' else gaps(dv,off,L,np.random.default_rng(99100+j)))[None].long();cc=context_stats(v.numpy());s=None;f=Fusion(a.fusion,128);ll=nl=acc=0.
     for i in range(0,L,T):
      b=v[:,i:i+T];n,s,e,k=model(b,s);lp=f.forward(n,b,cc[:,i:i+T],k);ll+=float(-lp.gather(-1,b[...,None]).sum()/math.log(2));nl+=float(-n.gather(-1,b[...,None]).sum()/math.log(2));acc+=int((lp.argmax(-1)==b).sum())
     rows.append([ll/L,nl/L,acc/L])
    result[cond]=dict(zip(('bpb','neural_bpb','accuracy'),np.mean(rows,0).tolist()))
  model.train();return result
 before=audit();print('before',before,flush=True);s=None;f=Fusion(a.fusion,128);history=[];start=time.monotonic()
 for i in range(a.steps):
  b=x[:,i*T:(i+1)*T];n,s,e,k=model(b,s);lp=f.forward(n,b,c[:,i*T:(i+1)*T],k);loss=-lp.gather(-1,b[...,None]).mean()-n.gather(-1,b[...,None]).mean()-.25*e[1].gather(-1,b[:,None,:,None].expand(-1,8,-1,-1)).mean();opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();s=detach(s);history.append(dict(loss=float(loss.detach()),integrated=float(-lp.detach().gather(-1,b[...,None]).mean()/math.log(2)),grad_norm=float(gn)));print('step',i+1,history[-1],flush=True)
 seconds=time.monotonic()-start;opt.zero_grad(set_to_none=True);assert all(torch.isfinite(t).all() for t in model.parameters());after=audit();result=dict(args=vars(a),parameters=count,widths=model.widths,addresses=model.addresses,carrier=model.carrier,training_bits=a.steps*T,train_sha256=hashlib.sha256(train).hexdigest(),dev_sha256=hashlib.sha256(dev).hexdigest(),before=before,after=after,train_seconds=seconds,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,history=history);Path(a.out).write_text(json.dumps(result,indent=2));print('DONE',result['after'],seconds,flush=True)
if __name__=='__main__':main()
