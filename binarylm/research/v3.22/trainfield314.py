import argparse,hashlib,json,math,time
from pathlib import Path
import numpy as np,torch
from train295 import stats,gaps
from model import detach
from complement305 import Adaptive as Complement, MODES as FUSIONS
from discovery313 import Discovered as MultiResolution,MODES
from relative_context298 import context_stats as old_stats
from segment314 import Online
from transition314 import OnlineMarkov
from morphology import Grammar
from field314 import Structural

def context_stats(arr,mode,segment="base",inject="none",struct_mode="markov"):
 c=old_stats(arr,mode);features=[];struct=[]
 if segment=="base" and inject=="none":return c,None
 for row in arr:
  name=segment if segment!="base" else struct_mode
  if name=="legacy":p=Grammar(maxlen=8).run(row)[0];b=np.zeros_like(p)
  elif name in ("markov","markov_iid","markov_shuffle","robust"):
   p,b=OnlineMarkov(mode={"markov":"markov","markov_iid":"iid","markov_shuffle":"shuffle","robust":"robust"}[name]).run(row)
  else:p,b=Online(L=8,interval=256,window=2048,iterations=6,penalty=.3 if name!="dense" else 0.,mode="scramble" if name=="scramble" else "em").run(row)
  z=np.clip(np.log(np.clip(p,1e-6,1-1e-6)/np.clip(1-p,1e-6,1-1e-6)),-6,6);features.append(np.stack((np.expm1(np.maximum(-z,0)),np.expm1(np.maximum(z,0))),-1));struct.append(np.stack((2*p-1,2*b-1),-1))
 if segment!="base":c=torch.cat((c,torch.tensor(np.stack(features),dtype=c.dtype)[:,:,None,:]),-2)
 return c,torch.tensor(np.stack(struct),dtype=torch.float32)

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=list(MODES),default='resonance_local');p.add_argument('--seed',type=int,default=29601);p.add_argument('--width',type=int,default=48);p.add_argument('--steps',type=int,default=100);p.add_argument('--batch',type=int,default=2);p.add_argument('--chunk',type=int,default=128);p.add_argument('--eval-bits',type=int,default=2048);p.add_argument('--horizon',type=int,default=4);p.add_argument('--aux',type=float,default=.5);p.add_argument('--dev',default='corpus/confirmation.bin');p.add_argument('--train',default='corpus/train.bin');p.add_argument('--legacy-screen',action='store_true');p.add_argument('--contexts',choices=['literal','relative','joint'],default='literal');p.add_argument('--full',action='store_true');p.add_argument('--fusion',choices=FUSIONS,default='base');p.add_argument('--gain',type=float,default=.5);p.add_argument('--segment',choices=['base','em','dense','legacy','scramble','markov','markov_iid','markov_shuffle','robust'],default='base');p.add_argument('--inject',choices=['none','all','early','deep','zero','constant'],default='none');p.add_argument('--struct-mode',default='markov');p.add_argument('--out',required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);B,T=a.batch,a.chunk
 raw=[Path(f).read_bytes() for f in (a.train,a.dev)];tr,dv=[np.unpackbits(np.frombuffer(r,np.uint8)) for r in raw];starts=np.arange(B)*(len(tr)//B)+rng.integers(0,8,B);assert starts[-1]+a.steps*T<=len(tr)
 arr=np.stack([gaps(tr,i,a.steps*T,rng) for i in starts]);x=torch.tensor(arr).long();t0=time.monotonic();c,features=context_stats(arr,a.contexts,a.segment,a.inject,a.struct_mode);model=Structural(a.width,a.mode,a.inject);opt=torch.optim.AdamW(model.parameters(),lr=.001);s=None;fusion=Complement('full' if a.full else a.fusion,128,a.gain);hist=[]
 for i in range(a.steps):
  b=x[:,i*T:(i+1)*T];cc=c[:,i*T:(i+1)*T];n,s,e,k=model(b,s,None if features is None else features[:,i*T:(i+1)*T]);lp=fusion.forward(n,b,cc,k);loss=-lp.gather(-1,b[...,None]).mean()-n.gather(-1,b[...,None]).mean()-.25*e[1].gather(-1,b[:,None,:,None].expand(-1,e[1].shape[1],-1,-1)).mean();opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();s=detach(s);hist.append(float(-lp.detach().gather(-1,b[...,None]).mean()/math.log(2)))
  if (i+1)%20==0:print(a.mode,i+1,np.mean(hist[-20:]),flush=True)
 results={};model.eval()
 with torch.no_grad():
  for condition in ("clean","noise","flip"):
   noise=condition=="noise"
   rows=[]
   for j,off in enumerate([3,32773,65537,98311]):
    L=a.eval_bits;v0=gaps(dv,off,L,np.random.default_rng(99100+j)) if noise else dv[off:off+L];assert len(v0)==L;v0=1-v0 if condition=="flip" else v0;v=torch.tensor(v0)[None].long();c,features_dev=context_stats(v0[None],a.contexts,a.segment,a.inject,a.struct_mode);s=None;f=Complement('full' if a.full else a.fusion,128,a.gain);ll=nl=acc=0.
    for i in range(0,L,T):
     b=v[:,i:i+T];n,s,e,k=model(b,s,None if features_dev is None else features_dev[:,i:i+T]);lp=f.forward(n,b,c[:,i:i+T],k);ll+=float(-lp.gather(-1,b[...,None]).sum()/math.log(2));nl+=float(-n.gather(-1,b[...,None]).sum()/math.log(2));acc+=int((lp.argmax(-1)==b).sum())
    rows.append(dict(offset=off,bits=L,bpb=ll/L,neural_bpb=nl/L,accuracy=acc/L))
   results[condition]=dict(rows=rows,**{k:float(np.mean([r[k] for r in rows])) for k in ('bpb','neural_bpb','accuracy')})
 res=dict(args=vars(a),parameters=sum(p.numel() for p in model.parameters()),core_parameters=sum(p.numel() for p in model.core.parameters()),widths=model.widths,addresses=model.addresses,carrier=model.carrier,bits=B*T*a.steps,starts=starts.tolist(),train_sha256=hashlib.sha256(raw[0]).hexdigest(),dev_sha256=hashlib.sha256(raw[1]).hexdigest(),seconds=time.monotonic()-t0,results=results,history=hist);res["effective_groups"]=[getattr(b,"last_rank",None) for b in model.core.banks];res["active_fraction"]=[getattr(b,"last_active",None) for b in model.core.banks];Path(a.out).write_text(json.dumps(res,indent=2));print('DONE',[(k,v['bpb'],v['neural_bpb'],v['accuracy']) for k,v in results.items()],res['seconds'],flush=True)
if __name__=='__main__':main()
