import argparse,json,hashlib,time,math,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from model import Model,detach
from bit_lattice import codes
from multiscale_bits import MultiLattice
from morphology import Grammar,Suffix,CTW,Context

def gaps(data,start,L,rng):
 out=[];src=start
 while len(out)<L:
  n=min(int(rng.integers(128,769)),L-len(out));out.extend(data[src:src+n]);src+=n
  n=min(int(rng.integers(1,34)),L-len(out));out.extend(rng.integers(0,2,n))
 return np.asarray(out,dtype=np.int64)
class MorphModel(nn.Module):
 def __init__(self,d,mode):
  super().__init__();self.core=Model(d,'tied');self.mode=mode
 def forward(self,b,stats=None,state=None):
  B,T=b.shape;tail,bs,hist=(None,None,None) if state is None else state
  if tail is None:tail=b.new_zeros(B,8)
  catbits=torch.cat((tail,b),1);past=codes(catbits.unfold(1,8,1)[:,:T]);nexttail=catbits[:,-8:]
  m=self.core;z=m.inp(((past[...,None]>>torch.arange(8,device=b.device))&1).float()*2-1)+F.embedding(past,m.out[1].weight)*m.out[1].in_features**.5
  if self.mode in ('morph_feedback','morph_only_feedback'):
   p,ids,w=stats;z=z+F.embedding(ids,m.out[1].weight).mul(w[...,None]).sum(-2)*m.out[1].in_features**.5
  old,bankstates=(None,[None]*6) if bs is None else bs;old=z.new_zeros(B,4,z.shape[-1]) if old is None else old
  cat=torch.cat((old,z),1);h=z+m.local(cat.transpose(1,2)).transpose(1,2);states=[]
  for bank,s in zip(m.banks,bankstates):h,s=bank(h,s,m.mode);states.append(s)
  out=m.out(h);lp=F.log_softmax(out.reshape(B,T,2,128).logsumexp(-1),-1);neural=lp
  if stats is not None and self.mode!='morph_only_feedback':
   p=stats[0].clamp(1e-6,1-1e-6);slp=torch.stack((torch.log1p(-p),p.log()),-1);laws=torch.stack((lp,slp),1);obs=laws.gather(-1,b[:,None,:,None].expand(-1,2,-1,-1)).squeeze(-1)
   if hist is None:hist=obs.new_zeros(B,2,128)
   joined=torch.cat((hist,obs),-1);cs=F.pad(joined.cumsum(-1),(1,0));score=cs[...,128:128+T]-cs[...,:T];post=torch.logaddexp(F.log_softmax(score,1)+math.log(.98),torch.full_like(score,math.log(.01)));lp=torch.logsumexp(laws+post[...,None],1);hist=joined[:,:,-128:]
  return lp,(nexttail,(cat[:,-4:],states),hist),neural

def hierarchical(lp,c,alpha=4.):
 # Each level is a posterior with the preceding level as its prior. Skip
 # depth zero: marginal bias should stay in the neural distribution.
 p=lp.exp()[...,1]
 for d in range(1,c.shape[-2]):
  n=c[...,d,:].sum(-1);p=(c[...,d,1]+alpha*p)/(n+alpha)
 p=p.clamp(1e-6,1-1e-6);return torch.stack((torch.log1p(-p),p.log()),-1)

def depthmix(lp,c,b,hist,uniform=False):
 # Predictive hypotheses for all context lengths. Every hypothesis uses the
 # same neural prior; their evidence is evaluated on preceding bits only.
 n=c[...,1:,:].sum(-1);p=(c[...,1:,1]+8*lp.exp()[...,1,None])/(n+8);p=p.clamp(1e-6,1-1e-6)
 laws=torch.cat((lp[:,:,None,:],torch.stack((torch.log1p(-p),p.log()),-1)),2).transpose(1,2)
 B,H,T,_=laws.shape;obs=laws.gather(-1,b[:,None,:,None].expand(-1,H,-1,-1)).squeeze(-1)
 if hist is None:hist=obs.new_zeros(B,H,128)
 joined=torch.cat((hist,obs),-1);cs=F.pad(joined.cumsum(-1),(1,0));score=cs[...,128:128+T]-cs[...,:T]
 # Equal prior mass for the neural law and entire family of memory depths.
 base=score.new_full((1,H,1),-math.log(2*(H-1)));base[:,0]=-math.log(2.)
 # Downweight empty contexts; this is a support prior, not current-bit evidence.
 support=torch.cat((torch.ones_like(n[...,:1]),n/(n+2)),dim=-1).transpose(1,2).clamp_min(1e-6).log()
 post=F.log_softmax(base+support+(0 if uniform else score),1)
 post=torch.logaddexp(post+math.log(.98),base+math.log(.02))
 return torch.logsumexp(laws+post[...,None],1),joined[:,:,-128:]

def combine(lp,p,b,hist):
 B,T=b.shape;p=p.clamp(1e-6,1-1e-6);slp=torch.stack((torch.log1p(-p),p.log()),-1);laws=torch.stack((lp,slp),1);obs=laws.gather(-1,b[:,None,:,None].expand(-1,2,-1,-1)).squeeze(-1)
 if hist is None:hist=obs.new_zeros(B,2,128)
 joined=torch.cat((hist,obs),-1);cs=F.pad(joined.cumsum(-1),(1,0));score=cs[...,128:128+T]-cs[...,:T];post=torch.logaddexp(F.log_softmax(score,1)+math.log(.98),torch.full_like(score,math.log(.01)))
 return torch.logsumexp(laws+post[...,None],1),joined[:,:,-128:]

def build_stats(x,mode):
 if mode not in ('morph','morph_feedback','morph_only_feedback','suffix','fixed','ctw','lattice_ctw','lattice_suffix','lattice_morph','lattice_prior16','lattice_prior32','lattice_prior48','lattice_prior32a','lattice_depth16','lattice_depth32','lattice_depth48','lattice_depth32uniform'):return None,[]
 ps=[];ids=[];ws=[];models=[]
 if mode.startswith(('lattice_prior','lattice_depth')):
  for row in x:
   m=Context(int(''.join(c for c in mode if c.isdigit())));ps.append(m.run(row));models.append(m)
  return (torch.tensor(np.stack(ps)),),models
 for row in x:
  if mode in ('suffix','lattice_suffix','ctw','lattice_ctw'):m=CTW() if mode.endswith('ctw') else Suffix();p=m.run(row);i=np.zeros((len(row),4),np.int64);w=np.zeros_like(i,dtype=np.float32)
  else:m=Grammar(mode='fixed' if mode=='fixed' else 'recursive');p,i,w=m.run(row)
  models.append(m);ps.append(p);ids.append(i);ws.append(w)
 return tuple(torch.tensor(np.stack(a)) for a in (ps,ids,ws)),models

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',required=True,choices=['rolling','lattice_aux','morph','morph_feedback','morph_only_feedback','suffix','fixed','ctw','lattice_ctw','lattice_suffix','lattice_morph','lattice_prior16','lattice_prior32','lattice_prior48','lattice_prior32a','lattice_depth16','lattice_depth32','lattice_depth48','lattice_depth32uniform']);p.add_argument('--width',type=int,default=32);p.add_argument('--seed',type=int,default=29001);p.add_argument('--steps',type=int,default=200);p.add_argument('--batch',type=int,default=4);p.add_argument('--chunk',type=int,default=128);p.add_argument('--eval-bits',type=int,default=4096);p.add_argument('--eval-offsets',default='14339,32773,65537,105479');p.add_argument('--train-noise',action='store_true');p.add_argument('--train',default='corpus/train.bin');p.add_argument('--dev',default='corpus/dev.bin');p.add_argument('--out',required=True);a=p.parse_args()
 torch.set_num_threads(int(os.environ.get('TRAIN_THREADS','1')));torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);B,T=a.batch,a.chunk
 raw=[Path(f).read_bytes() for f in (a.train,a.dev)];tr,dv=[np.unpackbits(np.frombuffer(r,dtype=np.uint8)) for r in raw];starts=np.arange(B)*(len(tr)//B)+rng.integers(0,8,B);assert starts[-1]+a.steps*T<=len(tr)
 arr=np.stack([gaps(tr,i,a.steps*T,rng) if a.train_noise else tr[i:i+a.steps*T] for i in starts]);x=torch.tensor(arr).long();ts=time.monotonic();stats,grammars=build_stats(arr,a.mode);prep=time.monotonic()-ts
 model=MultiLattice(a.width,'lattice_aux') if a.mode.startswith('lattice') else MorphModel(a.width,a.mode);opt=torch.optim.AdamW(model.parameters(),lr=.001)
 s=None;mixstate=None;hist=[]
 for i in range(a.steps):
  b=x[:,i*T:(i+1)*T];opt.zero_grad(set_to_none=True)
  if a.mode.startswith('lattice'):
   n,s,extra=model(b,s);lp=n
   if stats is not None:
    if a.mode.startswith('lattice_prior'):lp=hierarchical(n,stats[0][:,i*T:(i+1)*T],16 if a.mode.endswith('a') else 4)
    elif a.mode.startswith('lattice_depth'):lp,mixstate=depthmix(n,stats[0][:,i*T:(i+1)*T],b,mixstate,a.mode.endswith('uniform'))
    else:lp,mixstate=combine(n,stats[0][:,i*T:(i+1)*T],b,mixstate)
   loss=-lp.gather(-1,b[...,None]).mean()-.25*extra[1].gather(-1,b[:,None,:,None].expand(-1,extra[1].shape[1],-1,-1)).mean()
   if stats is not None:loss=loss-.25*n.gather(-1,b[...,None]).mean()
  else:
   lp,s,n=model(b,None if stats is None else tuple(z[:,i*T:(i+1)*T] for z in stats),s);loss=-lp.gather(-1,b[...,None]).mean()
   if a.mode in ('morph','morph_feedback','suffix','fixed','ctw'):loss=loss-.25*n.gather(-1,b[...,None]).mean()
  loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();s=detach(s);mixstate=detach(mixstate);hist.append(float(-lp.detach().gather(-1,b[...,None]).mean()/math.log(2)))
  if (i+1)%50==0:print(a.mode,i+1,np.mean(hist[-50:]),flush=True)
 model.eval();results={}
 with torch.no_grad():
  for noise in (False,True):
   rows=[]
   for j,off in enumerate(map(int,a.eval_offsets.split(','))):
    L=a.eval_bits;row=gaps(dv,off,L,np.random.default_rng(99000+j)) if noise else dv[off:off+L];b=torch.tensor(row)[None].long();st,gg=build_stats(row[None],a.mode);s=None;mixstate=None;ll=acc=nl=0
    for k in range(0,L,T):
     v=b[:,k:k+T]
     if a.mode.startswith('lattice'):
      n,s,_=model(v,s);lp=n
      if st is not None:
       if a.mode.startswith('lattice_prior'):lp=hierarchical(n,st[0][:,k:k+T],16 if a.mode.endswith('a') else 4)
       elif a.mode.startswith('lattice_depth'):lp,mixstate=depthmix(n,st[0][:,k:k+T],v,mixstate,a.mode.endswith('uniform'))
       else:lp,mixstate=combine(n,st[0][:,k:k+T],v,mixstate)
     else:lp,s,n=model(v,None if st is None else tuple(z[:,k:k+T] for z in st),s)
     ll+=float(-lp.gather(-1,v[...,None]).sum()/math.log(2));nl+=float(-n.gather(-1,v[...,None]).sum()/math.log(2));acc+=int((lp.argmax(-1)==v).sum())
    r=dict(offset=off,bits=L,bpb=ll/L,neural_bpb=nl/L,accuracy=acc/L)
    if st is not None:
     pp=(hierarchical(torch.full((*b.shape,2),-math.log(2)),st[0],16 if a.mode.endswith('a') else 4)[...,1].exp() if a.mode.startswith('lattice_prior') else depthmix(torch.full((*b.shape,2),-math.log(2)),st[0],b,None,a.mode.endswith('uniform'))[0][...,1].exp() if a.mode.startswith('lattice_depth') else st[0]).clamp(1e-6,1-1e-6);r['stat_bpb']=float(-torch.where(b==1,pp.log2(),torch.log2(1-pp)).mean());r['objects']=gg[0].stats() if hasattr(gg[0],'stats') else None
    rows.append(r)
   results['noise' if noise else 'clean']=dict(rows=rows,bpb=np.mean([r['bpb'] for r in rows]),neural_bpb=np.mean([r['neural_bpb'] for r in rows]),accuracy=np.mean([r['accuracy'] for r in rows]))
 res=dict(args=vars(a),parameters=sum(p.numel() for p in model.parameters()),bits=B*T*a.steps,starts=starts.tolist(),train_sha256=hashlib.sha256(raw[0]).hexdigest(),dev_sha256=hashlib.sha256(raw[1]).hexdigest(),seconds=time.monotonic()-ts,prep_seconds=prep,training_objects=[g.stats() for g in grammars if isinstance(g,Grammar)],results=results,history=hist);Path(a.out).write_text(json.dumps(res,indent=2));print('DONE',[(k,v['bpb'],v['neural_bpb'],v['accuracy']) for k,v in results.items()],res['seconds'],flush=True)
if __name__=='__main__':main()
