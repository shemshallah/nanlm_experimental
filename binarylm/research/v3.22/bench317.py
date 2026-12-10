"""Unsegmented raw-bit transfer benchmark; tags and scoring offsets only in generator.
Common and rare contexts share future laws, with hidden randomized class assignment.
No class identities, record alignment, or target positions enter learner."""
import numpy as np,json
from pathlib import Path
from predictive317 import Predictive
from morphology import Context

def generate(seed,kind):
 r=np.random.default_rng(seed);tags=r.choice(65536,128,replace=False);cls=r.integers(0,4,128)
 seq=np.r_[r.integers(0,32,4000),np.tile(np.arange(32,128),4),r.integers(32,128,768)]
 bits=[];target=[];warm=4384
 for n,j in enumerate(seq):
  a=int(cls[j]>>1);b=int(cls[j]&1);u=int(r.integers(0,2));out=int(r.random()<(.9 if a^b else .1))
  future=[u,u^a,u^a^b,u^b] if kind=='parity' else [a,b,a^b,a]
  if kind=='null':out=int(r.integers(0,2));future=r.integers(0,2,4).tolist()
  bits.extend([(int(tags[j])>>k)&1 for k in range(15,-1,-1)]);target.append(len(bits));bits.extend([out,*future])
 return np.array(bits,np.int64),np.array(target[warm:]),warm*21

def loss(p,x):return float(-np.log2(np.where(x,p,1-p).clip(1e-8)).mean())
def main():
 results=[]
 for kind in ('parity','marginal','null'):
  for seed in range(31701,31706):
   x,idx,start=generate(seed,kind);ct=Context(16).run(x);p=np.full(len(x),.5)
   # Same hierarchical prior across every arm, including no-peer baseline.
   for d in range(1,17):p=(ct[:,d,1]+4*p)/(ct[:,d].sum(-1)+4)
   row=dict(kind=kind,seed=seed,bits=len(x),eval_bits=len(x)-start,base=loss(p[idx],x[idx]),base_all=loss(p[start:],x[start:]))
   for name,mode,soft in [('joint','joint',True),('joint_hard','joint',False),('marginal','marginal',True),('random','random',True)]:
    v=Predictive(16,mode,soft,minimum=3).run(x);peer=v[:,1];own=v[:,0]
    # Backoff to peer law only when a peer is present; discount relative to own evidence.
    pp=(peer[:,1]+2*p)/(peer.sum(-1)+2);q=(own[:,1]+8*pp)/(own.sum(-1)+8)
    # Matched shrinkage control independent of peer evidence.
    q=np.where(peer.sum(-1)>0,q,p)
    row[name]=loss(q[idx],x[idx]);row[name+'_all']=loss(q[start:],x[start:]);row[name+'_coverage']=float((peer[idx].sum(-1)>0).mean())
   results.append(row);print(row,flush=True)
 Path('results317/synthetic.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
