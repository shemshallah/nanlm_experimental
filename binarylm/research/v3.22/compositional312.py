"""Controlled operator learning. Explicit task labels, NOT autonomous language abstraction.
Train single signed-permutation transformations on random unit vectors; evaluate on
new vectors and two/three-step compositions with no evaluation-time updates.
All arms have equal memory dimensions (4 operators x 8 features x 8 values).
"""
import json, torch, math
import torch.nn.functional as F
from pathlib import Path

def experiment(seed,mode):
 g=torch.Generator().manual_seed(seed);D=8;O=4
 perm=torch.stack([torch.randperm(D,generator=g) for _ in range(O)])
 sign=torch.randint(0,2,(O,D),generator=g).double()*2-1
 train=F.normalize(torch.randn(4,24,D,generator=g,dtype=torch.double),dim=-1)
 test=F.normalize(torch.randn(64,D,generator=g,dtype=torch.double),dim=-1)
 # Isometric embedding of the additive 12-d coordinate system in 32 dims.
 proj=torch.linalg.qr(torch.randn(O*D,O+D,generator=g,dtype=torch.double)).Q.T
 def target(o,x):return x[...,perm[o]]*sign[o]
 def feat(o,x):
  code=F.one_hot(torch.as_tensor(o),O).to(x)
  code=code.expand(*x.shape[:-1],O)
  if mode in ('bound','shuffled'):return (code[...,None]*x[...,None,:]).flatten(-2)
  return torch.cat((code,x),-1)@proj/math.sqrt(2)
 M=torch.zeros(O*D,D,dtype=torch.double)
 # Same corrective memory rule used by the banks, with fixed .9999 retention.
 for _ in range(12):
  for i in torch.randperm(O*24,generator=g).tolist():
   o,j=divmod(i,24);x=train[o,j];label=int(torch.randint(O,(1,),generator=g)) if mode=='shuffled' else o
   k=feat(label,x);M=.9999*M+torch.outer(k,target(o,x)-k@(.9999*M))
 def metric(depth):
  # Never train on sequences of operators: only single-step acquisitions.
  total=[];cos=[];signmatch=[]
  from itertools import product
  for seq in product(range(O),repeat=depth):
   a=b=test.clone()
   for o in seq:
    a=feat(o,a)@M;b=target(o,b)
    # Unit norm is an explicit task property, applied to all arms.
    a=F.normalize(a,dim=-1)
   total.append(((a-b)**2).sum(-1).mean().item());cos.append((a*b).sum(-1).mean().item());signmatch.append((a.sign()==b.sign()).double().mean().item())
  return {'squared_error':sum(total)/len(total),'cosine':sum(cos)/len(cos),'sign_accuracy':sum(signmatch)/len(signmatch),'cases':len(total)*len(test)}
 return {str(d):metric(d) for d in (1,2,3)}
if __name__=='__main__':
 torch.set_num_threads(1)
 rows={m:[experiment(s,m) for s in (31201,31202,31203,31204,31205)] for m in ('bound','additive','shuffled')}
 means={m:{str(d):{k:sum(v[str(d)][k] for v in a)/len(a) for k in ('squared_error','cosine','sign_accuracy')} for d in (1,2,3)} for m,a in rows.items()}
 Path('results312/compositional.json').write_text(json.dumps({'runs':rows,'means':means},indent=2));print(json.dumps(means,indent=2))
