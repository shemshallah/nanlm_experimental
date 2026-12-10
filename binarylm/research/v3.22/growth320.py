"""Exact stochastic state refinement, with optional post-refinement specialization."""
import torch, math
from manifold319 import Manifold

class Growing(Manifold):
 def __init__(self,rank=8):
  super().__init__(rank,'shift' if rank&(rank-1)==0 else 'random')
 def forward(self,x,s=None):
  lp,s,_,ids=super().forward(x,s)
  # Observable uncertainty, invariant under exact state refinement.
  u=-(lp.exp()*lp).sum(-1)/math.log(2)
  return lp,s,u,ids
 @torch.no_grad()
 def split(self,selected,noise=0.,routing="uniform"):
  parent=torch.cat((torch.arange(self.rank,device=self.logits.device),torch.as_tensor(selected,device=self.logits.device,dtype=torch.long)))
  count=torch.bincount(parent,minlength=self.rank);w=count[parent].to(self.logits.dtype).reciprocal()
  new=Growing(len(parent)).to(self.logits)
  A=self.operators().permute(1,0,2)
  weights=w.expand(len(parent),2,-1).clone()
  if routing!='uniform':
   for j in range(self.rank):
    children=(parent==j).nonzero().flatten()
    if len(children)>1:
     if routing=='bit':
      z=torch.tensor([[2.,-2.],[-2.,2.]],device=A.device,dtype=A.dtype).expand(len(parent),-1,-1)
     else: z=torch.randn(len(parent),2,len(children),device=A.device,dtype=A.dtype)*2
     weights[:,:,children]=z.softmax(-1)
  new.logits.copy_((A[parent][:,:,parent]*weights).log())
  new.initial.copy_((self.initial.softmax(-1)[parent]*w).log());new.emb.copy_(self.emb[parent])
  if noise: new.logits.add_(torch.randn_like(new.logits)*noise)
  return new,parent,w

def lift(s,parent,w):return None if s is None else s[...,parent]*w

def priority(model,x):
 with torch.no_grad():
  lp,_,_,ids=model(x);prior=torch.cat((model.start(x.shape[0])[:,None],ids[:,:-1]),1)
  surprise=-lp.gather(-1,x[...,None]);return (prior*surprise).sum((0,1))
