"""Positive observable operators: a stationary nonnegative tensor train over arbitrary horizons.
Rows index source state; joint law over emitted bit and next state is normalized.
No supplied boundaries, hard decoding, or explicit future enumeration in the filter.
"""
import math
import torch
from torch import nn

class Manifold(nn.Module):
 def __init__(self,rank=16,mode='shift'):
  super().__init__(); self.rank=rank; self.mode=mode
  self.initial=nn.Parameter(torch.zeros(rank)); self.emb=nn.Parameter(torch.randn(rank,8)*.2)
  if mode.startswith('anchor'):
   self.bit=nn.Parameter(torch.randn(rank,2)*.1);self.redirect=nn.Parameter(torch.full((rank,2),-2.));self.left=nn.Parameter(torch.randn(2,rank,4)*.5);self.right=nn.Parameter(torch.randn(2,4,rank)*.5)
   return
  self.logits=nn.Parameter(torch.randn(rank,2,rank)*.5)
  if mode in ('shift','sharp','fixed','permuted'):
   if rank&(rank-1): raise ValueError('shift requires power of two rank')
   with torch.no_grad():
    self.logits.sub_(8. if mode=='sharp' else 3.)
    perm=torch.stack([torch.randperm(rank),torch.randperm(rank)]) if mode=='permuted' else None
    for j in range(rank):
     for b in range(2): self.logits[j,b,(2*j+b)%rank if perm is None else int(perm[b,j])]=2.5
  if mode=='emission':
   self.emission=nn.Parameter(torch.randn(rank,2)*.5)
 def operators(self):
  if self.mode.startswith('anchor'):
   p=self.bit.softmax(-1);j=torch.arange(self.rank,device=p.device);idx=(2*j[:,None]+torch.arange(2,device=p.device)[None,:])%self.rank
   local=torch.zeros(self.rank,2,self.rank,device=p.device,dtype=p.dtype).scatter(-1,idx[...,None],1.)
   gate=self.redirect.sigmoid()[...,None];other=((self.left.softmax(-1)@self.right.softmax(-1)) if self.mode=='anchorprob' else (self.left@self.right).softmax(-1)).permute(1,0,2)
   if self.mode=='anchorstatic':gate=gate*0
   a=p[...,None]*((1-gate)*local+gate*other)
  elif self.mode=='fixed':
   p=self.logits.logsumexp(-1).softmax(-1);j=torch.arange(self.rank,device=p.device);idx=(2*j[:,None]+torch.arange(2,device=p.device)[None,:])%self.rank;a=torch.zeros_like(self.logits).scatter(-1,idx[...,None],p[...,None])
  elif self.mode=='emission':
   a=self.logits.mean(1).softmax(-1)[:,None,:]*self.emission.softmax(-1)[:,:,None]
  else:a=self.logits.flatten(1).softmax(-1).reshape_as(self.logits)
  return a.permute(1,0,2).contiguous()
 def start(self,B):return self.initial.softmax(-1).expand(B,-1)
 def forward(self,x,s=None):
  if self.mode=='anchorprob':return self.factor_forward(x,s)
  A=self.operators();s=self.start(x.shape[0]) if s is None else s
  p=[];f=[];u=[]
  for b in x.unbind(1):
   law=s@A.sum(-1).T; p.append(law.clamp_min(1e-30).log())
   s=torch.bmm(s[:,None,:],A[b]).squeeze(1);s=s/s.sum(-1,keepdim=True).clamp_min(1e-30)
   f.append(s);u.append(-(s*s.clamp_min(1e-30).log()).sum(-1)/math.log(self.rank))
  return torch.stack(p,1),s,torch.stack(u,1),torch.stack(f,1)
 def factor_forward(self,x,s=None):
  """Matrix-free update: deterministic shift + stochastic low-rank redirect."""
  s=self.start(x.shape[0]) if s is None else s
  prob=self.bit.softmax(-1).T;gate=self.redirect.sigmoid().T;L=self.left.softmax(-1);R=self.right.softmax(-1)
  j=torch.arange(self.rank,device=x.device);p=[];f=[];u=[]
  for b in x.unbind(1):
   law=s@prob.T;p.append(law.clamp_min(1e-30).log());w=s*prob[b];g=gate[b]
   dest=(2*j[None,:]+b[:,None])%self.rank
   local=torch.zeros_like(s).scatter_add(1,dest,w*(1-g));remote=torch.bmm(torch.bmm((w*g)[:,None,:],L[b]),R[b]).squeeze(1)
   s=(local+remote);s=s/s.sum(-1,keepdim=True).clamp_min(1e-30);f.append(s);u.append(-(s*s.clamp_min(1e-30).log()).sum(-1)/math.log(self.rank))
  return torch.stack(p,1),s,torch.stack(u,1),torch.stack(f,1)
 def prefix_prob(self,s,seq):
  A=self.operators()
  for b in seq: s=s@A[b]
  return s.sum(-1)
 def block_logprob(self,x,s=None):
  """Balanced tree contraction, exact normalized scaling. O(log T) serial depth."""
  A=self.operators();s=self.start(x.shape[0]) if s is None else s
  m=A[x];z=m.sum((-2,-1),keepdim=True);m=m/z;scale=z.squeeze(-1).squeeze(-1).log()
  while m.shape[1]>1:
   n=m.shape[1]//2;v=m[:,0:2*n:2]@m[:,1:2*n:2];z=v.sum((-2,-1),keepdim=True);v=v/z.clamp_min(1e-30);l=scale[:,0:2*n:2]+scale[:,1:2*n:2]+z.squeeze(-1).squeeze(-1).clamp_min(1e-30).log()
   if m.shape[1]%2:v=torch.cat((v,m[:,-1:]),1);l=torch.cat((l,scale[:,-1:]),1)
   m,scale=v,l
  s=torch.bmm(s[:,None,:],m[:,0]).squeeze(1);z=s.sum(-1);return scale[:,0]+z.clamp_min(1e-30).log(),s/z[:,None].clamp_min(1e-30)
