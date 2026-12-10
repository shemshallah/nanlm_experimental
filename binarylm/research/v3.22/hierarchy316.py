"""Hierarchical renewal filter with shared objects and persistent regimes."""
import torch
from torch import nn
class Hierarchy(nn.Module):
 def __init__(self,k=8,L=8,rank=8,r=2,mode='hier'):
  super().__init__();self.k=k;self.L=L;self.r=r;self.mode=mode
  self.emb=nn.Parameter(torch.randn(k,rank)*.7);self.pos=nn.Parameter(torch.randn(L,rank)*.7);self.bias=nn.Parameter(torch.randn(L)*.1)
  self.hazard=nn.Parameter(torch.randn(k,L-1)*.2-1.5)
  self.trans=nn.Parameter(torch.randn(r,k,k)*.2);self.regime=nn.Parameter(torch.randn(r,r)*.2);self.switch=nn.Parameter(torch.randn(r,k)*.2-2);self.entry=nn.Parameter(torch.randn(r,k)*.2)
 def laws(self):
  e=(self.emb@self.pos.T+self.bias).sigmoid().clamp(1e-5,1-1e-5);h=torch.cat((self.hazard.sigmoid(),torch.ones_like(self.hazard[:,:1])),1)
  A=self.trans.softmax(-1);R=self.regime.softmax(-1);g=self.switch.sigmoid();E=self.entry.softmax(-1)
  if self.mode=='reset':g=torch.ones_like(g)
  return e,h,A,R,g,E
 def forward(self,x,s=None):
  e,h,A,R,g,E=self.laws();B,T=x.shape
  if s is None:s=e.new_full((B,self.r,self.k,self.L),1/(self.r*self.k*self.L))
  ps=[];bs=[];ids=[]
  for t in range(T):
   p=(s*e).sum((1,2,3)).clamp(1e-7,1-1e-7);ps.append(torch.stack((1-p,p),-1).log())
   w=s*torch.where(x[:,t,None,None,None].bool(),e,1-e);post=w/w.sum((1,2,3),keepdim=True).clamp_min(1e-20)
   end=(post*h).sum(-1);bs.append(end.sum((1,2)));ids.append(post.sum((1,3)))
   stay=(end*(1-g)).unsqueeze(-2)@A;change=((end*g).sum(-1)@R)[...,None]*E
   if self.mode=='linked':change=torch.einsum('brj,ru,ujk->buk',end*g,R,A)
   s=torch.cat(((stay.squeeze(-2)+change).unsqueeze(-1),(post*(1-h))[...,:-1]),-1)
  return torch.stack(ps,1),s,torch.stack(bs,1),torch.stack(ids,1)
