"""Exact predictive-state conditioning and extension over all H-bit futures."""
import torch
from torch import nn
class Closure(nn.Module):
 def __init__(self,H=3,hidden=16,mode='closed'):
  super().__init__();self.H=H;self.N=2**H;self.mode=mode
  self.initial=nn.Parameter(torch.zeros(self.N));self.emb=nn.Parameter(torch.randn(self.N,8)*.2)
  self.net=nn.Sequential(nn.Linear(self.N+1,hidden),nn.Tanh(),nn.Linear(hidden,self.N));self.net[-1].weight.data.mul_(.3)
 def step(self,s,b):
  B=s.shape[0];N=self.N;K=N//2
  mass=s.reshape(B,2,K).sum(-1);p=mass[:,1].clamp(1e-7,1-1e-7)
  lp=torch.stack((1-p,p),-1).log()
  tail=s.reshape(B,2,K)[torch.arange(B,device=s.device),b];tail=tail/tail.sum(-1,keepdim=True).clamp_min(1e-30)
  z=self.net(torch.cat((s.clamp_min(1e-10).log()/self.H,b[:,None].to(s.dtype)*2-1),-1))
  if self.mode=='free':new=z.softmax(-1)
  else:
   v=z.reshape(B,K,2).softmax(-1)
   if self.mode=='relaxed':tail=(tail.clamp_min(1e-20).log()+z.reshape(B,K,2).mean(-1)).softmax(-1)
   new=(tail[...,None]*v).reshape(B,N)
  return lp,new,tail
 def forward(self,x,s=None):
  if s is None:s=self.initial.softmax(-1).expand(x.shape[0],-1)
  l=[];f=[];u=[];priors=[]
  for b in x.unbind(1):
   priors.append(s);lp,s,_=self.step(s,b);l.append(lp);f.append(s);u.append((s*(s.clamp_min(1e-20).log())).sum(-1)/(-self.H*.6931471805599453))
  self.priors=torch.stack(priors,1)
  return torch.stack(l,1),s,torch.stack(u,1),torch.stack(f,1)
