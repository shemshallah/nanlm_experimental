"""Differentiable latent object filter. No enumerated bit strings or hard segmentation."""
import torch
from torch import nn
class Objects(nn.Module):
 def __init__(self,k=8,L=8,rank=8,mode='factor',iid=False):
  super().__init__();self.k=k;self.L=L;self.mode=mode;self.iid=iid
  self.emb=nn.Parameter(torch.randn(k,rank)*.7);self.pos=nn.Parameter(torch.randn(L,rank)*.7)
  self.emit_bias=nn.Parameter(torch.randn(L)*.1);self.hazard=nn.Parameter(torch.randn(k,L)*.2-1.5)
  self.trans=nn.Parameter(torch.randn(k,k)*.2);self.direct=nn.Parameter(torch.randn(k,L)*.7)
 def laws(self):
  e=(self.emb@self.pos.T+self.emit_bias if self.mode!='direct' else self.direct).sigmoid().clamp(1e-5,1-1e-5)
  h=torch.cat((self.hazard[:,:-1].sigmoid(),torch.ones_like(self.hazard[:,-1:])),1)
  if self.mode=='fixed':h=torch.zeros_like(h);h[:,-1]=1
  A=(self.trans.mean(0,keepdim=True).expand_as(self.trans) if self.iid else self.trans).softmax(-1)
  return e,h,A
 def forward(self,x,s=None):
  e,h,A=self.laws();B,T=x.shape
  if s is None:s=torch.ones(B,self.k,self.L,device=x.device,dtype=e.dtype)/(self.k*self.L)
  ps=[];bs=[];ids=[]
  for t in range(T):
   p=(s*e).sum((1,2)).clamp(1e-7,1-1e-7);ps.append(torch.stack((1-p,p),-1).log())
   w=s*torch.where(x[:,t,None,None].bool(),e,1-e);post=w/w.sum((1,2),keepdim=True).clamp_min(1e-20)
   end=(post*h).sum(-1);bs.append(end.sum(-1));ids.append(post.sum(-1))
   s=torch.cat(((end@A).unsqueeze(-1), (post*(1-h))[...,:-1]),-1)
  return torch.stack(ps,1),s,torch.stack(bs,1),torch.stack(ids,1)

class ContextObject(nn.Module):
 """Trainable order-8 literal context control, strictly past bits only."""
 def __init__(self):
  super().__init__();self.logits=nn.Parameter(torch.zeros(256));self.emb=nn.Parameter(torch.zeros(8,8),requires_grad=False)
 def forward(self,x,s=None):
  B,T=x.shape;tail=x.new_zeros(B,8) if s is None else s
  w=torch.cat((tail,x),1).unfold(1,8,1)[:,:T];code=(w*(2**torch.arange(7,-1,-1,device=x.device))).sum(-1);z=self.logits[code];lp=torch.stack((torch.nn.functional.logsigmoid(-z),torch.nn.functional.logsigmoid(z)),-1)
  return lp,torch.cat((tail,x),1)[:,-8:],z*0,z.new_zeros(B,T,8)
