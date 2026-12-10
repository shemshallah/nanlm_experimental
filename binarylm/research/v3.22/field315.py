"""Neural latent objects, learned jointly with the shared six-bank field."""
import torch
from torch import nn
import torch.nn.functional as F
from discovery313 import Discovered
from objects315 import Objects,ContextObject
class ObjectField(Discovered):
 def __init__(self,width=64,mode='resonance_local',kind='base'):
  super().__init__(width,mode);self.kind=kind
  self.objects=ContextObject() if kind=='joint_context' else Objects(mode='fixed' if kind in ('fixed','joint_fixed') else 'factor');self.proj=nn.ModuleList([nn.Linear(9,width,bias=False) for _ in range(6)])
  for m in self.proj:nn.init.zeros_(m.weight)
  self.gain=nn.Parameter(torch.tensor(0.))
 def forward(self,x,s=None):
  ss,os,prev=(None,None,None) if s is None else s
  if self.kind=='base':
   n,ss,e,k=super().forward(x,ss);return n,(ss,None,None),e,k,None
  if self.kind=='joint_relative':
   past=torch.cat((x.new_zeros(x.shape[0],1) if prev is None else prev,x[:,:-1]),1)
   lp,os,b,ids=self.objects(x^past,os)
   lp=lp.gather(-1,torch.arange(2,device=x.device)[None,None,:]^past[...,None]);prev=x[:,-1:]
  else:lp,os,b,ids=self.objects(x,os)
  f=torch.cat((ids@self.objects.emb,b[...,None]),-1)
  if self.kind=='joint_marginal':
   p=self.objects.laws()[0].mean().expand_as(lp[...,0]);lp=torch.stack((1-p,p),-1).log()
  if self.kind in ('constant','joint_constant','joint_marginal','joint_context'):f=torch.ones_like(f)*.1
  if self.kind=='aux':f=f*0
  def hook(i):
   def fn(m,args):
    h=args[0];return (h+.2*torch.tanh(self.proj[i](f.to(h.dtype))),*args[1:])
   return fn
  handles=[m.register_forward_pre_hook(hook(i)) for i,m in enumerate(self.core.banks)]
  try:n,ss,e,k=super().forward(x,ss)
  finally:
   for h in handles:h.remove()
  if self.kind.startswith('joint'):
   z=n[...,1]-n[...,0]+self.gain.tanh()*(lp[...,1]-lp[...,0]);n=torch.stack((F.logsigmoid(-z),F.logsigmoid(z)),-1)
  return n,(ss,os,prev),e,k,lp
