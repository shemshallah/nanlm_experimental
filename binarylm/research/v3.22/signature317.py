"""Internal predictive-signature coordinates: a learned law over four future
transition bits, trained only via past-to-future auxiliary likelihood and the
usual language loss. All reads are functions of completed observations."""
import math,torch
from torch import nn
import torch.nn.functional as F
from field316 import HierarchicalField
from resonance309 import ModeBank,scan
from algebra306 import solve

class SignatureBank(ModeBank):
 def __init__(self,old,policy):
  super().__init__(old,'resonance_local');self.sigpolicy=policy;self.signature=nn.Linear(old.norm.normalized_shape[0],64);self.logits=None
 def forward(self,x,s,mode='corrective'):
  B,T,D=x.shape;H=4;A=self.address//4;K=D//4
  h=self.norm(x);k,v=self.qkv(h).split((self.address,D),-1)
  q=F.normalize(k.reshape(B,T,H,A).transpose(1,2).float(),dim=-1);v=v.reshape(B,T,H,K).transpose(1,2).float()
  pk,_,m,prev=(None,)*4 if s is None else s
  r=.999*self.radius_raw.float().sigmoid();a=math.pi*self.phase_raw.float().tanh()
  real,imag=scan(q[:,:,None].expand(-1,-1,2,-1,-1),prev,r,a)
  coord=F.normalize(F.normalize(real,dim=-1).mean(2)+q,dim=-1)
  self.logits=self.signature(h).reshape(B,T,H,16).float()
  if self.sigpolicy!='aux':
   p=self.logits.transpose(1,2).softmax(-1)
   if self.sigpolicy=='constant':p=p*0+1/16
   # Hellinger embedding of the predictive law. Norm fixed independently of entropy.
   coord=torch.cat((coord,p.sqrt()*.5),-1)/math.sqrt(1.25)
  wk=torch.cat((torch.zeros_like(coord[:,:,:1]) if pk is None else pk,coord[:,:,:-1]),2)
  valid=(wk.square().sum(-1,keepdim=True)>0).float();read,_,m=solve(wk,v,m,valid,beta=1.)
  y=x+torch.sigmoid(self.g(h))*self.o(read(coord).transpose(1,2).reshape(B,T,D).to(x.dtype))
  return y+self.ff(y),(coord[:,:,-1:],None,m,(real[...,-1:,:],imag[...,-1:,:]))

class SignatureField(HierarchicalField):
 def __init__(self,width=64,policy='base'):
  super().__init__(width,'resonance_local','base');self.sigpolicy=policy
  if policy!='base':self.core.banks=nn.ModuleList(SignatureBank(b,policy) for b in self.core.banks)
 def aux_loss(self,x):
  if self.sigpolicy in ('base','noaux','constant') or x.shape[1]<6:return next(self.parameters()).new_zeros(())
  d=x[:,1:]^x[:,:-1];w=d.unfold(1,4,1);code=(w[:,1:]*(2**torch.arange(3,-1,-1,device=x.device))).sum(-1)
  losses=[]
  for b in self.core.banks:
   if self.sigpolicy=='past': # same horizon and loss size; completed past, not future
    y=(w[:,:-1]*(2**torch.arange(3,-1,-1,device=x.device))).sum(-1);l=b.logits[:,5:]
   else:y=code;l=b.logits[:,:-5]
   losses.append(F.cross_entropy(l.reshape(-1,16),y[...,None].expand(-1,-1,4).reshape(-1)))
  return torch.stack(losses).mean()
