"""Experience-conditioned operator modulation; causal modal state gates FF channels."""
import math, torch
from torch import nn
import torch.nn.functional as F
from resonance309 import ModeBank,scan
from algebra306 import solve
from hybrid310 import Unified,MODES as PARENT
NEW=('op_zero','op_static','op_local','op_scramble','op_resonant','op_resonant_strong','op_read','op_value','op_deep','op_learned','op_learned_static','op_learned_scramble','op_acquired','op_acquired_scramble','op_acquired_local','op_acquired_error','op_acquired_deep','op_input','op_input_local','op_input_scramble')
MODES=(*PARENT,*NEW)
class OperatorBank(ModeBank):
 def __init__(self,old,policy):
  super().__init__(old,'resonance_local');self.operator=policy
  if policy.startswith('op_learned'):
   self.mod=nn.Linear(self.address,8,bias=False);nn.init.zeros_(self.mod.weight)
   self.bias=nn.Parameter(torch.zeros(8))
 def forward(self,x,s,mode='corrective'):
  B,T,D=x.shape;H=4;A=self.address//4;K=D//4
  h=self.norm(x);k,v=self.qkv(h).split((self.address,D),-1)
  q=F.normalize(k.reshape(B,T,H,A).transpose(1,2).float(),dim=-1);v=v.reshape(B,T,H,K).transpose(1,2).float()
  pk,_,m,prev=(None,)*4 if s is None else s
  r=.999*self.radius_raw.float().sigmoid();a=math.pi*self.phase_raw.float().tanh()
  real,imag=scan(q[:,:,None].expand(-1,-1,2,-1,-1),prev,r,a)
  z=F.normalize(real,dim=-1).mean(2);coord=F.normalize(z+q,dim=-1)
  src=q if self.operator=='op_local' else z
  if self.operator in ('op_scramble','op_learned_scramble'):src=src.roll(1,1)*torch.where(torch.arange(A,device=x.device)%2==0,1.,-1.)
  if self.operator.startswith('op_learned'):
   f=src.transpose(1,2).reshape(B,T,self.address).to(x.dtype)
   if self.operator=='op_learned_static':f=f*0
   gate=(self.mod(f)+self.bias).float().tanh()
  else:
   gate=torch.stack(((src.mean(-1)*math.sqrt(A)).tanh(),(src*q).sum(-1)),dim=-1).transpose(1,2).reshape(B,T,8)
   if self.operator=='op_static':gate=gate*0+.5
   if self.operator=='op_zero':gate=gate*0
  gate=1+(.8 if self.operator=='op_resonant_strong' else .35)*gate
  vg=gate[...,torch.arange(D,device=x.device)*8//D].reshape(B,T,H,K).transpose(1,2)
  if self.operator=='op_value':v=v*vg
  wk=torch.cat((torch.zeros_like(coord[:,:,:1]) if pk is None else pk,coord[:,:,:-1]),2)
  valid=(wk.square().sum(-1,keepdim=True)>0).float();read,_,m=solve(wk,v,m,valid,beta=1.)
  rr=read(coord)
  if self.operator=='op_read':rr=rr*vg
  if self.operator.startswith('op_acquired'):
   # A diagonal modulation of the existing FF operator, one gain per hidden channel pair.
   source=v if self.operator=='op_acquired_local' else rr
   if self.operator=='op_acquired_error':source=v-rr
   if self.operator=='op_acquired_scramble':source=source.roll(1,1)*torch.where(torch.arange(K,device=x.device)%2==0,1.,-1.)
   source=source/(source.square().mean(-1,keepdim=True)+.05).sqrt()
   gate=1+.35*source.transpose(1,2).reshape(B,T,D).tanh()
  y=x+torch.sigmoid(self.g(h))*self.o(rr.transpose(1,2).reshape(B,T,D).to(x.dtype))
  if self.operator.startswith('op_input'):
   # Multiplicative conditioning before the nonlinear transformation, not a new readout.
   source=v if self.operator=='op_input_local' else rr
   if self.operator=='op_input_scramble':source=source.roll(1,1)*torch.where(torch.arange(K,device=x.device)%2==0,1.,-1.)
   source=source/(source.square().mean(-1,keepdim=True)+.05).sqrt()
   g=1+.35*source.transpose(1,2).reshape(B,T,D).tanh().to(y.dtype)
   out=self.ff(y*g)
  elif self.operator in ('op_read','op_value'):out=self.ff(y)
  else:
   u=self.ff[2](self.ff[1](self.ff[0](y)))
   g=(gate.repeat_interleave(2,-1) if self.operator.startswith('op_acquired') else gate[...,torch.arange(2*D,device=x.device)*8//(2*D)]).to(u.dtype)
   out=self.ff[3](u*g)
  return y+out,(coord[:,:,-1:],None,m,(real[...,-1:,:],imag[...,-1:,:]))
class Modulated(Unified):
 def __init__(self,width=64,mode='resonance_local',rank=4,window=128):
  super().__init__(width,'resonance_local' if mode in NEW else mode,rank,window)
  if mode in NEW:
   self.core.banks=nn.ModuleList(OperatorBank(b,{'op_deep':'op_resonant','op_acquired_deep':'op_acquired'}.get(mode,mode)) if mode not in ('op_deep','op_acquired_deep') or i>=4 else b for i,b in enumerate(self.core.banks))
