"""Continuous mixture of finite history and persistent resonant coordinates."""
import math, torch
from torch import nn
import torch.nn.functional as F
from resonance309 import ModeBank,scan
from algebra306 import solve
from coupled310 import Interacting,MODES as PARENT
HYBRID=('hybrid_equal','hybrid_fir','hybrid_mode','hybrid_learned','hybrid_heads')
MODES=(*PARENT,*HYBRID)
class HybridBank(ModeBank):
 def __init__(self,old,policy):
  super().__init__(old,'resonance_local');self.hybrid=policy
  if policy=='hybrid_learned':self.mix=nn.Parameter(torch.zeros(4))
 def forward(self,x,s,mode='corrective'):
  B,T,D=x.shape;H=4;A=self.address//4;K=D//4
  h=self.norm(x);k,v=self.qkv(h).split((self.address,D),-1)
  q=F.normalize(k.reshape(B,T,H,A).transpose(1,2).float(),dim=-1);v=v.reshape(B,T,H,K).transpose(1,2).float()
  pk,_,m,carry=(None,)*4 if s is None else s
  history,prev=(None,None) if carry is None else carry
  seq=torch.cat((q.new_zeros(B,H,16,A) if history is None else history,q),2)
  fir=F.normalize(sum(seq[:,:,16-l:16-l+T] for l in (0,1,2,4,8,16)),dim=-1)
  r=.999*self.radius_raw.float().sigmoid();a=math.pi*self.phase_raw.float().tanh()
  real,imag=scan(q[:,:,None].expand(-1,-1,2,-1,-1),prev,r,a)
  res=F.normalize(F.normalize(real,dim=-1).mean(2)+q,dim=-1)
  w={'hybrid_equal':.5,'hybrid_fir':.25,'hybrid_mode':.75}.get(self.hybrid,.5)
  if self.hybrid=='hybrid_learned':w=self.mix.sigmoid()[None,:,None,None]
  if self.hybrid=='hybrid_heads':w=q.new_tensor([0.,0.,1.,1.])[None,:,None,None]
  coord=F.normalize((1-w)*fir+w*res,dim=-1)
  wk=torch.cat((torch.zeros_like(coord[:,:,:1]) if pk is None else pk,coord[:,:,:-1]),2)
  valid=(wk.square().sum(-1,keepdim=True)>0).float();read,_,m=solve(wk,v,m,valid,beta=1.)
  y=x+torch.sigmoid(self.g(h))*self.o(read(coord).transpose(1,2).reshape(B,T,D).to(x.dtype))
  return y+self.ff(y),(coord[:,:,-1:],None,m,(seq[:,:,-16:].clone(),(real[...,-1:,:],imag[...,-1:,:])))
class Unified(Interacting):
 def __init__(self,width=64,mode='resonance_local',rank=4,window=128):
  super().__init__(width,'resonance_local' if mode in HYBRID else mode,rank,window)
  if mode in HYBRID:self.core.banks=nn.ModuleList(HybridBank(b,mode) for b in self.core.banks)
