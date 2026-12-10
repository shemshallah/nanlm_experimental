"""Causal forecasts that mature as the sensory stream arrives."""
import torch
from torch import nn
import torch.nn.functional as F
from simulation296 import DevelopmentalLattice

class ForecastLattice(DevelopmentalLattice):
 def __init__(self,width=48,rank=8,mode='base',hidden=32,horizon=4,state_head=True):
  super().__init__(width,rank,'base' if mode=='base' else 'branch',hidden,horizon,state_head)
  self.forecast_mode=mode;self.forecast_gain=nn.Parameter(torch.zeros(horizon-1));self.H=horizon
 def forward(self,b,state=None):
  s,old_law,old_b=(None,None,None) if state is None else state
  n,s,e,k,law=super().forward(b,s)
  if law is None:return n,(s,None,None),e,k,law
  B,T=b.shape;H=self.H
  if old_law is None:old_law=law[:,:0];old_b=b[:,:0]
  L=old_b.shape[1];a=torch.cat((old_law,law),1);bits=torch.cat((old_b,b),1)
  t=L+torch.arange(T,device=b.device);odds=n[...,1]-n[...,0];base=odds
  for age in range(1,H):
   j=t-age;valid=j>=0;j=j.clamp_min(0)
   # A forecast created at j is conditioned only on bits j through t-1.
   pfx=torch.zeros((B,T),device=b.device,dtype=torch.long)
   for z in range(age):pfx=pfx*2+bits[:,(j+z).clamp_max(bits.shape[1]-1)]
   if self.forecast_mode=='wrong':pfx=pfx^(2**age-1)
   logm=a[:,j].reshape(B,T,2**age,2,-1).logsumexp(-1)
   cond=logm.gather(-2,pfx[...,None,None].expand(-1,-1,1,2)).squeeze(-2);z=(cond[...,1]-cond[...,0]).clamp(-8,8)
   if self.forecast_mode!='branch':odds=odds+self.forecast_gain[age-1].tanh()*(z-base)*valid
  root=F.log_softmax(torch.stack((torch.zeros_like(odds),odds),-1),-1) if self.forecast_mode!='branch' else n
  # Preserve original forecast law and root for the auxiliary loss.
  self.forecast_root=n
  return root,(s,a[:,-(H-1):],bits[:,-(H-1):]),e,k,law
