import torch
from torch import nn
from slow_field import SlowField
class AbstractField(SlowField):
 def __init__(self,base,prior,route='recursive',seed=2201):
  super().__init__(base); self.restore(prior); self.route=route; self.extra_enabled=True
  with torch.random.fork_rng():
   torch.manual_seed(seed)
   self.writes=nn.ModuleList([nn.Linear(16,16) for _ in range(2)])
   self.gates=nn.ModuleList([nn.Linear(16,16) for _ in range(2)])
   self.abstract_read=nn.Linear(32,1,bias=False)
   with torch.no_grad():
    for g in self.gates:
     g.weight.zero_(); rates=torch.tensor([1/32,1/128,1/512,1/2048]).repeat(4)
     g.bias.copy_(torch.logit((rates-.0001)/.2499))
    self.abstract_read.weight.zero_()
  self.opt.add_param_group({'params':list(self.writes.parameters())+list(self.gates.parameters())+list(self.abstract_read.parameters())})
 @staticmethod
 def scan(w,a,s):
  out=[]
  for i in range(0,w.shape[1],32):
   A=a[:,i:i+32]; W=w[:,i:i+32]; p=torch.cumprod(1-A,dim=1)
   S=p*(s[:,None,:]+torch.cumsum(A*W/p,dim=1)); s=S[:,-1,:];out.append(S)
  return torch.cat(out,1),s
 def forward(self,x,h=None):
  if not self.extra_enabled:return super().forward(x,None if h is None else h[:,:,:64].contiguous())
  fast=None if h is None else h[:,:,:48].contiguous();z,fast=self.rnn(x.unsqueeze(-1),fast)
  zero=z.new_zeros(z.shape[0],16)
  s=zero if h is None or h.shape[-1]<64 else h[0,:,48:64]
  m,s=self.scan(torch.tanh(self.write(z)),.001+.249*torch.sigmoid(self.gate(z)),s)
  a0=zero if h is None or h.shape[-1]<96 else h[0,:,64:80];a1=zero if h is None or h.shape[-1]<96 else h[0,:,80:96]
  u,a0=self.scan(torch.tanh(self.writes[0](m)),.0001+.2499*torch.sigmoid(self.gates[0](m)),a0)
  q=u if self.route=='recursive' else m
  v,a1=self.scan(torch.tanh(self.writes[1](q)),.0001+.2499*torch.sigmoid(self.gates[1](q)),a1)
  return (self.readout(z)+self.memory_read(m)+self.abstract_read(torch.cat([u,v],-1))).squeeze(-1),torch.cat([fast,s[None],a0[None],a1[None]],-1)
 def state_logits(self,h):
  z=super().state_logits(h[:,:,:64]);return z if not self.extra_enabled or h.shape[-1]<96 else z+self.abstract_read(h[0,:,64:96])
