import torch
from torch import nn
from hierarchy import AbstractField
class Foundation(AbstractField):
 def __init__(self,base,prior,inherited,topology='serial',seed=2401):
  super().__init__(base,prior,'recursive');self.restore(inherited);self.topology=topology
  with torch.random.fork_rng():
   torch.manual_seed(seed);self.new_writes=nn.ModuleList([nn.Linear(16,16) for _ in range(2)]);self.new_gates=nn.ModuleList([nn.Linear(16,16) for _ in range(2)]);self.new_read=nn.Linear(32,1,bias=False)
   with torch.no_grad():
    for g in self.new_gates:
     g.weight.zero_();rates=torch.tensor([1/32,1/128,1/512,1/2048]).repeat(4);g.bias.copy_(torch.logit((rates-.0001)/.2499))
    self.new_read.weight.zero_()
  self.opt.add_param_group({'params':list(self.new_writes.parameters())+list(self.new_gates.parameters())+list(self.new_read.parameters())})
 def forward(self,x,h=None):
  seq=[];hook=self.abstract_read.register_forward_pre_hook(lambda mod,args:seq.append(args[0]))
  try:z,h0=super().forward(x,None if h is None else h[:,:,:96].contiguous())
  finally:hook.remove()
  u,v=seq[0].split(16,-1);zero=u.new_zeros(u.shape[0],16)
  a=zero if h is None or h.shape[-1]<128 else h[0,:,96:112];b=zero if h is None or h.shape[-1]<128 else h[0,:,112:128]
  q=v if self.topology=='serial' else u
  p,a=self.scan(torch.tanh(self.new_writes[0](q)),.0001+.2499*torch.sigmoid(self.new_gates[0](q)),a)
  r,b=self.scan(torch.tanh(self.new_writes[1](p)),.0001+.2499*torch.sigmoid(self.new_gates[1](p)),b)
  return z+self.new_read(torch.cat([p,r],-1)).squeeze(-1),torch.cat([h0,a[None],b[None]],-1)
 def state_logits(self,h):
  z=super().state_logits(h[:,:,:96]);return z if h.shape[-1]<128 else z+self.new_read(h[0,:,96:128])
def load(arm,ck=None):
 base=torch.load('linked.pt',weights_only=True);prior=torch.load('start.pt',weights_only=True);inherited=torch.load('inherited.pt',weights_only=True)
 if arm=='control':
  f=AbstractField(base,prior,'recursive');f.restore(inherited)
 else:f=Foundation(base,prior,inherited,arm)
 if ck is not None:f.restore(ck)
 return f
