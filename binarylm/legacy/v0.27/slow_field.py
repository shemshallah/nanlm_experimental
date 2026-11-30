"""Optional slow-valued latent registers. All inputs/targets remain binary.
Base parameters and AdamW history are loaded unchanged before adding the new group.
"""
import torch
from torch import nn
from field import Field

class SlowField(Field):
    def __init__(self,checkpoint,registers=16,seed=1701):
        super().__init__();self.restore(checkpoint)
        self.registers=registers;self.enabled=True
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.write=nn.Linear(48,registers)
            self.gate=nn.Linear(48,registers)
            self.memory_read=nn.Linear(registers,1,bias=False)
            with torch.no_grad():
                self.gate.weight.zero_();rates=torch.tensor([.125,.03125,.0078125,.001953125]).repeat((registers+3)//4)[:registers];self.gate.bias.copy_(torch.logit((rates-.001)/.249));self.memory_read.weight.zero_()
        self.opt.add_param_group({'params':list(self.write.parameters())+list(self.gate.parameters())+list(self.memory_read.parameters())})
    def forward(self,x,h=None):
        if not self.enabled:return super().forward(x,None if h is None else h[:,:,:48].contiguous())
        fast=None if h is None else h[:,:,:48].contiguous()
        z,fast=self.rnn(x.unsqueeze(-1),fast)
        s=torch.zeros(z.shape[0],self.registers,dtype=z.dtype,device=z.device) if h is None or h.shape[-1]==48 else h[0,:,48:]
        w=torch.tanh(self.write(z));a=.001+.249*torch.sigmoid(self.gate(z));out=[]
        # Vectorized affine scan in short blocks to avoid underflow.
        for i in range(0,z.shape[1],32):
            A=a[:,i:i+32];W=w[:,i:i+32];p=torch.cumprod(1-A,dim=1)
            S=p*(s[:,None,:]+torch.cumsum(A*W/p,dim=1));s=S[:,-1,:];out.append(S)
        m=torch.cat(out,dim=1)
        return (self.readout(z)+self.memory_read(m)).squeeze(-1),torch.cat([fast,s[None]],-1)
    def state_logits(self,h):
        z=self.readout(h[0,:,:48]);return z if not self.enabled or h.shape[-1]==48 else z+self.memory_read(h[0,:,48:])
