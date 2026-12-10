"""Differentiable, strictly past trajectory retrieval."""
import torch
import torch.nn.functional as F
from symbiotic294_base import SymbioticLattice
from symbiotic293 import Fusion
class Trajectory:
    def __init__(self,horizon=4,capacity=256,temperature=12.,scrambled=False):
        assert 1<=horizon<=8 and capacity>=horizon
        self.horizon=horizon;self.capacity=capacity;self.temperature=temperature;self.scrambled=scrambled;self.state=None;self.clock=0
    def run(self,k,b):
        B,T,D=k.shape;H=self.horizon;C=self.capacity
        old,ob=(k[:,:0],b[:,:0]) if self.state is None else self.state
        K=torch.cat((old,k),1);bits=torch.cat((ob,b),1);L=old.shape[1];N=K.shape[1]
        codes=(F.pad(bits,(0,H-1)).unfold(1,H,1)*2**torch.arange(H-1,-1,-1,device=b.device)).sum(-1)
        if self.scrambled:
            j=torch.arange(self.clock-L,self.clock+T,device=b.device)
            codes=codes^(((j*1103515245+12345)>>9)&(2**H-1))
        lag=L+torch.arange(T,device=b.device)[:,None]-torch.arange(N,device=b.device)[None,:]
        valid=(lag>=H)&(lag<=C)
        logits=self.temperature*(k@K.transpose(-1,-2)-1.)
        weights=torch.exp(logits.masked_fill(~valid,-torch.inf))
        count=weights@F.one_hot(codes,2**H).to(k.dtype)
        law=(count+.125/(2**H))/(count.sum(-1,keepdim=True)+.125)
        p=law[...,2**(H-1):].sum(-1).clamp(1e-6,1-1e-6)
        self.state=(K[:,-C:].detach(),bits[:,-C:].detach());self.clock+=T
        return torch.logit(p),law

def future_loss(law,b,H):
    if b.shape[1]<H:return law.sum()*0
    codes=(b.unfold(1,H,1)*2**torch.arange(H-1,-1,-1,device=b.device)).sum(-1)
    return -law[:,:codes.shape[1]].gather(-1,codes[...,None]).log().mean()/H

class Joint(Fusion):
    def forward(self,n,b,c,k,extra=None):
        # Combine the existing full/base predictor with a causal trajectory logit.
        # Fixed residual gain: no future labels used for gate selection.
        base=super().forward(n,b,c,k)
        if extra is None:return base
        z=(base[...,1]-base[...,0]+.25*extra).clamp(-16,16)
        return torch.stack((F.logsigmoid(-z),F.logsigmoid(z)),-1)
