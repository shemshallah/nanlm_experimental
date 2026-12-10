"""Direct causal structural conditioning of the shared-phase neural field.
Inputs correspond to completed sensory groups; no feature from a future group.
The discrete grammar is detached; the small projections are differentiable.
"""
import torch
from torch import nn
from discovery313 import Discovered
class Structural(Discovered):
    def __init__(self,width=64,mode='resonance_local',inject='none'):
        super().__init__(width,mode);self.inject=inject
        if inject!='none':
            self.structural=nn.ModuleList([nn.Linear(2,width,bias=False) for _ in range(6)])
            for p in self.structural:nn.init.zeros_(p.weight)
    def forward(self,x,s=None,features=None):
        if self.inject=='none':return super().forward(x,s)
        assert features.shape==(*x.shape,2)
        ids=range(6) if self.inject in ('all','zero','constant') else (0,) if self.inject=='early' else (4,5)
        if self.inject=='zero':features=features*0
        if self.inject=='constant':features=features*0+features.new_tensor([.2,.2])
        def make(i):
            def hook(m,args):
                h=args[0];return (h+.2*torch.tanh(self.structural[i](features.to(h.dtype))),*args[1:])
            return hook
        handles=[self.core.banks[i].register_forward_pre_hook(make(i)) for i in ids]
        try:return super().forward(x,s)
        finally:
            for h in handles:h.remove()
