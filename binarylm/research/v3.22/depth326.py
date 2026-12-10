"""v3.26: predictive depth ensemble inside the existing phase lattice."""
import torch
from torch import nn
import torch.nn.functional as F
from field320 import GrowthField
from differentiate321 import expand_field
from associative322 import expand_addresses

class DepthField(GrowthField):
    def __init__(self,scale,mode="parent"):
        super().__init__(1052,mode="resonance_local",kind="base")
        assert scale in (50,128)
        if scale==128:
            expand_addresses(self,None,1056,policy="fixed")
            expand_field(self,8000,policy="random")
        self.depth_mode=mode
        self.router=nn.Linear(1052,6,bias=False)
        nn.init.zeros_(self.router.weight)
        self.register_buffer("depth_prior",torch.tensor([.1,.1,.1,.1,.1,.5]).log())
        self.last_routing=None

    def forward(self,x,s=None):
        if self.depth_mode=="parent":
            self.last_routing=None
            return super().forward(x,s)
        levels=[]
        def capture(m,args,out):
            levels.append(out[0])
        def emit(m,args,out):
            assert len(levels)==6
            assert levels[-1].shape==args[0].shape
            # Reuse the exact tied decoder at each bank. These are predictions
            # of a subsequent group, not observations of its target.
            laws=torch.stack([F.log_softmax(m[1](m[0](h)).float(),-1)
                              for h in levels[:-1]]+
                             [F.log_softmax(out.float(),-1)],-2)
            scores=self.depth_prior
            if self.depth_mode=="adaptive":
                h=F.layer_norm(levels[-1].float(),(levels[-1].shape[-1],))
                scores=scores+self.router(h).float()
            else:
                scores=scores.expand(*out.shape[:-1],6)
            weights=F.log_softmax(scores,-1)
            self.last_routing=weights.detach().exp().mean(tuple(range(weights.ndim-1)))
            return torch.logsumexp(laws+weights[...,None],-2)
        handles=[b.register_forward_hook(capture) for b in self.core.banks]
        handles.append(self.core.out.register_forward_hook(emit))
        try:
            return super().forward(x,s)
        finally:
            for h in handles:h.remove()
