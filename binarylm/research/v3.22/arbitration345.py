"""v3.45: prequential arbitration of trained persistent predictive operators.

One frozen neural trunk; two separately trained persistent memory interfaces.
All model selection scores depend only on completed observations.
"""
import torch
from torch import nn
import torch.nn.functional as F
from persistent343 import PersistentField

def arbitrate(laws,x,history,window):
    # laws: B,T,E,2. Only completed outcomes affect current expert weights.
    B,T,E,_=laws.shape
    observed=laws.gather(-1,x[:,:,None,None].expand(-1,-1,E,1)).squeeze(-1)
    if history is None:history=laws.new_zeros(B,window,E)
    joined=torch.cat((history,observed),1)
    cs=F.pad(joined.cumsum(1),(0,0,1,0))
    scores=cs[:,window:window+T]-cs[:,:T]
    # Tempered likelihood and a small uniform floor limit expert collapse.
    weights=.95*(scores/8.).softmax(-1)+.05/E
    out=torch.logsumexp(laws+weights.log()[...,None],-2)
    return out,joined[:,-window:].clone(),weights

class ArbitrationField(nn.Module):
    names=("native","residual","posterior","fixed","adaptive256","adaptive2048")
    def __init__(self,scale):
        super().__init__()
        self.residual=PersistentField(scale,"residual")
        self.posterior=PersistentField(scale,"posterior")
        self.posterior.trunk=self.residual.trunk
        self.mode="adaptive2048"
        self.last_laws=None
        self.last_weights=None
        self.requires_grad_(False)
        self.eval()
    @torch.no_grad()
    def forward(self,x,s=None):
        base,rmem,pmem,h1,h2=(None,)*5 if s is None else s
        n,base,e,k,ob=self.residual.trunk(x,base)
        r,(_,rmem)=self.residual.predict_from_trunk(x,n,base,k,rmem)
        p,(_,pmem)=self.posterior.predict_from_trunk(x,n,base,k,pmem)
        laws=torch.stack((n,r,p),-2)
        fixed=torch.logsumexp(laws,-2)-torch.log(laws.new_tensor(3.))
        a,h1,w1=arbitrate(laws,x,h1,256)
        b,h2,w2=arbitrate(laws,x,h2,2048)
        self.last_laws=dict(zip(self.names,(n,r,p,fixed,a,b)))
        self.last_weights=(w1,w2)
        return self.last_laws[self.mode],(base,rmem,pmem,h1,h2)
