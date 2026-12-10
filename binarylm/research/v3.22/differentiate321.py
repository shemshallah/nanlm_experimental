"""Exact zero-sum neural expansion. Carrier, key/value and carried memory unchanged."""
import torch
from torch import nn

class ScaledGELU(nn.Module):
    def __init__(self,n,target,gain,device,dtype):
        super().__init__(); self.register_buffer("gain",torch.cat((torch.ones(n,device=device,dtype=dtype),torch.full((target-n,),gain,device=device,dtype=dtype))))
    def forward(self,x):return torch.nn.functional.gelu(x)*self.gain

@torch.no_grad()
def widen_ff(ff, target, policy='paired', opt=None, moments=True,gain=1.):
    norm, first, act, last = ff
    n,d=first.weight.shape; extra=target-n
    if extra==0:return
    assert extra>0 and (policy!='paired' or extra%2==0)
    kw=dict(device=first.weight.device,dtype=first.weight.dtype)
    a=nn.Linear(d,target,**kw); b=nn.Linear(target,d,**kw)
    a.weight[:n].copy_(first.weight);a.bias[:n].copy_(first.bias)
    b.weight[:,:n].copy_(last.weight);b.bias.copy_(last.bias)
    if policy=='paired':
        # Identical new activation functions, opposite output vectors. Both get
        # nonzero, oppositely directed incoming gradients on the first update.
        a.weight[n+1::2].copy_(a.weight[n::2]);a.bias[n+1::2].copy_(a.bias[n::2])
        b.weight[:,n+1::2].copy_(-b.weight[:,n::2])
    elif policy=='zero':b.weight[:,n:].zero_()
    elif policy=='random':pass
    else:raise ValueError(policy)
    # Do not replace output bias or normalization. Their optimizer history is exact.
    b.bias=last.bias
    if opt is not None:
        for old,new,axis in [(first.weight,a.weight,0),(first.bias,a.bias,0),(last.weight,b.weight,1)]:
            group=next(g for g in opt.param_groups if any(p is old for p in g['params']))
            group['params']=[new if p is old else p for p in group['params']]
            state=opt.state.pop(old,{})
            if moments and state:
                dest={}
                for k,v in state.items():
                    if torch.is_tensor(v) and v.shape==old.shape:
                        z=torch.zeros_like(new);z.narrow(axis,0,n).copy_(v);dest[k]=z
                    else:dest[k]=v
                opt.state[new]=dest
    ff[1]=a;ff[3]=b
    if gain!=1. or isinstance(act,ScaledGELU):
        ff[2]=ScaledGELU(n,target,gain,**kw)
        if isinstance(act,ScaledGELU):ff[2].gain[:n].copy_(act.gain)

@torch.no_grad()
def expand_field(model,target,policy='paired',opt=None,moments=True,gain=1.):
    for bank in model.core.banks:widen_ff(bank.ff,target,policy,opt,moments,gain)
