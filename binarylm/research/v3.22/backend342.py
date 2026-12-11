"""v3.42: cached causal constants, FP32 associative read, optional FF recompute.
No change to parameters, state layout, retention, or acquisition rule.
"""
from functools import lru_cache
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

@lru_cache(maxsize=32)
def constants(device,dtype,T):
    # Original cumsum ordering, broadcast across batch; all constants.
    cs=torch.tensor([.90,.99,.999,.9999],device=device,dtype=dtype).log()[None,:,None].expand(1,4,T).cumsum(-1)
    p=cs.exp()
    w=(cs.unsqueeze(-1)-cs.unsqueeze(-2)).clamp_max(0).exp()
    eye=torch.eye(T,device=device,dtype=dtype)
    mask=torch.ones(T,T,device=device,dtype=torch.bool).tril()
    causal=w*mask
    return p,w,causal,eye,(cs[:,:,-1:]-cs).exp()

def cached_solve(wk,v,m,valid,beta=.5):
    B,H,T,A=wk.shape;K=v.shape[-1]
    assert H==4
    p,w,causal,eye,tail=constants(wk.device,wk.dtype,T)
    if m is None:m=wk.new_zeros(B,H,A,K)
    wk=F.normalize(wk,dim=-1)*valid
    L=eye+beta*((wk@wk.transpose(-1,-2))*w).tril(-1)
    err=torch.linalg.solve_triangular(L,beta*(v-(wk@m)*p[...,None])*valid,upper=False,unitriangular=True)
    new=m*p[:,:,-1,None,None]+wk.transpose(-1,-2)@(err*tail[...,None])
    def read(q):return ((q@wk.transpose(-1,-2))*causal)@err+(q@m)*p[...,None]
    def transpose_read(q):return ((q@err.transpose(-1,-2))*causal)@wk+(q@m.transpose(-1,-2))*p[...,None]
    return read,transpose_read,new

def configure(model,backend="cached",recompute=False):
    assert backend in ("reference","cached")
    if backend=="cached":
        model.solve_operator=cached_solve
        for bank in model.core.banks:bank.solve_operator=cached_solve
    if recompute:
        for bank in model.core.banks:
            ff=bank.ff
            # Only this pure submodule is recomputed. Do not checkpoint
            # bank forwards with state-capture or prediction hooks.
            original=ff.forward
            def wrapped(x,fn=original,module=ff):
                if module.training and torch.is_grad_enabled():
                    return checkpoint(fn,x,use_reentrant=False,preserve_rng_state=False)
                return fn(x)
            ff.forward=wrapped
    return model
