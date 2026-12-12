"""v3.61: multiple independent acquired memories with conditional arbitration."""
import math
import numpy as np
import torch
from numba import njit
from selective360 import SelectiveTransfer
from specialize355 import switch
from transfer358 import detach_query

@njit(cache=True)
def route(p,x,global_prior,old,trusted):
    # Per-context *relative* log-likelihood evidence, based only on past
    # actual outcomes. Contexts are raw preceding 4 or 8 bits.
    score,count,code,clock=old
    score=score.copy();count=count.copy();code=code.copy();clock=clock.copy()
    B,T,E=p.shape;out=np.empty((B,T),np.float64);mean=np.zeros(E,np.float64)
    for b in range(B):
        for t in range(T):
            ids=(code[b]&15,16+(code[b]&255))
            logits=np.empty(E,np.float64)
            for e in range(E):
                z=math.log(max(global_prior[b,t,e],1e-15))
                for h in range(2):
                    if clock[b]>=(4 if h==0 else 8):
                        j=ids[h];z+=.5*count[b,j]/(count[b,j]+16.)*score[b,j,e]
                logits[e]=z
            weights=np.exp(logits-np.max(logits));weights/=weights.sum()
            weights=.995*weights+.005/E
            prob=np.sum(weights*p[b,t])
            out[b,t]=min(1.-1e-12,max(1e-12,prob));mean+=weights
            y=x[b,t]
            if trusted:
                logp=np.log(np.maximum(1e-15,p[b,t] if y else 1.-p[b,t]))
                baseline=np.sum(logp)/E
                for h in range(2):
                    if clock[b]>=(4 if h==0 else 8):
                        j=ids[h];count[b,j]+=(1.-count[b,j]/256.)
                        for e in range(E):
                            score[b,j,e]=max(-12.,min(12.,.98*score[b,j,e]+logp[e]-baseline))
            code[b]=((code[b]<<1)|y)&255;clock[b]+=1
    return out,(score,count,code,clock),mean/(B*T)

@njit(cache=True)
def global_scan(p,x,old,trusted):
    B,T,E=p.shape;w=old.copy()
    priors=np.empty((B,T,E),np.float64)
    for b in range(B):
        for t in range(T):
            priors[b,t]=w[b]
            if trusted:
                for e in range(E):
                    w[b,e]*=max(1e-15,p[b,t,e] if x[b,t] else 1.-p[b,t,e])
                w[b]=.995*w[b]/w[b].sum()+.005/E
    return priors,w

def contextual(laws,x,s,trusted):
    p=laws[...,1].double().exp().contiguous().numpy()
    B,T,E=p.shape
    if s is None:
        g=np.full((B,E),1./E)
        state=(np.zeros((B,272,E)),np.zeros((B,272)),np.zeros(B,np.int64),np.zeros(B,np.int64))
    else:g,state=s
    prior,g=global_scan(p,x.contiguous().numpy(),g,trusted)
    q,state,mean=route(p,x.contiguous().numpy(),prior,state,trusted)
    law=torch.from_numpy(np.stack((np.log1p(-q),np.log(q)),-1)).to(laws.dtype)
    return law,(g,state),mean

def operator_check():
    rng=np.random.default_rng(36101)
    p=torch.tensor(rng.uniform(.05,.95,(2,517,5)),dtype=torch.float32)
    laws=torch.stack((torch.log1p(-p),p.log()),-1)
    x=torch.tensor(rng.integers(0,2,(2,517)),dtype=torch.long)
    a,s,_=contextual(laws,x,None,True)
    b,t,_=contextual(laws[:,:119],x[:,:119],None,True)
    c,t,_=contextual(laws[:,119:],x[:,119:],t,True)
    assert torch.equal(a,torch.cat((b,c),1))
    assert np.array_equal(s[0],t[0]) and all(np.array_equal(i,j) for i,j in zip(s[1],t[1]))
    y=x.clone();y[:,201:]^=1
    b,_,_=contextual(laws,y,None,True);assert torch.equal(a[:,:202],b[:,:202])
    b,t,_=contextual(laws,x,s,False)
    assert np.array_equal(s[0],t[0])
    assert all(np.array_equal(i,j) for i,j in zip(s[1][:2],t[1][:2]))
    assert (b.exp().sum(-1)-1).abs().max()<1e-6
    # Compare global selector exactly to inherited fixed-share implementation.
    global_law,_,_=switch(laws,x,None,True)
    prior,_=global_scan(p.double().numpy(),x.numpy(),np.full((2,5),.2),True)
    assert np.max(np.abs(global_law[...,1].exp().numpy()-(prior*p.numpy()).sum(-1)))<1e-6
    print("CONTEXT_ROUTER_PREFLIGHT_PASS",flush=True)
    return True

class MultiTransfer(SelectiveTransfer):
    names=("native","cold","wiki","wiki2","legacy","adaptive","global5","contextual5")
    def __init__(self,parent,primes):
        super().__init__(parent,primes[0]);self.primes=primes;self.mode="contextual5"
    @torch.no_grad()
    def forward(self,x,s=None):
        base,states,w2,w5,ctx=(None,(None,*(detach_query(q) for q in self.primes)),None,None,None) if s is None else s
        n,base,e,k,ob=self.parent.residual.trunk(x,base);trusted=not self.generated
        laws=[n];new=[];sources=[]
        for st in states:
            lp,st,src=self.branch(x,n,k,base,st,trusted);laws.append(lp);new.append(st);sources.append(src)
        a,w2,_=switch(torch.stack(laws[1:3],-2),x,w2,trusted)
        p=torch.stack(laws,-2)
        g,w5,_=switch(p,x,w5,trusted)
        c,ctx,mean=contextual(p,x,ctx,trusted)
        self.last_laws=dict(zip(self.names,(*laws,a,g,c)))
        self.last_weights=mean;self.last_sources=tuple(sources[1:])
        return self.last_laws[self.mode],(base,tuple(new),w2,w5,ctx)
