"""v3.55: evidence-protected hierarchical predictive context trees.
Two representations: raw bits and relative bits x_t XOR x_(t-8).
A bounded likelihood mixture chooses between local KT evidence and
the parent forecast; another mixture chooses stop versus descend.
This is CTW-inspired predictive specialization, not exact classical
CTW because of neural experts, clipped evidence and startup depth.
"""
import math
import numpy as np
import torch
from numba import njit
from consolidated353 import ConsolidatedField,operator_check as check_parent

DEPTH=16
NODES=(1<<(DEPTH+1))-1

@njit(cache=True)
def sigmoid(x):
    return 1./(1.+math.exp(-max(-40.,min(40.,x))))

@njit(cache=True)
def likelihood(p,y):
    return max(1e-15,p if y else 1.-p)

@njit(cache=True)
def tree_scan(z,x,old,relative,trusted):
    table,code,clock,tail=old
    table=table.copy();code=code.copy();clock=clock.copy();tail=tail.copy()
    B,T=x.shape
    out=np.empty((B,T),np.float64)
    stats=np.zeros(3,np.float64)
    ids=np.empty(DEPTH+1,np.int64)
    local=np.empty(DEPTH+1,np.float64)
    kt=np.empty(DEPTH+1,np.float64)
    law=np.empty(DEPTH+1,np.float64)
    for b in range(B):
        for t in range(T):
            now=clock[b]
            shift=tail[b,now%8] if relative else 0
            raw=sigmoid(z[b,t])
            p=1.-raw if shift else raw
            d=min(now,DEPTH)
            for k in range(d+1):
                idx=(1<<k)-1+(code[b]&((1<<k)-1))
                ids[k]=idx
                a=table[b,idx]
                kt[k]=(a[1]+.5)/(a[0]+a[1]+1.)
                # Column 2 stores log evidence for KT versus neural,
                # initialized zero, with 1:9 prior odds for KT.
                w=sigmoid(a[2]-math.log(9.))
                local[k]=(1.-w)*p+w*kt[k]
            law[d]=local[d]
            for k in range(d-1,-1,-1):
                w=sigmoid(table[b,ids[k],3])
                law[k]=(1.-w)*local[k]+w*law[k+1]
            v=1.-law[0] if shift else law[0]
            out[b,t]=min(1.-1e-12,max(1e-12,v))
            stats[0]+=abs(out[b,t]-raw)
            stats[1]+=sigmoid(table[b,0,3])
            stats[2]+=sigmoid(table[b,0,2]-math.log(9.))
            # The outcome updates evidence only after emitting the law.
            y=x[b,t]^shift
            if trusted:
                for k in range(d+1):
                    a=table[b,ids[k]]
                    a[2]=min(16.,max(-16.,a[2]+math.log(likelihood(kt[k],y))-math.log(likelihood(p,y))))
                    if k<d:
                        a[3]=min(16.,max(-16.,a[3]+math.log(likelihood(law[k+1],y))-math.log(likelihood(local[k],y))))
                    a[y]+=1.
            code[b]=((code[b]<<1)|y)&((1<<DEPTH)-1)
            tail[b,now%8]=x[b,t]
            clock[b]+=1
    return out,(table,code,clock,tail),stats/(B*T)

def init(B):
    return (torch.zeros(B,NODES,4,dtype=torch.float64),
            torch.zeros(B,dtype=torch.long),torch.zeros(B,dtype=torch.long),
            torch.zeros(B,8,dtype=torch.long))

def tree_run(law,x,state,relative,trusted):
    if state is None:state=init(x.shape[0])
    z=(law[...,1]-law[...,0]).double().contiguous().numpy()
    p,s,stats=tree_scan(z,x.contiguous().numpy(),tuple(v.contiguous().numpy() for v in state),relative,trusted)
    return torch.from_numpy(np.stack((np.log1p(-p),np.log(p)),-1)).to(law.dtype),tuple(torch.from_numpy(v) for v in s),stats

@njit(cache=True)
def switch_scan(laws,x,old,trusted):
    # Predictable fixed-share expert selection, no posterior update on generated bits.
    B,T,E=laws.shape
    w=old.copy();out=np.empty((B,T),np.float64);mean=np.zeros(E,np.float64)
    for b in range(B):
        for t in range(T):
            p=0.
            for e in range(E):
                p+=w[b,e]*laws[b,t,e];mean[e]+=w[b,e]
            out[b,t]=min(1.-1e-12,max(1e-12,p))
            if trusted:
                denom=0.
                for e in range(E):
                    w[b,e]*=likelihood(laws[b,t,e],x[b,t]);denom+=w[b,e]
                for e in range(E):w[b,e]=.995*w[b,e]/denom+.005/E
    return out,w,mean/(B*T)

def switch(laws,x,state,trusted):
    p=laws[...,1].double().exp().contiguous().numpy()
    if state is None:state=torch.full((x.shape[0],p.shape[-1]),1./p.shape[-1],dtype=torch.float64)
    q,w,mean=switch_scan(p,x.contiguous().numpy(),state.contiguous().numpy(),trusted)
    return torch.from_numpy(np.stack((np.log1p(-q),np.log(q)),-1)).to(laws.dtype),torch.from_numpy(w),mean

def operator_check():
    assert check_parent()
    rng=np.random.default_rng(35501)
    x=torch.tensor(rng.integers(0,2,size=(2,521)),dtype=torch.long)
    z=torch.tensor(rng.normal(size=x.shape),dtype=torch.float32)
    lp=torch.stack((torch.nn.functional.logsigmoid(-z),torch.nn.functional.logsigmoid(z)),-1)
    for rel in (False,True):
        initial=init(2);a,s,_=tree_run(lp,x,initial,rel,True)
        f,t,_=tree_run(lp[:,:113],x[:,:113],initial,rel,True)
        g,u,_=tree_run(lp[:,113:],x[:,113:],t,rel,True)
        assert torch.equal(a,torch.cat((f,g),1))
        assert all(torch.equal(i,j) for i,j in zip(s,u))
        y=x.clone();y[:,217:]^=1
        b,_,_=tree_run(lp,y,initial,rel,True)
        assert torch.equal(a[:,:218],b[:,:218])
        assert all(torch.equal(i,j) for i,j in zip(initial,init(2)))
        q,v,_=tree_run(lp,x,s,rel,False)
        assert torch.equal(v[0],s[0]) and torch.equal(v[2],s[2]+521)
        assert (q.exp().sum(-1)-1).abs().max()<1e-6
    laws=torch.stack((lp,a,b),-2)
    f,s,_=switch(laws,x,None,True)
    a,t,_=switch(laws[:,:113],x[:,:113],None,True)
    b,u,_=switch(laws[:,113:],x[:,113:],t,True)
    assert torch.equal(f,torch.cat((a,b),1)) and torch.equal(s,u)
    q,v,_=switch(laws,x,s,False);assert torch.equal(v,s)
    assert (q.exp().sum(-1)-1).abs().max()<1e-6
    # Simple deterministic relation, no neural network accuracy claim.
    motif=np.resize(rng.integers(0,2,8,dtype=np.int64),4096)[None]
    y=torch.tensor(motif);base=torch.full((1,4096,2),-math.log(2))
    q,_,_=tree_run(base,y,None,True,True)
    loss=float(-q[:,2048:].gather(-1,y[:,2048:,None]).mean()/math.log(2))
    assert loss<.15,loss
    print("TREE_PREFLIGHT_PASS",loss,flush=True)
    return True

class SpecializedField(ConsolidatedField):
    names=ConsolidatedField.names+("raw_tree","relative_tree","tree_parallel","tree_switch")
    def __init__(self,scale):
        super().__init__(scale)
        self.mode="tree_switch";self.last_tree_stats=None
    @torch.no_grad()
    def forward(self,x,s=None):
        base,rs,ls,ss=(None,)*4 if s is None else (s[:3],s[3],s[4],s[5])
        mode=self.mode;self.mode="protected_composed"
        try:p,base=super().forward(x,base)
        finally:self.mode=mode
        trusted=not self.generated
        r,rs,ra=tree_run(p,x,rs,False,trusted)
        l,ls,la=tree_run(p,x,ls,True,trusted)
        m=torch.logaddexp(r,l)-math.log(2.)
        q,ss,w=switch(torch.stack((p,r,l),-2),x,ss,trusted)
        self.last_laws.update(raw_tree=r,relative_tree=l,tree_parallel=m,tree_switch=q)
        self.last_tree_stats=(ra,la,w)
        return self.last_laws[mode],(*base,rs,ls,ss)
