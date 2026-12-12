"""v3.62: large acquired suffix evidence, calibrated with promoted v3.61.
No gradient changes to the neural trunk. Exact tags, bounded storage,
multiple context lengths and independent acquisition/calibration spans.
"""
import math
import numpy as np
import torch
from numba import njit
from torch import nn
from torch.nn import functional as F

ORDERS=(4,8,12,16,20,24,32,40,48)
MASK48=(1<<48)-1
SLOTS=1<<19

@njit(cache=True)
def bucket(tag,slots):
    # Mix all 48 bits. Signed overflow is intentional, mask gives index.
    return ((tag^(tag>>17)^(tag>>31))*0x9e3779b1)&(slots-1)

def initialize(slots=SLOTS):
    assert slots>0 and slots&(slots-1)==0
    return (np.full((len(ORDERS),slots,2),-1,np.int64),
            np.zeros((len(ORDERS),slots,2,2),np.uint32))

@njit(cache=True)
def acquire_bits(x,tags,counts,code=0,clock=0):
    # Only verified training inputs. Exact tag comparison; two ways.
    # Preserve stronger occupant when a new tag collides.
    slots=tags.shape[1]
    for t in range(len(x)):
        y=x[t]
        for h in range(len(ORDERS)):
            L=ORDERS[h]
            if clock<L:continue
            tag=code&((1<<L)-1);j=bucket(tag,slots)
            if tags[h,j,0]==tag:k=0
            elif tags[h,j,1]==tag:k=1
            else:
                n0=np.int64(counts[h,j,0,0])+np.int64(counts[h,j,0,1])
                n1=np.int64(counts[h,j,1,0])+np.int64(counts[h,j,1,1])
                k=0 if n0<=n1 else 1
                tags[h,j,k]=tag;counts[h,j,k,0]=0;counts[h,j,k,1]=0
            if counts[h,j,k,y]<4294967295:counts[h,j,k,y]+=1
        code=((code<<1)|y)&MASK48;clock+=1
    return code,clock

@njit(cache=True)
def query(x,tags,counts,old):
    # Immutable dictionary; only transient query code/clock advance.
    # Emit features before reading target x[t].
    code,clock=old.copy();T=len(x);H=len(ORDERS);slots=tags.shape[1]
    features=np.zeros((T,2*H),np.float32)
    prob=np.empty(T,np.float32)
    for t in range(T):
        p=.5
        for h in range(H):
            L=ORDERS[h]
            if clock>=L:
                tag=code&((1<<L)-1);j=bucket(tag,slots)
                k=0 if tags[h,j,0]==tag else (1 if tags[h,j,1]==tag else -1)
                if k>=0:
                    n0=np.float64(counts[h,j,k,0]);n1=np.float64(counts[h,j,k,1]);n=n0+n1
                    # Recursive shrinkage toward shorter context law.
                    # More specific low-count evidence must earn trust.
                    p=(n1+4.*p)/(n+4.)
                    p=min(1.-1e-6,max(1e-6,p))
                    features[t,2*h+1]=min(1.,math.log1p(n)/12.)
            features[t,2*h]=math.log(p/(1.-p))/8.
        prob[t]=p
        code=((code<<1)|x[t])&MASK48;clock+=1
    return features,prob,np.array((code,clock),np.int64)

def read(x,tables,state):
    if state is None:state=np.zeros((x.shape[0],2),np.int64)
    out=[query(b,*tables,state[i]) for i,b in enumerate(x.contiguous().numpy())]
    return (torch.from_numpy(np.stack([r[0] for r in out])),
            torch.from_numpy(np.stack([r[1] for r in out])),np.stack([r[2] for r in out]))

def operator_check():
    rng=np.random.default_rng(36201)
    x=rng.integers(0,2,8192,dtype=np.uint8);a=initialize(128);b=initialize(128)
    state=acquire_bits(x,*a)
    c=acquire_bits(x[:3011],*b);d=acquire_bits(x[3011:],*b,*c)
    assert state==d and all(np.array_equal(u,v) for u,v in zip(a,b))
    z=rng.integers(0,2,517,dtype=np.uint8);s=np.zeros(2,np.int64)
    f,p,t=query(z,*a,s)
    g,q,u=query(z[:113],*a,s);h,r,v=query(z[113:],*a,u)
    assert np.array_equal(f,np.concatenate((g,h))) and np.array_equal(p,np.concatenate((q,r))) and np.array_equal(t,v)
    y=z.copy();y[207:]^=1
    g,q,_=query(y,*a,s)
    assert np.array_equal(f[:208],g[:208]) and np.array_equal(p[:208],q[:208])
    assert all(np.array_equal(u,v) for u,v in zip(a,b))
    assert np.all((p>0)&(p<1)) and np.isfinite(f).all()
    # Collision adversary: no absent tag ever reports another tag's count.
    tiny=initialize(1);acquire_bits(x,*tiny)
    for h in range(len(ORDERS)):
        assert tiny[0][h,0,0]!=tiny[0][h,0,1]
    print("LARGE_EVIDENCE_PREFLIGHT_PASS",flush=True)
    return True

class Calibration(nn.Module):
    def __init__(self):
        super().__init__()
        # Predictive correction around inherited log odds, including
        # evidence confidence interactions. Initial exact parent law.
        D=2*len(ORDERS)+3
        self.net=nn.Sequential(nn.Linear(D,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,f,p):
        z=(p[...,1]-p[...,0])
        extra=torch.stack((z.clamp(-12,12)/8.,z.abs().clamp(0,12)/8.,p[...,1].exp()),-1)
        delta=6.*self.net(torch.cat((f,extra),-1)).squeeze(-1).tanh()
        return torch.stack((F.logsigmoid(-z-delta),F.logsigmoid(z+delta)),-1)

class LargeEvidence(nn.Module):
    names=("native","adaptive","contextual5","dictionary_small","dictionary_large",
           "calibrated_small","calibrated_large")
    def __init__(self,parent,small,large,calibrators):
        super().__init__();self.parent=parent
        self.small=small;self.large=large
        self.calibrators=nn.ModuleList(calibrators);self.mode="calibrated_large"
        self.generated=False;self.last_laws=None
    @torch.no_grad()
    def forward(self,x,s=None):
        st,q1,q2=(None,None,None) if s is None else s
        self.parent.generated=self.generated;self.parent.mode="contextual5"
        p,st=self.parent(x,st)
        f,a,q1=read(x,self.small,q1);g,b,q2=read(x,self.large,q2)
        def law(v):return torch.stack((torch.log1p(-v),v.log()),-1)
        c=self.calibrators[0](f,p);d=self.calibrators[1](g,p)
        self.last_laws=dict(zip(self.names,(self.parent.last_laws["native"],self.parent.last_laws["adaptive"],p,law(a),law(b),c,d)))
        return self.last_laws[self.mode],(st,q1,q2)
