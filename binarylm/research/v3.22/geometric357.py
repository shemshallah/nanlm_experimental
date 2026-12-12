"""v3.57: evidence-protected geometric trajectory recruitment.
Spaced fingerprints retrieve candidate alignments; full Hamming distance
verifies them. Exact-only and tolerant controls have identical storage.
No tokens, text encoding constraints or trainable parameters.
"""
import math
import numpy as np
import torch
from numba import njit
from consolidated353 import ConsolidatedField,operator_check as check_parent
from evidence_newton353 import closed_loop
from symbiotic349 import odds,features

HORIZON=262144
SLOTS=16384
BEAM=4
MASK=(0x249249249249,0x492492492492,0x924924924924,0xffff)
FULL=(1<<48)-1

def initialize(horizon):
    # computational clock, evidence clock, contiguous evidence run, query code
    return (np.zeros(4,np.int64),np.zeros(horizon,np.uint8),
            np.zeros(horizon,np.int64),np.zeros(horizon,np.int64),
            np.full((4,SLOTS),-1,np.int64),np.full((4,SLOTS,2),-1,np.int64),
            np.full(BEAM,-1,np.int64),np.zeros((5,2),np.float64))

@njit(cache=True)
def distance(a,b):
    v=a^b;n=0
    while v:
        v=v&(v-1);n+=1
    return n

@njit(cache=True)
def slot_for(key):
    return ((key^(key>>16)^(key>>32))*65599)&(SLOTS-1)

@njit(cache=True)
def scan(z,x,ev,old,horizon,tolerance):
    meta,ring,codes,runs,tags,ptr,active,credit=old
    meta=meta.copy();ring=ring.copy();codes=codes.copy();runs=runs.copy()
    tags=tags.copy();ptr=ptr.copy();active=active.copy();credit=credit.copy()
    out=np.empty(len(x),np.float64);sources=np.full(len(x),-1,np.int64)
    stats=np.zeros(4,np.float64)
    cand=np.full(12,-1,np.int64);err=np.full(12,49,np.int64)
    chosen=np.full(BEAM,-1,np.int64);ce=np.full(BEAM,49,np.int64)
    for t in range(len(x)):
        now,ns,run,code=meta;floor=max(0,ns-horizon)
        count=0;err[:]=49;chosen[:]=-1;ce[:]=49
        if now>=48:
            # Advance candidate pointers even through a mismatch, then
            # re-verify the entire aligned history at the next query.
            for k in range(BEAM):
                j=active[k]
                if j>=floor+48 and j<ns and runs[j%horizon]>48:
                    e=distance(code,codes[j%horizon])
                    if e<=tolerance:cand[count]=j;err[count]=e;count+=1
            for h in range(4):
                key=code&MASK[h];slot=slot_for(key)
                if tags[h,slot]!=key:continue
                for k in range(2):
                    j=ptr[h,slot,k]
                    if j<floor+48 or j>=ns or runs[j%horizon]<=48:continue
                    e=distance(code,codes[j%horizon])
                    if e>tolerance:continue
                    duplicate=False
                    for u in range(count):
                        if cand[u]==j:duplicate=True;break
                    if not duplicate:cand[count]=j;err[count]=e;count+=1
            for k in range(min(count,BEAM)):
                best=-1
                for u in range(count):
                    if err[u]>tolerance:continue
                    if best<0 or err[u]<err[best] or (err[u]==err[best] and cand[u]>cand[best]):best=u
                if best<0:break
                chosen[k]=cand[best];ce[k]=err[best];err[best]=49
        p=1./(1.+math.exp(-min(40.,max(-40.,z[t]))))
        q=p;g=0.;copy=.5;bucket=0
        best=ce[0]
        if chosen[0]>=0:
            mass=0.;ones=0.
            for k in range(BEAM):
                if chosen[k]<0:continue
                w=math.exp(-(ce[k]-best)/2.)
                mass+=w;ones+=w*ring[chosen[k]%horizon]
            eps=min(.35,.02+.035*best)
            copy=eps+(1.-2.*eps)*ones/mass
            bucket=min(4,(best+1)//2)
            prior=(.45,.30,.20,.10,.05)[bucket]
            g=(8.*prior+credit[bucket,0])/(8.+credit[bucket,0]+credit[bucket,1])
            q=(1.-g)*p+g*copy
            sources[t]=chosen[0]
            stats[0]+=1;stats[1]+=best;stats[2]+=ns-chosen[0];stats[3]+=g
        q=min(1.-1e-12,max(1e-12,q));out[t]=q
        y=int(x[t])
        if ev[t] and chosen[0]>=0:
            resp=g*(copy if y else 1.-copy)/(q if y else 1.-q)
            credit[bucket,0]=.999*credit[bucket,0]+resp
            credit[bucket,1]=.999*credit[bucket,1]+1.-resp
        active[:]=-1
        for k in range(BEAM):
            j=chosen[k]
            if j>=0 and j+1<ns and runs[(j+1)%horizon]==runs[j%horizon]+1:
                if tolerance>0 or ring[j%horizon]==y:active[k]=j+1
        if ev[t]:
            if run>=48:
                for h in range(4):
                    key=code&MASK[h];slot=slot_for(key)
                    if tags[h,slot]==key:ptr[h,slot,1]=ptr[h,slot,0]
                    else:tags[h,slot]=key;ptr[h,slot,1]=-1
                    ptr[h,slot,0]=ns
            ring[ns%horizon]=y;codes[ns%horizon]=code;runs[ns%horizon]=run+1
            meta[1]=ns+1;meta[2]=run+1
        else:meta[2]=0
        meta[0]=now+1;meta[3]=((code<<1)|y)&FULL
    return out,(meta,ring,codes,runs,tags,ptr,active,credit),stats,sources

def advance(z,x,ev,state=None,horizon=HORIZON,tolerance=8):
    assert z.ndim==x.ndim==ev.ndim==1 and z.shape==x.shape==ev.shape
    return scan(z,x,ev,initialize(horizon) if state is None else state,horizon,tolerance)

def run(law,x,ev,state,tolerance):
    B,T=x.shape
    if state is None:state=(None,)*B
    z=odds(law).double().contiguous().numpy()
    xx=x.contiguous().numpy();ee=ev.contiguous().numpy()
    result=[];states=[];stats=[];sources=[]
    for i in range(B):
        p,s,v,j=advance(z[i],xx[i],ee[i],state[i],tolerance=tolerance)
        result.append(torch.from_numpy(np.stack((np.log1p(-p),np.log(p)),-1)))
        states.append(s);stats.append(v);sources.append(j)
    return torch.stack(result).to(law.dtype),tuple(states),np.stack(stats),np.stack(sources)

def operator_check():
    assert check_parent()
    rng=np.random.default_rng(35701)
    motif=rng.integers(0,2,2048,dtype=np.uint8)
    x=np.tile(motif,6)
    x[2048:]^=(rng.random(len(x)-2048)<.04).astype(np.uint8)
    z=np.zeros(len(x));ev=np.ones(len(x),bool)
    losses={};support={}
    for tol in (0,8):
        st=initialize(32768);p,s,v,j=advance(z,x,ev,st,32768,tol)
        a,r,_,i=advance(z[:3111],x[:3111],ev[:3111],st,32768,tol)
        b,q,_,k=advance(z[3111:],x[3111:],ev[3111:],r,32768,tol)
        assert np.array_equal(p,np.concatenate((a,b))) and np.array_equal(j,np.concatenate((i,k)))
        assert all(np.array_equal(c,d) for c,d in zip(s,q))
        assert all(np.array_equal(c,d) for c,d in zip(st,initialize(32768)))
        y=x.copy();y[5111:]^=1
        pp,_,_,_=advance(z,y,ev,st,32768,tol)
        assert np.array_equal(pp[:5112],p[:5112])
        _,q,_,j2=advance(z[:4096],x[:4096],np.zeros(4096,bool),s,32768,tol)
        assert s[0][1]==q[0][1] and np.all(j2<s[0][1])
        assert all(np.array_equal(s[k],q[k]) for k in (1,2,3,4,5,7))
        assert np.isfinite(p).all() and np.all((p>0)&(p<1))
        # Every retrieved source really satisfies tolerance and strict past.
        for t in np.flatnonzero(j>=0):
            src=j[t]
            assert 48<=src<t and np.count_nonzero(x[t-48:t]!=x[src-48:src])<=tol
        p=p[2048:];y=x[2048:]
        losses[tol]=float(-np.log2(np.where(y==1,p,1-p)).mean())
        support[tol]=float(v[0]/len(x))
    assert support[8]>support[0]+.1,(support,losses)
    print("GEOMETRIC_OPERATOR_PASS",losses,support,flush=True)
    return True

class GeometricField(ConsolidatedField):
    names=ConsolidatedField.names+("exact48","tolerant48","exact_composed","tolerant_composed")
    def __init__(self,scale):
        super().__init__(scale)
        self.mode="tolerant_composed";self.last_geometric=None;self.last_geo_sources=None
    @torch.no_grad()
    def forward(self,x,s=None):
        base,es,ts,en,tn=(None,)*5 if s is None else (s[:3],*s[3:])
        mode=self.mode;self.mode="protected_composed"
        try:_,base=super().forward(x,base)
        finally:self.mode=mode
        laws=self.last_laws
        p=laws["protected_trajectory"];z=odds(laws["protected_adaptive"])
        n=odds(laws["native"]);c=odds(laws["protected_context"])
        trusted=not self.generated;ev=torch.full_like(x,trusted,dtype=torch.bool)
        e,es,ea,ei=run(p,x,ev,es,0);t,ts,ta,ti=run(p,x,ev,ts,8)
        a,en,_=closed_loop(odds(e),features(odds(e),z,n,c),x,en,True,False,trusted)
        b,tn,_=closed_loop(odds(t),features(odds(t),z,n,c),x,tn,True,False,trusted)
        laws.update(exact48=e,tolerant48=t,exact_composed=a,tolerant_composed=b)
        self.last_geometric=(ea,ta);self.last_geo_sources=(ei,ti)
        return laws[mode],(*base,es,ts,en,tn)
