"""v3.50 evidence-separated trajectory CPU reference."""
import math
import numpy as np
from numba import njit
LENGTHS=(12,16,24,32,48)
SLOTS=32768
BEAM=4
MAXMATCH=256
def initialize(horizon=262144):
    assert horizon>=MAXMATCH
    return (np.zeros(5,np.int64),np.zeros(MAXMATCH,np.uint8),
            np.zeros(horizon,np.uint8),np.zeros(horizon,np.int64),
            np.full((5,SLOTS),-1,np.int64),np.full((5,SLOTS,2),-1,np.int64),
            np.full(BEAM,-1,np.int64),np.zeros(BEAM,np.int64),np.zeros((6,2),np.float64))

@njit(cache=True)
def scan(z,x,evidence,uniforms,generate,old,horizon):
    meta,query,ring,runs,tags,ptr,active,length,credit=old
    meta=meta.copy();query=query.copy();ring=ring.copy();runs=runs.copy()
    tags=tags.copy();ptr=ptr.copy();active=active.copy();length=length.copy();credit=credit.copy()
    out=np.empty(len(x),np.float64);emitted=np.empty(len(x),np.uint8)
    stats=np.zeros(3,np.float64);source=np.full(len(x),-1,np.int64)
    candidates=np.empty(14,np.int64);lengths=np.empty(14,np.int64)
    chosen=np.empty(BEAM,np.int64);chosen_len=np.empty(BEAM,np.int64)
    for t in range(len(x)):
        now,ns,run,code,_=meta
        floor=max(0,ns-horizon)
        n=0
        for a in range(BEAM):
            j=active[a]
            if floor<=j<ns:
                m=min(length[a],j-floor,runs[j%horizon]-1,now)
                if m>=12:candidates[n]=j;lengths[n]=m;n+=1
        for h in range(5):
            L=LENGTHS[h]
            if now<L:continue
            tag=code&((1<<L)-1)
            slot=((tag^(tag>>15)^(tag>>30))*65599)&(SLOTS-1)
            if tags[h,slot]!=tag:continue
            for a in range(2):
                j=ptr[h,slot,a]
                if j>=ns or j-L<floor or runs[j%horizon]<=L:continue
                m=L
                limit=min(MAXMATCH,now,j-floor,runs[j%horizon]-1)
                while m<limit and ring[(j-m-1)%horizon]==query[(now-m-1)%MAXMATCH]:m+=1
                found=-1
                for k in range(n):
                    if candidates[k]==j:found=k;break
                if found>=0:lengths[found]=max(lengths[found],m)
                else:candidates[n]=j;lengths[n]=m;n+=1
        chosen[:]=-1;chosen_len[:]=0
        for a in range(min(n,BEAM)):
            best=-1
            for k in range(n):
                if lengths[k]>0 and (best<0 or lengths[k]>lengths[best] or (lengths[k]==lengths[best] and candidates[k]>candidates[best])):best=k
            if best<0:break
            chosen[a]=candidates[best];chosen_len[a]=lengths[best];lengths[best]=0
        p=1./(1.+math.exp(-min(40.,max(-40.,z[t]))))
        prob=p;g=0.;copy=.5;bucket=0;m=chosen_len[0]
        if m>=12:
            mass=0.;ones=0.
            for a in range(BEAM):
                j=chosen[a]
                if j<0:continue
                w=math.exp((chosen_len[a]-m)/8.)
                mass+=w;ones+=w*ring[j%horizon]
            eps=max(.005,.25*math.exp(-(m-12)/16.))
            copy=eps+(1.-2.*eps)*ones/mass
            if m>=16:bucket=1
            if m>=24:bucket=2
            if m>=32:bucket=3
            if m>=48:bucket=4
            if m>=64:bucket=5
            prior=(.10,.25,.45,.65,.80,.90)[bucket]
            g=(8.*prior+credit[bucket,0])/(8.+credit[bucket,0]+credit[bucket,1])
            prob=(1.-g)*p+g*copy
            source[t]=chosen[0]
            stats[0]+=1;stats[1]+=ns-chosen[0];stats[2]+=g
        prob=min(1.-1e-12,max(1e-12,prob));out[t]=prob
        y=int(uniforms[t]<prob) if generate else int(x[t]);emitted[t]=y
        trusted=evidence[t]
        if trusted and m>=12:
            resp=g*(copy if y else 1.-copy)/(prob if y else 1.-prob)
            credit[bucket,0]=.999*credit[bucket,0]+resp
            credit[bucket,1]=.999*credit[bucket,1]+1.-resp
        active[:]=-1;length[:]=0
        for a in range(BEAM):
            j=chosen[a]
            if j>=0 and ring[j%horizon]==y and j+1<ns and runs[(j+1)%horizon]==runs[j%horizon]+1:
                active[a]=j+1;length[a]=min(MAXMATCH,chosen_len[a]+1)
        if trusted:
            for h in range(5):
                L=LENGTHS[h]
                if run<L:continue
                tag=code&((1<<L)-1)
                slot=((tag^(tag>>15)^(tag>>30))*65599)&(SLOTS-1)
                if tags[h,slot]==tag:ptr[h,slot,1]=ptr[h,slot,0]
                else:tags[h,slot]=tag;ptr[h,slot,1]=-1
                ptr[h,slot,0]=ns
            ring[ns%horizon]=y;runs[ns%horizon]=run+1
            meta[1]=ns+1;meta[2]=run+1
        else:meta[2]=0
        query[now%MAXMATCH]=y
        meta[0]=now+1;meta[3]=((code<<1)|y)&((1<<48)-1);meta[4]=int(trusted)
    return out,emitted,(meta,query,ring,runs,tags,ptr,active,length,credit),stats,source

def advance(logits,bits,state=None,evidence=None,horizon=262144,uniforms=None):
    z=np.asarray(logits,dtype=np.float64);x=np.asarray(bits,dtype=np.uint8)
    assert z.ndim==1 and x.shape==z.shape and np.all(x<=1)
    ev=np.ones(len(x),np.bool_) if evidence is None else np.asarray(evidence,np.bool_)
    assert ev.shape==x.shape
    generate=uniforms is not None
    u=np.zeros(len(x),np.float64) if uniforms is None else np.asarray(uniforms,np.float64)
    assert u.shape==x.shape and np.all((u>=0)&(u<1))
    return scan(z,x,ev,u,generate,initialize(horizon) if state is None else state,horizon)
