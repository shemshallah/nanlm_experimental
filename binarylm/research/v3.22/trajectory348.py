"""v3.48: persistent trajectory memory with exact suffix identity.
A native forecast can recruit past continuation trajectories. Each
source is strictly earlier than its query, and is advanced only after
the observed bit agrees with that source. CPU reference, no BLAS.
"""
import math
import numpy as np
import torch
from torch.nn.functional import logsigmoid
from numba import njit
from arbitration345 import ArbitrationField

LENGTHS=(12,16,24,32,48)
SLOTS=32768
BEAM=4
MAXMATCH=256

@njit(cache=True)
def trajectory(z,x,oldcode,oldclock,oldring,oldtags,oldptr,oldactive,oldlength,oldcredit,horizon):
    B,T=x.shape
    code=oldcode.copy();clock=oldclock.copy();ring=oldring.copy()
    tags=oldtags.copy();ptr=oldptr.copy()
    active=oldactive.copy();length=oldlength.copy();credit=oldcredit.copy()
    out=np.empty((B,T),np.float64)
    support=0.;longest=0.;distance=0.;gate_total=0.
    for b in range(B):
        for t in range(T):
            now=clock[b]
            floor=max(0,now-horizon)
            candidates=np.full(14,-1,np.int64)
            lengths=np.zeros(14,np.int64)
            n=0
            # Continuing a trajectory requires every intervening bit to agree.
            for a in range(BEAM):
                j=active[b,a]
                m=min(length[b,a],j-floor)
                if floor<=j<now and m>=12:
                    candidates[n]=j;lengths[n]=m;n+=1
            # Recruit additional trajectories from exact, collision-checked suffix tags.
            for h in range(len(LENGTHS)):
                L=LENGTHS[h]
                if now<L:continue
                tag=code[b]&((1<<L)-1)
                slot=((tag^(tag>>15)^(tag>>30))*65599)&(SLOTS-1)
                if tags[b,h,slot]!=tag:continue
                for a in range(2):
                    j=ptr[b,h,slot,a]
                    if j>=now or j-L<floor:continue
                    m=L
                    while m<MAXMATCH and j-m-1>=floor and ring[b,(j-m-1)%horizon]==ring[b,(now-m-1)%horizon]:
                        m+=1
                    found=-1
                    for k in range(n):
                        if candidates[k]==j:found=k;break
                    if found>=0:lengths[found]=max(lengths[found],m)
                    else:
                        candidates[n]=j;lengths[n]=m;n+=1
            # Retain distinct sources with longest matches, newest first on ties.
            chosen=np.full(BEAM,-1,np.int64)
            chosen_len=np.zeros(BEAM,np.int64)
            for a in range(min(n,BEAM)):
                best=-1
                for k in range(n):
                    if lengths[k]>0 and (best<0 or lengths[k]>lengths[best] or (lengths[k]==lengths[best] and candidates[k]>candidates[best])):
                        best=k
                if best<0:break
                chosen[a]=candidates[best];chosen_len[a]=lengths[best];lengths[best]=0
            p=1./(1.+math.exp(-min(40.,max(-40.,z[b,t]))))
            prob=p
            m=chosen_len[0]
            y=x[b,t]
            if m>=12:
                mass=0.;ones=0.
                for a in range(BEAM):
                    j=chosen[a]
                    if j<0:continue
                    weight=math.exp((chosen_len[a]-m)/8.)
                    mass+=weight;ones+=weight*ring[b,j%horizon]
                eps=max(.005,.25*math.exp(-(m-12)/16.))
                copy=eps+(1.-2.*eps)*ones/mass
                bucket=0
                if m>=16:bucket=1
                if m>=24:bucket=2
                if m>=32:bucket=3
                if m>=48:bucket=4
                if m>=64:bucket=5
                prior=(.10,.25,.45,.65,.80,.90)[bucket]
                g=(8.*prior+credit[b,bucket,0])/(8.+credit[b,bucket,0]+credit[b,bucket,1])
                prob=(1.-g)*p+g*copy
                # Assign completed outcome credit to the actual mixture experts.
                # This is a discounted soft-count heuristic, not exact Bayes.
                resp=g*(copy if y==1 else 1.-copy)/max(1e-30,prob if y==1 else 1.-prob)
                credit[b,bucket,0]=.999*credit[b,bucket,0]+resp
                credit[b,bucket,1]=.999*credit[b,bucket,1]+1.-resp
                support+=1.;longest+=m;distance+=now-chosen[0];gate_total+=g
            prob=min(1.-1e-12,max(1e-12,prob))
            out[b,t]=math.log(prob)-math.log1p(-prob)
            # Only now commit the observed bit and advance matching sources.
            active[b,:]=-1;length[b,:]=0
            for a in range(BEAM):
                j=chosen[a]
                if j>=0 and ring[b,j%horizon]==y:
                    active[b,a]=j+1;length[b,a]=min(MAXMATCH,chosen_len[a]+1)
            for h in range(len(LENGTHS)):
                L=LENGTHS[h]
                if now<L:continue
                tag=code[b]&((1<<L)-1)
                slot=((tag^(tag>>15)^(tag>>30))*65599)&(SLOTS-1)
                if tags[b,h,slot]==tag:ptr[b,h,slot,1]=ptr[b,h,slot,0]
                else:tags[b,h,slot]=tag;ptr[b,h,slot,1]=-1
                ptr[b,h,slot,0]=now
            ring[b,now%horizon]=y
            code[b]=((code[b]<<1)|y)&((1<<48)-1)
            clock[b]+=1
    return out,code,clock,ring,tags,ptr,active,length,credit,np.array([support/(B*T),longest/max(support,1.),distance/max(support,1.),gate_total/max(support,1.)])

def initialize(B,horizon):
    return (np.zeros(B,np.int64),np.zeros(B,np.int64),np.zeros((B,horizon),np.uint8),
            np.full((B,len(LENGTHS),SLOTS),-1,np.int64),
            np.full((B,len(LENGTHS),SLOTS,2),-1,np.int64),
            np.full((B,BEAM),-1,np.int64),np.zeros((B,BEAM),np.int64),
            np.zeros((B,6,2),np.float64))

def run(z,x,state,horizon):
    if state is None:state=tuple(torch.from_numpy(a) for a in initialize(x.shape[0],horizon))
    r=trajectory(z.detach().double().contiguous().numpy(),x.contiguous().numpy(),
                 *(v.contiguous().numpy() for v in state),horizon)
    logits=torch.from_numpy(r[0]).to(z.dtype)
    return torch.stack((logsigmoid(-logits),logsigmoid(logits)),-1),tuple(torch.from_numpy(v) for v in r[1:9]),r[9]

def operator_check():
    rng=np.random.default_rng(34801)
    motif=rng.integers(0,2,size=(1,2048),dtype=np.int64)
    x=np.tile(motif,(1,4));z=np.zeros(x.shape)
    states={}
    losses={}
    for horizon in (1024,8192):
        s=initialize(1,horizon)
        full=trajectory(z,x,*s,horizon)
        cut=3333
        a=trajectory(z[:,:cut],x[:,:cut],*s,horizon)
        b=trajectory(z[:,cut:],x[:,cut:],*a[1:9],horizon)
        assert np.array_equal(np.concatenate((a[0],b[0]),1),full[0])
        assert all(np.array_equal(v,w) for v,w in zip(b[1:9],full[1:9]))
        y=x.copy();y[:,4000:]^=1
        q=trajectory(z,y,*s,horizon)
        assert np.array_equal(q[0][:,:4001],full[0][:,:4001])
        assert all(np.array_equal(v,w) for v,w in zip(s,initialize(1,horizon)))
        loss=np.logaddexp(0.,(1.-2.*x)*full[0])/math.log(2)
        losses[horizon]=float(loss[:,2048:].mean())
        states[horizon]=full[9].tolist()
    assert losses[8192]<losses[1024]-.3,(losses,states)
    print("TRAJECTORY_OPERATOR",losses,states,flush=True)
    return True

class TrajectoryField(ArbitrationField):
    names=ArbitrationField.names+("trajectory_short","trajectory_long")
    def __init__(self,scale):
        super().__init__(scale);self.mode="trajectory_long";self.last_correction=None
    @torch.no_grad()
    def forward(self,x,s=None):
        base,short,long=(None,)*3 if s is None else s
        mode=self.mode;self.mode="adaptive2048"
        try:_,base=super().forward(x,base)
        finally:self.mode=mode
        laws=self.last_laws
        z=laws["adaptive2048"][...,1]-laws["adaptive2048"][...,0]
        a,short,sa=run(z,x,short,1024)
        b,long,sb=run(z,x,long,262144)
        laws["trajectory_short"]=a; laws["trajectory_long"]=b
        self.last_correction=(sa,sb)
        return laws[mode],(base,short,long)
