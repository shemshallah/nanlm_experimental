"""v3.46: causal closed-loop predictive assimilation on actual trained experts.

Online local logistic Newton updates, block-diagonal across context heads.
The final emitted probability, not a frozen expert's probability, drives
the update. This is a CPU reference operator, not a CUDA implementation.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F
from numba import njit
from arbitration345 import ArbitrationField

D=5
SLOTS=4369  # global + 2**4 + 2**8 + 2**12

@njit(cache=True)
def learn(z,features,bits,oldcode,oldclock,oldw,oldcov,contextual,joint=False):
    B,T=z.shape
    # Do not mutate incoming state: sampling can branch from it.
    code=oldcode.copy()
    clock=oldclock.copy()
    w=oldw.copy()
    cov=oldcov.copy()
    out=np.empty((B,T),np.float64)
    mean_abs=0.
    for b in range(B):
        for t in range(T):
            f=features[b,t]
            ids=np.empty(4,np.int64)
            ids[0]=0
            ids[1]=1+(code[b]&15)
            ids[2]=17+(code[b]&255)
            ids[3]=273+(code[b]&4095)
            scales=np.zeros(4,np.float64)
            scales[0]=1.
            if contextual:
                if clock[b]>=4:scales[1]=.5
                if clock[b]>=8:scales[2]=.5
                if clock[b]>=12:scales[3]=.5
            correction=0.
            for h in range(4):
                if scales[h]==0.:continue
                slot=ids[h]
                for i in range(D):
                    correction+=scales[h]*w[b,slot,i]*f[i]
            correction=min(4.,max(-4.,correction))
            pred=z[b,t]+correction
            out[b,t]=pred
            mean_abs+=abs(correction)
            # This is the probability actually emitted before the observation.
            p=1./(1.+math.exp(-min(40.,max(-40.,pred))))
            error=bits[b,t]-p
            fisher=p*(1.-p)
            # Explicit small contractions avoid Numba BLAS/SciPy dependency.
            # Joint denominator is the diagonal-block projection of the
            # rank-one update of a block-diagonal inverse curvature.
            u=np.zeros((4,D),np.float64)
            quadratic=np.zeros(4,np.float64)
            for h in range(4):
                if scales[h]==0.:continue
                slot=ids[h]
                for i in range(D):
                    for j in range(D):u[h,i]+=cov[b,slot,i,j]*(f[j]*scales[h])
                    quadratic[h]+=f[i]*scales[h]*u[h,i]
            total=0.
            for h in range(4):total+=quadratic[h]
            for h in range(4):
                if scales[h]==0.:continue
                slot=ids[h]
                denom=1.+fisher*(total if joint else quadratic[h])
                for i in range(D):
                    for j in range(D):
                        cov[b,slot,i,j]-=fisher*u[h,i]*u[h,j]/denom
                    w[b,slot,i]=min(3.,max(-3.,w[b,slot,i]+.5*error*u[h,i]/denom))
            # The bit becomes sensory history only AFTER its law is emitted.
            code[b]=((code[b]<<1)|bits[b,t])&4095
            clock[b]+=1
    return out,code,clock,w,cov,mean_abs/(B*T)

def initialize(batch,contextual):
    slots=SLOTS if contextual else 1
    return (torch.zeros(batch,dtype=torch.long),torch.zeros(batch,dtype=torch.long),
            torch.zeros(batch,slots,D,dtype=torch.float64),
            (.25*torch.eye(D,dtype=torch.float64)).expand(batch,slots,D,D).clone())

def closed_loop(z,f,x,state,contextual,joint=False):
    assert z.device.type=="cpu" and x.device.type=="cpu"
    if state is None:state=initialize(x.shape[0],contextual)
    result=learn(z.detach().double().contiguous().numpy(),
                 f.detach().double().contiguous().numpy(),x.contiguous().numpy(),
                 *(v.contiguous().numpy() for v in state),contextual,joint)
    logits=torch.from_numpy(result[0]).to(z.dtype)
    law=torch.stack((F.logsigmoid(-logits),F.logsigmoid(logits)),-1)
    new=tuple(torch.from_numpy(v) for v in result[1:5])
    return law,new,float(result[5])

def operator_check():
    # Arithmetic/causal unit test, not a miniature neural-model experiment.
    z=torch.zeros(2,24)
    f=torch.ones(2,24,D);f[:,:,1:]=0.
    x=torch.tensor([[1,0,1,1,0,1,0,1]*3,[0,1,0,0,1,0,1,0]*3])
    for mode,joint in ((False,False),(True,False),(True,True)):
        full,st,_=closed_loop(z,f,x,None,mode,joint)
        assert torch.equal(full[:,0],torch.full_like(full[:,0],-math.log(2)))
        assert full[0,1,1]>full[0,1,0] and full[1,1,0]>full[1,1,1]
        a,s,_=closed_loop(z[:,:9],f[:,:9],x[:,:9],None,mode,joint)
        b,s,_=closed_loop(z[:,9:],f[:,9:],x[:,9:],s,mode,joint)
        assert (torch.cat((a,b),1)-full).abs().max()<2e-7
        assert all(torch.equal(v,q) for v,q in zip(s,st))
        y=x.clone();y[:,10:]^=1
        other,_,_=closed_loop(z,f,y,None,mode,joint)
        assert (full[:,:11]-other[:,:11]).abs().max()<2e-7
        # Input state must remain immutable under a repeated branch.
        snapshot=tuple(v.clone() for v in s)
        closed_loop(z,f,x,s,mode,joint)
        assert all(torch.equal(v,q) for v,q in zip(snapshot,s))
    return True

class ClosedLoopField(ArbitrationField):
    names=ArbitrationField.names+("global_newton","context_newton","joint_newton")
    def __init__(self,scale):
        super().__init__(scale)
        self.mode="context_newton"
        self.last_correction=None

    @torch.no_grad()
    def forward(self,x,s=None):
        base,gstate,cstate,jstate=(None,)*4 if s is None else s
        mode=self.mode
        self.mode="adaptive2048"
        try:_,base=super().forward(x,base)
        finally:self.mode=mode
        laws=self.last_laws
        odds=lambda law:law[...,1]-law[...,0]
        z=odds(laws["adaptive2048"])
        f=torch.stack((torch.ones_like(z),z.clamp(-8,8)/4.,
             (odds(laws["native"])-z).clamp(-4,4),
             (odds(laws["residual"])-z).clamp(-4,4),
             (odds(laws["posterior"])-z).clamp(-4,4)),-1)
        g,gstate,ga=closed_loop(z,f,x,gstate,False)
        c,cstate,ca=closed_loop(z,f,x,cstate,True)
        j,jstate,ja=closed_loop(z,f,x,jstate,True,True)
        laws["joint_newton"]=j
        laws["global_newton"]=g
        laws["context_newton"]=c
        self.last_correction=(ga,ca,ja)
        return laws[mode],(base,gstate,cstate,jstate)
