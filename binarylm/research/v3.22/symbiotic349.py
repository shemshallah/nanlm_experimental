"""v3.49: joint experiential prediction with ordered and parallel controls.
All arms share one frozen trained trunk and the two v3.43 interfaces.
Online states are distinct for each arm; no target leakage or extra training.
"""
import torch
import numpy as np
from arbitration345 import ArbitrationField
from closedloop346 import closed_loop,operator_check as check_newton
from trajectory348 import run,operator_check as check_trajectory

def odds(law):return law[...,1]-law[...,0]

def features(z,*other):
    assert len(other)==3
    return torch.stack((torch.ones_like(z),z.clamp(-8,8)/4.,
                        *((v-z).clamp(-4,4) for v in other)),-1)

def operator_check():
    return check_newton() and check_trajectory()

class SymbioticField(ArbitrationField):
    names=ArbitrationField.names+("context_newton","trajectory_long","parallel",
                                 "newton_then_trajectory","trajectory_then_newton",
                                 "joint_experiential")
    def __init__(self,scale):
        super().__init__(scale)
        self.mode="joint_experiential"
        self.last_correction=None
        self.last_newton=None
    @torch.no_grad()
    def forward(self,x,s=None):
        base,ns,ts,nts,tns,js=(None,)*6 if s is None else s
        mode=self.mode
        self.mode="adaptive2048"
        try:_,base=super().forward(x,base)
        finally:self.mode=mode
        laws=self.last_laws
        z=odds(laws["adaptive2048"])
        n=odds(laws["native"]);r=odds(laws["residual"]);p=odds(laws["posterior"])
        c,ns,ca=closed_loop(z,features(z,n,r,p),x,ns,True,False)
        t,ts,ta=run(z,x,ts,262144)
        cz,tz=odds(c),odds(t)
        nt,nts,nta=run(cz,x,nts,262144)
        tn,tns,tna=closed_loop(tz,features(tz,z,n,cz),x,tns,True,False)
        parallel=torch.logaddexp(c,t)-np.log(2.)
        q=odds(parallel)
        j,js,ja=closed_loop(q,features(q,z,cz,tz),x,js,True,True)
        laws.update(context_newton=c,trajectory_long=t,parallel=parallel,
                    newton_then_trajectory=nt,trajectory_then_newton=tn,joint_experiential=j)
        self.last_correction=(ta,nta)
        self.last_newton=(ca,tna,ja)
        return laws[mode],(base,ns,ts,nts,tns,js)
