"""v3.60: selective evidence transfer on the native recovery lineage.

One neural computation, two independently acquired outer experience
states. Causal fixed-share selection between cold and transferred laws.
No oracle domain labels, gradient training, or decoding constraints.
"""
import math
import torch
from torch import nn
from consolidated353 import choose
from evidence351 import predict
from evidence_newton353 import closed_loop
from symbiotic349 import odds,features
from specialize355 import switch
from transfer358 import detach_query

class SelectiveTransfer(nn.Module):
    names=("native","cold","wiki","fixed","adaptive")
    def __init__(self,parent,prime):
        super().__init__()
        self.parent=parent;self.prime=prime
        self.generated=False;self.mode="adaptive"
        self.last_laws=None;self.last_weights=None;self.last_sources=None
    def branch(self,x,n,k,base,state,trusted):
        rm,pm,h,cs,ts,ns=(None,)*6 if state is None else state
        r,(_,rm)=self.parent.pr.predict_from_trunk(x,n,base,k,rm,trusted)
        p,(_,pm)=self.parent.pp.predict_from_trunk(x,n,base,k,pm,trusted)
        a,h,_=choose(torch.stack((n,r,p),-2),x,h,trusted)
        z=odds(a);nz=odds(n)
        c,cs,_=closed_loop(z,features(z,nz,odds(r),odds(p)),x,cs,True,False,trusted)
        ev=torch.full_like(x,trusted,dtype=torch.bool)
        t,ts,_,src=predict(a,x,ev,ts);tz=odds(t)
        q,ns,_=closed_loop(tz,features(tz,z,nz,odds(c)),x,ns,True,False,trusted)
        return q,(rm,pm,h,cs,ts,ns),src
    @torch.no_grad()
    def forward(self,x,s=None):
        base,cold,warm,w=(None,None,detach_query(self.prime),None) if s is None else s
        n,base,e,k,ob=self.parent.residual.trunk(x,base)
        trusted=not self.generated
        c,cold,_=self.branch(x,n,k,base,cold,trusted)
        p,warm,src=self.branch(x,n,k,base,warm,trusted)
        laws=torch.stack((c,p),-2)
        fixed=torch.logsumexp(laws,-2)-math.log(2.)
        a,w,mean=switch(laws,x,w,trusted)
        self.last_laws=dict(zip(self.names,(n,c,p,fixed,a)))
        self.last_weights=mean
        self.last_sources=src
        return self.last_laws[self.mode],(base,cold,warm,w)
