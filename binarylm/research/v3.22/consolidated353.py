"""v3.53: protected trajectory-first experience; common neural trunk.
All-observed parity with v3.49 is an explicit regression criterion.
Protection applies to outer experiential state only, not native trunk.
"""
import torch
import numpy as np
from torch import nn
from arbitration345 import arbitrate
from persistent343 import PersistentField
from evidence_persistent353 import EvidencePersistent
from evidence_newton353 import closed_loop as protected_newton,operator_check as check_protected_newton
from closedloop346 import closed_loop
from evidence351 import predict,operator_check as check_evidence
from trajectory348 import run
from symbiotic349 import odds,features,operator_check as check_symbiotic

def operator_check():
    return check_evidence() and check_symbiotic() and check_protected_newton()

def choose(laws,x,hist,trusted):
    if trusted:return arbitrate(laws,x,hist,2048)
    B,T,E,_=laws.shape
    if hist is None:hist=laws.new_zeros(B,2048,E)
    w=.95*(hist.sum(1,keepdim=True)/8.).softmax(-1)+.05/E
    w=w.expand(B,T,E)
    return torch.logsumexp(laws+w.log()[...,None],-2),hist,w

class ConsolidatedField(nn.Module):
    names=("native","residual","posterior","adaptive2048","context_newton","trajectory_long","trajectory_then_newton",
           "protected_adaptive","protected_context","protected_trajectory","protected_composed")
    def __init__(self,scale):
        super().__init__()
        self.residual=PersistentField(scale,"residual")
        self.posterior=PersistentField(scale,"posterior")
        self.posterior.trunk=self.residual.trunk
        self.pr=EvidencePersistent(scale,"residual");self.pr.trunk=self.residual.trunk
        self.pp=EvidencePersistent(scale,"posterior");self.pp.trunk=self.residual.trunk
        self.mode="protected_composed";self.generated=False
        self.requires_grad_(False);self.eval()
        self.last_laws=None;self.last_sources=None
    def sync_interfaces(self):
        self.pr.load_state_dict(self.residual.state_dict(),strict=True)
        self.pp.load_state_dict(self.posterior.state_dict(),strict=True)
    @torch.no_grad()
    def forward(self,x,s=None):
        base,ordinary,protected=(None,)*3 if s is None else s
        n,base,e,k,ob=self.residual.trunk(x,base)
        rm,pm,h,cs,ts,ns=(None,)*6 if ordinary is None else ordinary
        r,(_,rm)=self.residual.predict_from_trunk(x,n,base,k,rm)
        p,(_,pm)=self.posterior.predict_from_trunk(x,n,base,k,pm)
        a,h,_=choose(torch.stack((n,r,p),-2),x,h,True)
        z=odds(a);nz=odds(n)
        c,cs,_=closed_loop(z,features(z,nz,odds(r),odds(p)),x,cs,True,False)
        t,ts,_=run(z,x,ts,262144);tz=odds(t)
        q,ns,_=closed_loop(tz,features(tz,z,nz,odds(c)),x,ns,True,False)
        ordinary=(rm,pm,h,cs,ts,ns)
        rm,pm,h,cs,ts,ns=(None,)*6 if protected is None else protected
        trusted=not self.generated
        r2,(_,rm)=self.pr.predict_from_trunk(x,n,base,k,rm,trusted)
        p2,(_,pm)=self.pp.predict_from_trunk(x,n,base,k,pm,trusted)
        a2,h,_=choose(torch.stack((n,r2,p2),-2),x,h,trusted)
        z2=odds(a2)
        c2,cs,_=protected_newton(z2,features(z2,nz,odds(r2),odds(p2)),x,cs,True,False,trusted)
        ev=torch.full_like(x,trusted,dtype=torch.bool)
        t2,ts,_,sources=predict(a2,x,ev,ts);tz2=odds(t2)
        q2,ns,_=protected_newton(tz2,features(tz2,z2,nz,odds(c2)),x,ns,True,False,trusted)
        protected=(rm,pm,h,cs,ts,ns)
        self.last_sources=sources
        self.last_laws=dict(zip(self.names,(n,r,p,a,c,t,q,a2,c2,t2,q2)))
        return self.last_laws[self.mode],(base,ordinary,protected)
