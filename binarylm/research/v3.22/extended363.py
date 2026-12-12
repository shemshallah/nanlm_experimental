"""v3.63: capacity-matched evidence scaling and domain-adaptive arbitration."""
import torch
from large362 import LargeEvidence
from specialize355 import switch
from multi361 import contextual,operator_check as router_check

class ExtendedEvidence(LargeEvidence):
    # small = promoted 64M dictionary; large = new 512M dictionary.
    names=LargeEvidence.names+("global3","contextual3")
    def __init__(self,parent,old,new,calibrators):
        super().__init__(parent,old,new,calibrators)
        self.mode="contextual3"
        self.last_weights=None
    @torch.no_grad()
    def forward(self,x,s=None):
        base,w,ctx=(None,None,None) if s is None else (s[:3],s[3],s[4])
        mode=self.mode;self.mode="calibrated_large"
        try:_,base=super().forward(x,base)
        finally:self.mode=mode
        laws=torch.stack(tuple(self.last_laws[k] for k in ("contextual5","calibrated_small","calibrated_large")),-2)
        g,w,_=switch(laws,x,w,not self.generated)
        c,ctx,mean=contextual(laws,x,ctx,not self.generated)
        self.last_laws.update(global3=g,contextual3=c)
        self.last_weights=mean
        return self.last_laws[mode],(*base,w,ctx)
