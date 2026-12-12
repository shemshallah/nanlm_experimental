"""v3.58: transferable acquired evidence, independent of query state.
Use promoted v3.54 protected field; no context trees or geometric arm.
Genuine training text acquires experiential memory, then a new stream
starts with native and transient query state reset. No target leakage.
"""
import numpy as np
import torch
from consolidated353 import ConsolidatedField

def detach_query(protected):
    rm,pm,h,c,t,n=protected
    def persistent(s):
        tail,table,clock,run=s
        return (torch.zeros_like(tail),table,0,0)
    def newton(s):
        code,clock,w,cov=s
        return (torch.zeros_like(code),torch.zeros_like(clock),w,cov)
    def trajectory(q):
        meta,query,ring,runs,tags,ptr,active,length,credit=q
        m=meta.copy()
        m[0]=0;m[2]=0;m[3]=0;m[4]=0
        return (m,np.zeros_like(query),ring,runs,tags,ptr,
                np.full_like(active,-1),np.zeros_like(length),credit)
    return (persistent(rm),persistent(pm),h,newton(c),
            tuple(trajectory(q) for q in t),newton(n))

def fresh_query(protected):
    return None if protected is None else (None,None,detach_query(protected))

@torch.no_grad()
def acquire(model,x,chunk=256):
    assert x.ndim==2 and x.shape[1]%chunk==0
    model.generated=False;model.mode="protected_composed";s=None
    for i in range(0,x.shape[1],chunk):
        _,s=model(x[:,i:i+chunk],s)
    return detach_query(s[2])
