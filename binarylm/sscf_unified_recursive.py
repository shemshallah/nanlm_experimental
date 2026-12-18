"""Shared-operator recursive predictive refinement candidate.

The same low-rank residual operator is iterated K times (K=1/2/4); updates are
prequential and bounded. Set iterations=1 for the matched single-pass control.
"""
from __future__ import annotations
import math
import numpy as np
from sscf_unified import SSCFUnifiedSystem

class SSCFUnifiedRecursive(SSCFUnifiedSystem):
    VERSION="recursive-v1"
    def __init__(self,*args,iterations=2,lr=0.002,feedback=0.35,clip=0.35,adaptive_stop=True,stop_tol=0.002,**kwargs):
        super().__init__(*args,**kwargs); self.iterations=int(iterations)
        if self.iterations not in (1,2,4): raise ValueError("iterations must be 1, 2, or 4")
        self.lr=float(lr); self.feedback=float(feedback); self.clip=float(clip)
        self.adaptive_stop=bool(adaptive_stop); self.stop_tol=float(stop_tol); self.reset_recursive()
    def reset_recursive(self):
        self._w=None; self._g=None
    def predict_bits(self,X,y,zbase,rawn=None,mask=None,ex=None,rss=None,
                     wiki_bits=None,use_wiki_expert=True):
        Xf=self._feature_matrix(X,rawn); yy=np.asarray(y,np.float32).reshape(-1)
        base=np.asarray(super().predict_bits(X,yy,zbase,rawn=rawn,mask=mask,ex=ex,rss=rss,
                   wiki_bits=wiki_bits,use_wiki_expert=use_wiki_expert),np.float32)
        D=Xf.shape[1]
        update_mask=(self.mask_from_evidence(ex,rss) if mask is None and ex is not None and rss is not None else (np.ones(len(yy),np.float32) if mask is None else np.asarray(mask,np.float32)))
        if self._w is None: self._w=np.zeros(D,np.float32); self._g=np.ones(D,np.float32)*0.1
        out=np.empty_like(base); state=0.0
        for t in range(len(base)):
            # Shared operator F(q,x)=q + tanh(<w,x> + feedback*q), reused K times.
            q=0.0
            drive=float(np.clip(Xf[t]@self._w,-2,2))
            for _ in range(self.iterations):
                q_next=float(np.clip(q+float(np.tanh(drive+self.feedback*q))*self.clip,-self.clip,self.clip))
                step=abs(q_next-q); q=q_next
                if self.adaptive_stop and step<self.stop_tol: break
            out[t]=base[t]+q
            p=1/(1+math.exp(-float(np.clip(out[t],-30,30))))
            err=float(yy[t])-p
            if update_mask[t]>0.5:
                self._g=0.999*self._g+0.001*(Xf[t]*Xf[t])
                self._w+=self.lr*err*Xf[t]/(np.sqrt(self._g)+1e-4)
        return out
