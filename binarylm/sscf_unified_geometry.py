"""Conditional expert geometry candidate.

Learns a small prequential interaction correction over expert agreement/disagreement
features. It leaves the incumbent Bayesian router intact and adds only a bounded residual.
"""
from __future__ import annotations
import math
import numpy as np
from sscf_unified import SSCFUnifiedSystem, online_mix_adapt, bayes_multiscale_predict

class SSCFUnifiedGeometry(SSCFUnifiedSystem):
    VERSION="geometry-v1"
    def __init__(self,*args,lr=0.004,decay=0.9995,max_delta=0.5,**kwargs):
        super().__init__(*args,**kwargs); self.lr=float(lr); self.decay=float(decay)
        self.max_delta=float(max_delta); self.reset_geometry()
    def reset_geometry(self):
        self._w=None; self._g=None
    def _interaction_features(self,experts):
        z=np.asarray(experts,np.float32); p=1/(1+np.exp(-np.clip(z,-12,12)))
        feats=[np.ones(z.shape[1],np.float32)]
        for i in range(z.shape[0]):
            feats.extend([np.tanh(z[i]),p[i]-.5])
            for j in range(i):
                feats.extend([np.tanh(z[i]-z[j]),np.tanh(z[i])*np.tanh(z[j])])
        return np.stack(feats,axis=1).astype(np.float32)
    def predict_bits(self,X,y,zbase,rawn=None,mask=None,ex=None,rss=None,
                     wiki_bits=None,use_wiki_expert=True):
        Xf=self._feature_matrix(X,rawn); yy=np.asarray(y,np.float32).reshape(-1)
        base=np.asarray(super().predict_bits(X,yy,zbase,rawn=rawn,mask=mask,ex=ex,rss=rss,
                   wiki_bits=wiki_bits,use_wiki_expert=use_wiki_expert),np.float32)
        zstatic=np.asarray(zbase,np.float32)+Xf@self.m3_warm_w
        zonline=online_mix_adapt(Xf,yy,np.asarray(zbase,np.float32),
                 (self.mask_from_evidence(ex,rss) if ex is not None and rss is not None else np.ones(len(yy),np.float32)) if mask is None else np.asarray(mask,np.float32),
                 self.m3_warm_w,lr=self.online_lr)
        experts=[zstatic,zonline,np.asarray(zbase,np.float32)]
        if use_wiki_expert and wiki_bits is not None: experts.append(np.asarray(wiki_bits,np.float32))
        F=self._interaction_features(experts); D=F.shape[1]
        update_mask=(self.mask_from_evidence(ex,rss) if mask is None and ex is not None and rss is not None else (np.ones(len(yy),np.float32) if mask is None else np.asarray(mask,np.float32)))
        if self._w is None: self._w=np.zeros(D,np.float32); self._g=np.ones(D,np.float32)*0.1
        out=np.empty_like(base)
        for t in range(len(base)):
            delta=float(np.clip(F[t]@self._w,-self.max_delta,self.max_delta))
            out[t]=base[t]+delta
            p=1/(1+math.exp(-float(np.clip(out[t],-30,30))))
            err=float(yy[t])-p
            if update_mask[t]>0.5:
                self._g=self.decay*self._g+(1-self.decay)*(F[t]*F[t])
                self._w+=self.lr*err*F[t]/(np.sqrt(self._g)+1e-4)
        return out
