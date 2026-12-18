"""Endogenous Temporal Segmentation sidecar for SSCF.

Causal variable-duration regime state. Hazard at t uses only current covariates and
statistics from targets <= t-1. The current bit updates segment state only after prediction.
"""
from __future__ import annotations
import math
import numpy as np
from sscf_unified import SSCFUnifiedSystem

class SSCFUnifiedETS(SSCFUnifiedSystem):
    VERSION="ets-v1"
    def __init__(self,*args,min_duration=8,max_duration=2048,hazard_gain=1.4,
                 surprise_gain=0.8,drift_gain=0.7,adapt_lr=0.006,
                 segment_decay=0.25,max_bias=0.8,**kwargs):
        super().__init__(*args,**kwargs)
        self.min_duration=int(min_duration); self.max_duration=int(max_duration)
        self.hazard_gain=float(hazard_gain); self.surprise_gain=float(surprise_gain)
        self.drift_gain=float(drift_gain); self.adapt_lr=float(adapt_lr)
        self.segment_decay=float(segment_decay); self.max_bias=float(max_bias)
        self.reset_ets()
    def reset_ets(self):
        self._duration=0; self._bias=0.0; self._surprise_ema=0.0; self._last_surprise=0.5
        self._surprise_var=0.05; self._prev_key=None; self._tick=0; self._hazard_mass=0.0
        self._segment_w=None; self._segment_g=None
    @staticmethod
    def _sigmoid(x):
        return 1.0/(1.0+math.exp(-float(np.clip(x,-20,20))))
    def predict_bits(self,X,y,zbase,rawn=None,mask=None,ex=None,rss=None,
                     wiki_bits=None,use_wiki_expert=True):
        Xf=self._feature_matrix(X,rawn); y=np.asarray(y,np.float32).reshape(-1)
        base=np.asarray(super().predict_bits(X,y,zbase,rawn=rawn,mask=mask,ex=ex,rss=rss,
                    wiki_bits=wiki_bits,use_wiki_expert=use_wiki_expert),np.float32)
        if mask is None:
            mask=self.mask_from_evidence(ex,rss) if ex is not None and rss is not None else np.ones(len(y),np.float32)
        mask=np.asarray(mask,np.float32); out=np.empty_like(base)
        for t,(x,z,yt) in enumerate(zip(Xf,base,y)):
            key=x/(float(np.linalg.norm(x))+1e-6)
            drift=0.0 if self._prev_key is None else max(0.0,1.0-float(key@self._prev_key))
            # Surprise statistic is lagged: no access to y[t] until after z[t] is emitted.
            std=math.sqrt(max(self._surprise_var,1e-4))
            surprise_z=(self._last_surprise-self._surprise_ema)/std
            hazard=self._sigmoid(-3.2+self.hazard_gain*(self._duration>=self.min_duration)+
                                 self.surprise_gain*surprise_z+self.drift_gain*drift)
            hazard=max(0.0,min(0.95,hazard))
            if self._duration>=self.max_duration: hazard=1.0
            self._hazard_mass += hazard
            if self._duration>=self.min_duration and self._hazard_mass>=1.0:
                self._hazard_mass -= 1.0
                self._bias*=self.segment_decay
                if self._segment_w is not None:
                    self._segment_w*=self.segment_decay
                    self._segment_g.fill(0.1)
                self._duration=0
            if self._segment_w is None:
                self._segment_w=np.zeros_like(key); self._segment_g=np.ones_like(key)*0.1
            local=float(np.clip(self._segment_w@key,-self.max_bias,self.max_bias))
            out[t]=float(np.clip(z+self._bias+local,-12,12))
            p=1.0/(1.0+math.exp(-float(np.clip(out[t],-30,30))))
            py=p if yt>0.5 else 1-p
            surprise=-math.log2(max(py,1e-8))
            if mask[t]>0.5:
                err=float(yt)-p
                self._bias=float(np.clip(self._bias+self.adapt_lr*err,-self.max_bias,self.max_bias))
                self._segment_g+=key*key
                self._segment_w+=self.adapt_lr*err*key/np.sqrt(self._segment_g)
                self._segment_w=np.clip(self._segment_w,-self.max_bias,self.max_bias)
            delta=surprise-self._surprise_ema
            self._surprise_ema=0.97*self._surprise_ema+0.03*surprise
            self._surprise_var=0.97*self._surprise_var+0.03*delta*delta
            self._last_surprise=surprise
            self._prev_key=key.copy(); self._duration+=1; self._tick+=1
        return out
