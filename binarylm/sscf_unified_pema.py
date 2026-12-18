"""PEMA candidate for SSCF. Experimental sidecar; incumbent sscf_unified.py is untouched.

Causal contract: emit z_t before reading y_t; only then score/reconsolidate memory.
The event store is bounded, utility-weighted, and uses predictive surprise to decide writes.
"""
from __future__ import annotations
import math
import numpy as np
from sscf_unified import SSCFUnifiedSystem, bpb

class SSCFUnifiedPEMA(SSCFUnifiedSystem):
    VERSION = "pema-v1"
    def __init__(self, *args, capacity=192, write_surprise=0.65, temperature=0.18,
                 gain=0.10, utility_decay=0.997, max_correction=0.75, **kwargs):
        super().__init__(*args, **kwargs)
        self.capacity=int(capacity); self.write_surprise=float(write_surprise)
        self.temperature=float(temperature); self.gain=float(gain)
        self.utility_decay=float(utility_decay); self.max_correction=float(max_correction)
        self.reset_pema()

    def reset_pema(self):
        self._keys=np.zeros((0, self.m3_warm_w.size+1), np.float32)
        self._residual=np.zeros(0,np.float32)
        self._utility=np.zeros(0,np.float32)
        self._age=np.zeros(0,np.int64)
        self._tick=0

    def predict_bits(self, X, y, zbase, rawn=None, mask=None, ex=None, rss=None,
                     wiki_bits=None, use_wiki_expert=True):
        Xf=self._feature_matrix(X,rawn)
        y=np.asarray(y,np.float32).reshape(-1)
        base=np.asarray(super().predict_bits(X,y,zbase,rawn=rawn,mask=mask,ex=ex,rss=rss,
                    wiki_bits=wiki_bits,use_wiki_expert=use_wiki_expert),np.float32)
        if len(base)!=len(y): raise ValueError("PEMA sequence length mismatch")
        if mask is None:
            mask=self.mask_from_evidence(ex,rss) if ex is not None and rss is not None else np.ones(len(y),np.float32)
        mask=np.asarray(mask,np.float32)
        out=np.empty_like(base)
        # This loop is intentionally prequential. Current target is never used to form current output.
        for t,(x,z,yt) in enumerate(zip(Xf,base,y)):
            # Context key includes calibrated features and the incumbent logit.
            ctx=np.concatenate((x,np.asarray([np.tanh(float(z))],np.float32)))
            key=ctx/(float(np.linalg.norm(ctx))+1e-6)
            correction=0.0; weights=None; sim=None
            if len(self._keys) and mask[t]>0.5:
                sim=self._keys @ key
                age=np.maximum(0,self._tick-self._age)
                logits=((sim-1.0)/max(self.temperature,1e-4)
                        +np.log(np.maximum(self._utility,1e-4))-0.03*np.log1p(age))
                logits-=float(np.max(logits))
                weights=np.exp(np.clip(logits,-30,0)); weights/=float(weights.sum()+1e-9)
                relevance=float(np.clip((float(np.max(sim))-0.15)/0.55,0.0,1.0))
                correction=float(relevance*(weights @ self._residual))
                correction=float(np.clip(self.gain*correction,-self.max_correction,self.max_correction))
            out[t]=float(np.clip(z+correction,-12,12))
            p=1.0/(1.0+math.exp(-float(np.clip(out[t],-30,30))))
            py=p if yt>0.5 else 1-p
            surprise=-math.log2(max(py,1e-8))
            # Delayed utility credit: compare corrected vs uncorrected loss after observing target.
            p0=1.0/(1.0+math.exp(-float(np.clip(z,-30,30))))
            l0=-math.log(max(p0 if yt>0.5 else 1-p0,1e-8))
            l1=-math.log(max(py,1e-8))
            if len(self._utility):
                self._utility*=self.utility_decay
                if weights is not None:
                    # Credit or penalize the retrieved neighborhood, weighted by actual use.
                    self._utility=np.clip(self._utility+0.04*(l0-l1)*weights,0.02,4.0)
            if mask[t]>0.5 and surprise>=self.write_surprise:
                residual=float(np.clip((yt-p)/(p*(1.0-p)+0.05),-4.0,4.0))
                if abs(residual)>0.04:
                    self._keys=np.concatenate((self._keys,key[None]),axis=0)[-self.capacity:]
                    self._residual=np.concatenate((self._residual,np.asarray([residual],np.float32)))[-self.capacity:]
                    self._utility=np.concatenate((self._utility,np.asarray([max(0.05,l0-l1+0.2)],np.float32)))[-self.capacity:]
                    self._age=np.concatenate((self._age,np.asarray([self._tick],np.int64)))[-self.capacity:]
            self._tick+=1
        return out

    def score_segment(self,*args,**kwargs):
        result=super().score_segment(*args,**kwargs)
        return result
