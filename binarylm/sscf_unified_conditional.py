"""Conditional Bayesian routing candidate.

Uses online expert reliability and context-conditioned disagreement to modulate the
incumbent's expert prior. All reliability updates occur after each emitted prediction.
"""
from __future__ import annotations
import math
import numpy as np
from sscf_unified import SSCFUnifiedSystem, online_mix_adapt, bayes_multiscale_predict

class SSCFUnifiedConditional(SSCFUnifiedSystem):
    VERSION="conditional-router-v1"
    def __init__(self,*args,lr=0.015,prior_temp=0.35,max_logit_shift=1.0,**kwargs):
        super().__init__(*args,**kwargs); self.lr=float(lr); self.prior_temp=float(prior_temp)
        self.max_logit_shift=float(max_logit_shift); self.reset_conditional()
    def reset_conditional(self):
        self._reliability=None; self._context_bias=None
    def predict_bits(self,X,y,zbase,rawn=None,mask=None,ex=None,rss=None,
                     wiki_bits=None,use_wiki_expert=True):
        Xf=self._feature_matrix(X,rawn); yy=np.asarray(y,np.float32).reshape(-1)
        zb=np.asarray(zbase,np.float32)
        base=np.asarray(super().predict_bits(X,yy,zb,rawn=rawn,mask=mask,ex=ex,rss=rss,
                   wiki_bits=wiki_bits,use_wiki_expert=use_wiki_expert),np.float32)
        zstatic=zb+Xf@self.m3_warm_w
        m=self.mask_from_evidence(ex,rss) if mask is None and ex is not None and rss is not None else (
             np.ones(len(yy),np.float32) if mask is None else np.asarray(mask,np.float32))
        zonline=online_mix_adapt(Xf,yy,zb,m,self.m3_warm_w,lr=self.online_lr)
        experts=[zstatic,zonline,zb]
        if use_wiki_expert and wiki_bits is not None: experts.append(np.asarray(wiki_bits,np.float32))
        Z=np.stack(experts); E,T=Z.shape
        if self._reliability is None: self._reliability=np.zeros((E,3),np.float32)
        out=np.empty_like(base)
        # Keep a separate causal expert log-weight process, with reliability conditioned on recent error.
        lw=np.asarray(self.priors[:E],np.float64)*math.log(2.0)
        if len(lw)!=E: lw=np.zeros(E,np.float64)
        lw-=np.max(lw)
        for t in range(T):
            p=1/(1+np.exp(-np.clip(Z[:,t],-20,20)))
            # Expert disagreement determines how strongly reliability should matter.
            disagreement=float(np.std(p))
            # Three learned disagreement regimes: experts agree, moderately diverge, strongly diverge.
            regime=min(2,int(disagreement*6.0))
            adjust=np.clip(self._reliability[:,regime],-self.max_logit_shift,self.max_logit_shift)
            ww=np.exp(np.clip(lw+adjust/max(self.prior_temp,1e-4),-20,20)); ww/=ww.sum()
            pm=float(np.clip(ww@p,1e-7,1-1e-7))
            out[t]=float(base[t]+np.clip(math.log(pm/(1-pm))-float(base[t]),-self.max_logit_shift,self.max_logit_shift))
            yt=float(yy[t]); losses=np.where(yt>.5,-np.log(np.maximum(p,1e-7)),-np.log(np.maximum(1-p,1e-7)))
            # Update only the regime observed at t, after emitting the prediction.
            self._reliability[:,regime]=(1-self.lr)*self._reliability[:,regime]+self.lr*(float(np.mean(losses))-losses)
        return out
