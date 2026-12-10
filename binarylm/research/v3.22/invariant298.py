"""Causal invertible relative sensory coordinates. One shared six-bank model.
Lag d transforms b[t] to b[t] XOR b[t-d], with zero prehistory. Read probabilities
are pushed back to original binary coordinates before mixing. No alignment input.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from symbiotic293 import SymbioticLattice

POLICIES={'base':(0,), 'relative1':(1,), 'relative8':(8,), 'duplicate':(0,0),
          'dual1':(0,1),'dual8':(0,8),'dual5':(0,5),'triple':(0,1,8)}

def relative(x, tail, lag):
    if lag==0:return x,torch.zeros_like(x)
    prior=torch.cat((tail,x),1)[:,tail.shape[1]-lag:tail.shape[1]-lag+x.shape[1]]
    return x^prior,prior

class InvariantLattice(nn.Module):
    def __init__(self,width=48,policy='base',window=128):
        super().__init__();self.lags=POLICIES[policy];self.shared=SymbioticLattice(width,4);self.window=window
    def forward(self,x,s=None):
        B,T=x.shape;V=len(self.lags)
        if V==1 and self.lags[0]==0:return self.shared(x,s)
        tail,prev,hist=(None,None,None) if s is None else s
        if tail is None:tail=x.new_zeros(B,8)
        z,sign=zip(*(relative(x,tail,d) for d in self.lags))
        z=torch.cat(z,0);sign=torch.stack(sign,1)
        n,prev,e,k=self.shared(z,prev)
        n=n.reshape(V,B,T,2).transpose(0,1); phase=e[1].reshape(V,B,8,T,2).transpose(0,1)
        post=e[0].reshape(V,B,8,T).transpose(0,1)
        ix=torch.arange(2,device=x.device)[None,None,None,:]^sign[...,None]
        n=n.gather(-1,ix);phase=phase.gather(-1,ix[:,:,None].expand(-1,-1,8,-1,-1))
        k=k.reshape(V,B,T,-1).transpose(0,1)
        obs=n.gather(-1,x[:,None,:,None].expand(-1,V,-1,-1)).squeeze(-1)
        if hist is None:hist=obs.new_zeros(B,V,self.window)
        joined=torch.cat((hist,obs),-1);cs=F.pad(joined.cumsum(-1),(1,0));score=cs[...,self.window:self.window+T]-cs[...,:T]
        w=score.log_softmax(1);w=torch.logaddexp(w+math.log(.99),torch.full_like(w,math.log(.01/V)))
        law=torch.logsumexp(n+w[...,None],1)
        # A fixed common storage dimension, with posterior-weighted bank addresses.
        key=F.normalize((k*w.exp()[...,None]).sum(1),dim=-1)
        allphase=(phase.flatten(1,2));allpost=(post+w[:,:,None]).flatten(1,2)
        return law,(torch.cat((tail,x),1)[:,-8:].clone(),prev,joined[:,:,-self.window:]),(allpost,allphase),key
