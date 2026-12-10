"""Reversible higher-order and adaptive innovation coordinates.
The sign is a function of STRICTLY previous raw observations, not the target.
Adaptive signs use a causal context learner on transitions, with a neutral tie.
No learned parameters or additional six-bank sweeps.
"""
import numpy as np
import torch
from torch import nn
from numba import njit
from symbiotic293 import SymbioticLattice
from invariant298 import InvariantLattice

MODES=('relative1','second','third','nonlinear','innovation4','innovation8','innovation8wrong','innovation16')

@njit(cache=True)
def innovation(bits,counts,code,prev,depth,wrong):
    B,T=bits.shape; out=np.empty_like(bits); sign=np.empty_like(bits);mask=(1<<depth)-1
    for b in range(B):
        for t in range(T):
            c=code[b]; r=(c^mask) if wrong else c
            # Tie -> predict no transition. State contains only prior transitions.
            guess=int(counts[b,r,1]>counts[b,r,0]);s=prev[b]^guess
            sign[b,t]=s;out[b,t]=bits[b,t]^s
            z=bits[b,t]^prev[b];counts[b,c,z]+=1
            code[b]=((c<<1)|z)&mask;prev[b]=bits[b,t]
    return out,sign,counts,code,prev


def fixed(x,tail,mode):
    p=torch.cat((tail,x),1);T=x.shape[1]; d=lambda i:p[:,tail.shape[1]-i:tail.shape[1]-i+T]
    if mode=='second':s=d(2)
    elif mode=='third':s=d(1)^d(2)^d(3)
    elif mode=='nonlinear':s=d(1)^((d(2)^d(3))&(d(4)^d(5)))
    else:s=d(1)
    return x^s,s, p[:,-8:].clone()

class RelationalLattice(nn.Module):
    def __init__(self,width=48,mode='relative1'):
        super().__init__();assert mode in MODES;self.mode=mode
        self.shared=SymbioticLattice(width,4)
    def forward(self,x,s=None):
        prev,enc=(None,None) if s is None else s
        B,T=x.shape
        if self.mode.startswith('innovation'):
            depth=int(self.mode.removeprefix('innovation').removesuffix('wrong'))
            if enc is None:enc=(torch.zeros(B,1<<depth,2,dtype=torch.int64),torch.zeros(B,dtype=torch.int64),torch.zeros(B,dtype=torch.int64))
            z,sign,*new=innovation(x.detach().cpu().numpy(),*(v.cpu().numpy().copy() for v in enc),depth,self.mode.endswith('wrong'))
            z=torch.from_numpy(z).to(x.device);sign=torch.from_numpy(sign).to(x.device);enc=tuple(torch.from_numpy(v) for v in new)
        else:
            if enc is None:enc=x.new_zeros(B,8)
            z,sign,enc=fixed(x,enc,self.mode)
        n,prev,e,k=self.shared(z,prev)
        ix=torch.arange(2,device=x.device)[None,None,:]^sign[...,None]
        return n.gather(-1,ix),(prev,enc),(e[0],e[1].gather(-1,ix[:,None].expand(-1,8,-1,-1))),k
