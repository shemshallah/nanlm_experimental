"""Causal phase-lattice over raw MSB-first bits. Eight hypothesized alignment phases;
no true boundary input except in the explicitly supervised oracle control.
Each phase uses the same six-bank tied corrective model. Chunk size multiple of 8.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from model import Model, detach

def codes(w):
    return (w.long() * (2**torch.arange(7,-1,-1,device=w.device))).sum(-1)

def tree(logits):
    # All conditional binary distributions of a 256-class categorical law.
    levels=[]
    for d in range(8):
        a=logits.reshape(*logits.shape[:-1],2**d,2,2**(7-d)).logsumexp(-1)
        levels.append(F.log_softmax(a,-1))
    return torch.cat(levels,-2)

class BitLattice(nn.Module):
    def __init__(self,width=48,mode='lattice',window=128):
        super().__init__();self.core=Model(width,'tied');self.mode=mode;self.window=window
    def forward(self,x,s=None,oracle=None):
        B,T=x.shape;assert T%8==0;dev=x.device
        tail,bs,last,hist=(None,None,None,None) if s is None else s
        if tail is None:tail=x.new_zeros(B,8)
        w=torch.cat((tail,x),1).unfold(1,8,1)
        past=codes(w[:,:T]); nexttail=x[:,-8:]
        if self.mode=='rolling':
            z,bs=self.core(past,bs);lp=F.log_softmax(z.reshape(B,T,2,128).logsumexp(-1),-1)
            return lp,(nexttail,bs,None,None),None
        # Eight interleaved complete groups, all derived from raw observations.
        groups=codes(w[:,1:]).reshape(B,T//8,8).transpose(1,2)
        z,bs=self.core(groups.reshape(B*8,T//8),bs);z=z.reshape(B,8,T//8,256).float()
        if last is None:last=z.new_zeros(B,8,1,256)
        table=tree(torch.cat((last,z),2))
        p=torch.arange(8,device=dev)[:,None]; t=torch.arange(T,device=dev)[None,:]
        dep=(t-p-1)%8;gi=(t-p+7)//8
        ni=(2**dep-1)[None]+(past[:,None,:] & ((2**dep-1)[None]))
        phase_lp=table[torch.arange(B,device=dev)[:,None,None],torch.arange(8,device=dev)[None,:,None],gi[None],ni]
        observed=phase_lp.gather(-1,x[:,None,:,None].expand(-1,8,-1,-1)).squeeze(-1)
        if hist is None:hist=observed.new_zeros(B,8,self.window)
        joined=torch.cat((hist,observed),-1);cs=F.pad(joined.cumsum(-1),(1,0))
        # Only preceding bits participate in phase competition.
        score=cs[...,self.window:self.window+T]-cs[...,:T]
        post=F.log_softmax(score,1)
        if self.mode=='uniform':post=torch.full_like(post,-math.log(8))
        elif self.mode=='oracle':
            assert oracle is not None
            post=torch.full_like(post,-torch.inf).scatter(1,oracle[:,None,None].expand(-1,1,T),0.)
        elif self.mode in ('lattice','lattice_aux'):
            # Bounded restart mass, so no phase is irrevocably lost.
            post=torch.logaddexp(post+math.log(.99),torch.full_like(post,math.log(.01/8)))
        lp=torch.logsumexp(phase_lp+post[...,None],1)
        return lp,(nexttail,bs,z[:,:,-1:],joined[:,:,-self.window:]),(post,phase_lp)
