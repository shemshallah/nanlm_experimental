"""Stable input-dependent mixing of two complex temporal modes.
Each transition is an orthogonal rotation times a damped rotation. Spectral norm <= max radius.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from resonance309 import Resonant, ModeBank, MODES as PARENT
from algebra306 import solve
NEW=('couple_zero','couple_fixed','couple_context','couple_scrambled','couple_learned','couple_adaptive','couple_adaptive_zero','couple_deep','damp_context','damp_inverse','damp_learned','phase_context','mode_weight')
MODES=(*PARENT,*NEW)

def affine_scan(a,b,prev=None):
    # a [B,H,T,4,4], b [B,H,T,4,D]. Inclusive associative scan.
    if prev is not None:
        b=torch.cat((b[:,:,:1]+a[:,:,:1]@prev[:,:,None],b[:,:,1:]),2)
    stride=1
    while stride<a.shape[2]:
        ar=a[:,:,stride:]; br=b[:,:,stride:]
        b=torch.cat((b[:,:,:stride],br+ar@b[:,:,:-stride]),2)
        a=torch.cat((a[:,:,:stride],ar@a[:,:,:-stride]),2)
        stride*=2
    return b

def transition(radius,angle,theta):
    # State order [real0, imag0, real1, imag1].
    c=radius*angle.cos(); s=radius*angle.sin(); c0,c1=c.unbind(-1);s0,s1=s.unbind(-1);z=torch.zeros_like(c0)
    base=torch.stack((c0,-s0,z,z,s0,c0,z,z,z,z,c1,-s1,z,z,s1,c1),-1).reshape(*c0.shape,4,4)
    if radius.ndim==2:base=base[None,:,None]
    co=theta.cos();si=theta.sin();o=torch.zeros_like(co)
    rot=torch.stack((co,o,-si,o,o,co,o,-si,si,o,co,o,o,si,o,co),-1).reshape(*theta.shape,4,4)
    return rot@base

class CoupledBank(ModeBank):
    def __init__(self,old,policy):
        super().__init__(old,'resonance_local');self.coupling=policy
        if policy in ('couple_learned','couple_adaptive','couple_adaptive_zero'):
            self.bias=nn.Parameter(torch.full((4,),0. if policy=='couple_adaptive_zero' else .2))
        if policy in ('couple_adaptive','couple_adaptive_zero'):
            self.gate=nn.Parameter(torch.zeros(4,self.address//4))
        if policy=='damp_learned':self.damp_gate=nn.Parameter(torch.zeros(4,self.address//4))
        if policy=='mode_weight':self.mix=nn.Parameter(torch.zeros(4,3))
    def forward(self,x,s,mode='corrective'):
        B,T,D=x.shape; H=4; A=self.address//4; K=D//4
        h=self.norm(x);k,v=self.qkv(h).split((self.address,D),-1)
        q=F.normalize(k.reshape(B,T,H,A).transpose(1,2).float(),dim=-1);v=v.reshape(B,T,H,K).transpose(1,2).float()
        pk,rawprev,m,prev=(None,)*4 if s is None else s
        radius=.999*self.radius_raw.float().sigmoid();angle=math.pi*self.phase_raw.float().tanh()
        theta=q.new_zeros(B,H,T)
        if self.coupling=='couple_fixed':theta=theta+.2
        if self.coupling in ('couple_context','couple_scrambled'):
            src=q if self.coupling=='couple_context' else q.roll(1,1)
            theta=.5*(src.mean(-1)*math.sqrt(A)).tanh()
        if hasattr(self,'bias'):theta=theta+self.bias[None,:,None]
        if hasattr(self,'gate'):theta=theta+(q*self.gate[None,:,None,:]).sum(-1)
        if hasattr(self,'bias'):theta=.8*theta.tanh()
        if self.coupling in ('damp_context','damp_inverse','damp_learned','phase_context'):
            prior=torch.cat((torch.zeros_like(q[:,:,:1]) if rawprev is None else rawprev,q[:,:,:-1]),2)
            similarity=(q*prior).sum(-1)
            if self.coupling=='damp_learned':mod=(q*self.damp_gate[None,:,None]).sum(-1).tanh()
            else:mod=similarity*(-1 if self.coupling=='damp_inverse' else 1)
            radius=radius[None,:,None,:].expand(B,H,T,2)
            angle=angle[None,:,None,:].expand(B,H,T,2)
            if self.coupling=='phase_context':angle=angle*(1+.5*mod[...,None])
            else:radius=.999*torch.sigmoid(torch.logit(radius/.999)+mod[...,None]*1.5)
        a=transition(radius,angle,theta)
        u=q[:,:,:,None,:]*(1-radius[...,None] if radius.ndim==4 else (1-radius)[None,:,None,:,None])
        u=torch.stack((u,torch.zeros_like(u)),dim=-2).flatten(-3,-2)
        z=affine_scan(a,u,prev)
        real=z[:,:,:,::2,:];norm=F.normalize(real,dim=-1)
        if self.coupling=='mode_weight':
            w=self.mix.softmax(-1)[None,:,None,:,None];coord=F.normalize((torch.cat((norm,q[:,:,:,None,:]),-2)*w).sum(-2),dim=-1)
        else:coord=F.normalize(norm.mean(-2)+q,dim=-1)
        wk=torch.cat((torch.zeros_like(coord[:,:,:1]) if pk is None else pk,coord[:,:,:-1]),2)
        valid=(wk.square().sum(-1,keepdim=True)>0).float();read,_,m=solve(wk,v,m,valid,beta=1.)
        y=x+torch.sigmoid(self.g(h))*self.o(read(coord).transpose(1,2).reshape(B,T,D).to(x.dtype))
        return y+self.ff(y),(coord[:,:,-1:],q[:,:,-1:],m,z[:,:,-1].clone())

class Interacting(Resonant):
    def __init__(self,width=64,mode='resonance_local',rank=4,window=128):
        super().__init__(width,'resonance_local' if mode in NEW else mode,rank,window)
        if mode in NEW:
            self.core.banks=nn.ModuleList(CoupledBank(b,'couple_context' if mode=='couple_deep' else mode) if mode!='couple_deep' or i>=4 else b for i,b in enumerate(self.core.banks))
