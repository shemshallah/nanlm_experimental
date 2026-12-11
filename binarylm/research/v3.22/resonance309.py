"""Stable causal temporal modes. Parallel affine scan; no explicit key history."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from compress308 import Compressed, MODES as PARENT
from algebra306 import solve
NEW=('ema_fast','ema_slow','ema_multi','resonance_fixed','resonance_learned','ema_learned','resonance_local','ema_multi_half','ema_local','ema_slow_local')
MODES=(*PARENT,*NEW)

def scan(u,prev,radius,angle):
    # u [B,H,M,T,D]; real input. Complex modes represented as two real states.
    # Radius/angle [H,M], stable constant per mode. Injection (1-radius).
    T=u.shape[-2];r=radius[None,:,:,None,None];a=angle[None,:,:,None,None]
    x=u*(1-r);y=torch.zeros_like(x)
    stride=1
    while stride<T:
        c=r.pow(stride)*torch.cos(a*stride);s=r.pow(stride)*torch.sin(a*stride)
        px=x[...,:-stride,:];py=y[...,:-stride,:]
        x,y=(torch.cat((x[...,:stride,:],x[...,stride:,:]+c*px-s*py),-2),torch.cat((y[...,:stride,:],y[...,stride:,:]+s*px+c*py),-2))
        stride*=2
    if prev is not None:
        t=torch.arange(1,T+1,device=u.device,dtype=u.dtype)[None,None,None,:,None]
        c=r.pow(t)*torch.cos(a*t);s=r.pow(t)*torch.sin(a*t)
        p,q=prev;x,y=x+c*p-s*q,y+s*p+c*q
    return x,y

class ModeBank(nn.Module):
    def __init__(self,old,policy):
        super().__init__();self.policy=policy;self.address=old.address
        for name in ('norm','qkv','o','g','ff'):setattr(self,name,getattr(old,name))
        radius=torch.tensor([.65,.93])[None].repeat(4,1)
        if policy=='ema_fast':radius=radius[:,:1]
        if policy in ('ema_slow','ema_slow_local'):radius=radius[:,1:]
        angle=torch.zeros_like(radius)
        if 'resonance' in policy:angle[:,1]=torch.tensor([math.pi/8,math.pi/4,math.pi/2,math.pi/16])
        # Stable open interval (0,.999); bounded angular frequency.
        raw=torch.logit(radius/.999);phase=torch.atanh(angle/math.pi)
        if 'learned' in policy:
            self.radius_raw=nn.Parameter(raw)
            if 'resonance' in policy:self.phase_raw=nn.Parameter(phase)
            else:self.register_buffer('phase_raw',phase)
        else:self.register_buffer('radius_raw',raw);self.register_buffer('phase_raw',phase)
    def forward(self,x,s,mode='corrective'):
        B,T,D=x.shape;H=4;A=self.address//4;K=D//4
        h=self.norm(x);k,v=self.qkv(h).split((self.address,D),-1)
        q=F.normalize(k.reshape(B,T,H,A).transpose(1,2).float(),dim=-1);v=v.reshape(B,T,H,K).transpose(1,2).float()
        pk,_,m,prev=(None,)*4 if s is None else s
        radius=.999*self.radius_raw.float().sigmoid();angle=math.pi*self.phase_raw.float().tanh()
        real,imag=scan(q[:,:,None].expand(-1,-1,radius.shape[1],-1,-1),prev,radius,angle)
        # Average normalized modal states, preventing fastest mode dominating solely by amplitude.
        z=F.normalize(real,dim=-1).mean(2)
        if self.policy in ('resonance_local','ema_local','ema_slow_local'):z=z+q
        q=F.normalize(z,dim=-1)
        wk=torch.cat((torch.zeros_like(q[:,:,:1]) if pk is None else pk,q[:,:,:-1]),2)
        valid=(wk.square().sum(-1,keepdim=True)>0).float()
        read,_,m=getattr(self,'solve_operator',solve)(wk,v,m,valid,beta=.5 if self.policy=='ema_multi_half' else 1.)
        y=x+torch.sigmoid(self.g(h))*self.o(read(q).transpose(1,2).reshape(B,T,D).to(x.dtype))
        return y+self.ff(y),(q[:,:,-1:],None,m,(real[...,-1:,:],imag[...,-1:,:]))

class Resonant(Compressed):
    def __init__(self,width=64,mode='filter_uniform_fast',rank=4,window=128):
        super().__init__(width,'collapsed_half' if mode in NEW else mode,rank,window)
        if mode in NEW:self.core.banks=nn.ModuleList(ModeBank(b,mode) for b in self.core.banks)
