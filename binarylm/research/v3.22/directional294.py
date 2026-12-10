"""Differentiable dual-target directional memory and signed mixer.
The complete block is evaluated with a lower-triangular solve. Strictly past
reads; learned addresses can receive gradients from memory-assisted prediction.
"""
import torch, numpy as np
import torch.nn.functional as F
from numba import njit
from symbiotic293 import Experience

class Delta:
    def __init__(self,decay=.999,beta=.5):self.decay=decay;self.beta=beta;self.S=None
    def run(self,k,b,n):
        B,T,D=k.shape;S=k.new_zeros(B,D,2) if self.S is None else self.S
        p=(torch.arange(1,T+1,device=k.device,dtype=k.dtype)*np.log(self.decay)).exp()
        diff=torch.arange(T,device=k.device)[:,None]-torch.arange(T,device=k.device)[None,:]
        w=(diff.clamp_min(0)*np.log(self.decay)).exp();gram=(k@k.transpose(-1,-2))*w
        prior=(k@S)*p[None,:,None]
        target=torch.stack((b.float()-n[...,1].exp().detach(),b.float()-.5),-1)
        A=torch.eye(T,device=k.device,dtype=k.dtype)+self.beta*gram.tril(-1)
        err=torch.linalg.solve_triangular(A,self.beta*(target-prior),upper=False,unitriangular=True)
        v=prior+gram.tril(-1)@err
        self.S=(S*p[-1]+k.transpose(-1,-2)@(err*w[-1,:,None])).detach()
        return torch.stack(((4*v[...,0]).clamp(-6,6),torch.logit((.5+v[...,1]).clamp(.005,.995))),-1)

@njit(cache=True)
def mix(bits,features,w,acc,rate):
    out=np.empty(len(bits),np.float32);coef=np.empty((len(bits),len(w)-1),np.float32)
    for t,b in enumerate(bits):
        f=features[t].astype(np.float64);l=w[0]+w[1:]@f;out[t]=l;coef[t]=w[1:];p=1./(1.+np.exp(-min(16.,max(-16.,l))))
        for j in range(len(w)):
            g=(b-p)*(1. if j==0 else f[j-1]);acc[j]=.999*acc[j]+g*g;w[j]=min(4.,max(-4.,w[j]+rate*g/np.sqrt(1.+acc[j])))
        w[-1]=min(2.,max(0.,w[-1]))
    return out,coef
class Directional:
    def __init__(self,capacity=512,episodic=False,decay=.999):self.delta=Delta(decay);self.capacity=capacity;self.episodic=episodic;self.ex=None;self.weights=None
    def forward(self,n,b,c,k,extra=None):
        a=self.delta.run(k,b,n);z=(n[...,1]-n[...,0]).clamp(-8,8);f=((c[...,1]+1).log()-(c[...,0]+1).log()).clamp(-6,6)
        parts=[f,a]
        if self.episodic:
            if self.ex is None:self.ex=[Experience(k.shape[-1],self.capacity,2) for _ in b]
            ep=np.stack([e.run(v,x,p)[:,2:] for e,v,x,p in zip(self.ex,b.detach().cpu().numpy(),k.detach().cpu().numpy(),n[...,1].detach().exp().cpu().numpy())]);parts.append(torch.as_tensor(ep,device=k.device).clamp(-6,6))
        parts.append(z[...,None]);features=torch.cat(parts,-1);bb=b.detach().cpu().numpy();ff=features.detach().cpu().numpy();N=features.shape[-1]
        if self.weights is None:
            self.weights=[(np.r_[np.zeros(N),1.],np.zeros(N+1)) for _ in b]
        rows=[mix(v,f,w,acc,.1) for v,f,(w,acc) in zip(bb,ff,self.weights)]
        val=torch.as_tensor(np.stack([r[0] for r in rows]),device=n.device);coef=torch.as_tensor(np.stack([r[1] for r in rows]),device=n.device)
        # Numerically exact pre-observation logits; differentiable with frozen causal coefficients.
        l=(val+(coef*(features-features.detach())).sum(-1)).clamp(-16,16)
        return torch.stack((F.logsigmoid(-l),F.logsigmoid(l)),-1)
