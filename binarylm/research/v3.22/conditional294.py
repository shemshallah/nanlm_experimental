"""Context-conditioned residual probability operator; read before update."""
import numpy as np
from numba import njit
import torch
import torch.nn.functional as F
from symbiotic293 import Fusion
@njit(cache=True)
def run(bits,base,neural,keys,w,acc,support,hist,clock,mode,rate):
    out=np.zeros((len(bits),3),np.float32)
    for t,b in enumerate(bits):
        z=base[t];n=neural[t]
        f=np.array([1.,max(-8.,min(8.,z)),max(-8.,min(8.,n)),z-n])
        if mode==0:j=0
        elif mode==1:j=1+(hist&15)
        elif mode==2:
            j=1
            for h in range(4):j+=int(keys[t,h]>0.)<<h
        else:j=1+(((clock*1103515245+12345)>>12)&15)
        # Global + context-specific correction. Sparse contexts shrink to global.
        gate=support[j]/(support[j]+16.) if j>0 else 0.
        u=w[0]+gate*w[j]
        a=u[0];g=1.+u[1]+u[3];h=u[2]-u[3]
        # use unclipped base and neural supplied clipped by wrapper
        out[t,0]=a;out[t,1]=g;out[t,2]=h
        p=1./(1.+np.exp(-max(-16.,min(16.,a+g*f[1]+h*f[2]))))
        for i in range(4):
            grad=(b-p)*f[i];acc[0,i]=.999*acc[0,i]+grad*grad;w[0,i]=max(-2.,min(2.,w[0,i]+rate*grad/np.sqrt(1.+acc[0,i])))
            if j>0:
                acc[j,i]=.999*acc[j,i]+grad*grad;w[j,i]=max(-2.,min(2.,w[j,i]+rate*grad/np.sqrt(1.+acc[j,i])))
        support[j]+=1.;hist=((hist<<1)|b)&15;clock+=1
    return out,hist,clock
class Conditional(Fusion):
    def __init__(self,legacy='base',capacity=512,mode=0,rate=.025):
        super().__init__(legacy,capacity);self.kind=mode;self.rate=rate;self.regions=None
    def forward(self,n,b,c,k,extra=None):
        base=super().forward(n,b,c,k);z=(base[...,1]-base[...,0]).clamp(-8,8);neural=(n[...,1]-n[...,0]).clamp(-8,8)
        if self.regions is None:self.regions=[(np.zeros((17,4)),np.zeros((17,4)),np.zeros(17),0,0) for _ in b]
        rows=[]
        for i,(v,a,q,r) in enumerate(zip(b.detach().cpu().numpy(),z.detach().cpu().numpy(),neural.detach().cpu().numpy(),k.detach().cpu().numpy())):
            w,ac,s,h,t=self.regions[i];o,h,t=run(v,a,q,r,w,ac,s,h,t,self.kind,self.rate);self.regions[i]=(w,ac,s,h,t);rows.append(o)
        o=torch.tensor(np.stack(rows),device=n.device);l=(o[...,0]+o[...,1]*z+o[...,2]*neural).clamp(-16,16)
        return torch.stack((F.logsigmoid(-l),F.logsigmoid(l)),-1)
