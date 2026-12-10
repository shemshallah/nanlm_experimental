"""Unified six-bank binary stream: causal dual directional and episodic memory."""
import numpy as np
import torch
import torch.nn.functional as F
from numba import njit
from internal292 import InternalLattice
from predictive_operators import NeuralOperator

class SymbioticLattice(InternalLattice):
    def __init__(self,width=48,rank=4,learn_keys=False):
        super().__init__(width,'base'); self.rank=rank; self.learn_keys=learn_keys
        assert 1<=rank<=width
    def forward(self,x,s=None):
        ns,last=(None,None) if s is None else s
        levels=[]
        hooks=[b.register_forward_hook(lambda m,i,o:levels.append(o[0] if self.learn_keys else o[0].detach())) for b in self.core.banks]
        try: n,ns,e=super().forward(x,ns)
        finally:
            for h in hooks:h.remove()
        B,T=x.shape; r=self.rank; device=x.device
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.learn_keys):
            # Same strictly preceding completed-group index as parent phase law.
            p=torch.arange(8,device=device)[:,None];t=torch.arange(T,device=device)[None,:]
            gi=(t-p+7)//8
            feats=[];new=[]
            for i,h in enumerate(levels):
                ix=torch.arange(r,device=device)*h.shape[-1]//r
                h=F.layer_norm(h.float(),(h.shape[-1],))[...,ix].reshape(B,8,T//8,r)
                prev=h.new_zeros(B,8,1,r) if last is None else last[i]
                cat=torch.cat((prev,h),2)
                z=cat[torch.arange(B,device=device)[:,None,None],torch.arange(8,device=device)[None,:,None],gi[None]]
                feats.append((z*e[0].exp()[...,None]).sum(1));new.append(h[:,:,-1:].clone())
            a=torch.cat(feats,-1);b=a*a.roll(r,-1)
            k=F.normalize(torch.cat((F.normalize(a,dim=-1),F.normalize(b,dim=-1),torch.ones_like(a[...,:1])*.5),-1),dim=-1)
        return n,(ns,new),e,k

@njit(cache=True)
def experience(bits,keys,neural,P,S,E,Y,post,ptr,size,clock,mode,decay):
    T,D=keys.shape;cap=len(Y);out=np.zeros((T,4),np.float32)
    for t in range(T):
        k=keys[t].astype(np.float64);p=neural[t];b=bits[t]
        if mode&1:
            a=k@S;out[t,0]=min(6.,max(-6.,4*a[0]));q=min(.995,max(.005,.5+a[1]));out[t,1]=np.log(q/(1-q))
            pk=P@k;g=pk/(decay+k@pk)
            S+=np.outer(g,np.array([b-p,b-.5])-a)
            P=(P-np.outer(g,pk))/decay;P=(P+P.T)*.5
        if mode&2 and size>0:
            prior=np.zeros(size);total=0.
            for j in range(size):
                sim=0.
                for i in range(D):sim+=E[j,i]*k[i]
                v=np.exp(10*(sim-1.));prior[j]=v;total+=v
            prior/=max(total,1e-30)
            ep=0.;tr=0.;mass=0.;newpost=np.zeros(size)
            for j in range(size):
                ep+=prior[j]*Y[j];prev=(j-1+cap)%cap
                carry=post[prev] if j!=((ptr-size)%cap) and prev<size else 0.
                newpost[j]=.25*prior[j]+.75*carry;mass+=newpost[j]
            if mass<=1e-20:newpost=prior;mass=1.
            newpost/=mass
            for j in range(size):tr+=newpost[j]*Y[j]
            ep=.02+.96*ep;tr=.02+.96*tr
            out[t,2]=np.log(ep/(1-ep));out[t,3]=np.log(tr/(1-tr))
            mass=0.
            for j in range(size):
                post[j]=newpost[j]*(.98 if Y[j]==b else .02);mass+=post[j]
            for j in range(size):post[j]/=max(mass,1e-30)
        if mode&2:
            E[ptr]=keys[t];Y[ptr]=b;post[ptr]=0.;ptr=(ptr+1)%cap;size=min(size+1,cap)
        clock+=1
    return out,P,S,ptr,size,clock

class Experience:
    def __init__(self,d,capacity=512,mode=3,decay=.9999):
        assert capacity>0
        self.P=np.eye(d,dtype=np.float64);self.S=np.zeros((d,2));self.E=np.zeros((capacity,d),np.float32);self.Y=np.zeros(capacity,np.int64);self.post=np.zeros(capacity);self.ptr=self.size=self.clock=0;self.mode=mode;self.decay=decay
    def run(self,b,k,n):
        o,self.P,self.S,self.ptr,self.size,self.clock=experience(np.asarray(b,np.int64),np.ascontiguousarray(k,np.float32),np.asarray(n,np.float64),self.P,self.S,self.E,self.Y,self.post,self.ptr,self.size,self.clock,self.mode,self.decay)
        return o
    def bytes(self):return sum(a.nbytes for a in (self.P,self.S,self.E,self.Y,self.post))

class Fusion:
    def __init__(self,mode='full',capacity=512):self.mode=mode;self.capacity=capacity;self.ex=None;self.mix=None;self.rawtail=None
    def forward(self,n,b,c,k):
        l=(n[...,1]-n[...,0]).clamp(-8,8);bb=b.detach().cpu().numpy();cc=c.detach().cpu().numpy();ll=l.detach().cpu().numpy()
        if self.mode!='base':
            kk=k.detach().cpu().numpy().copy()
            if self.mode in ('hybrid','raw'):
                if self.rawtail is None:self.rawtail=np.zeros((len(bb),32),np.int64)
                joined=np.concatenate((self.rawtail,bb),axis=1)
                raw=np.lib.stride_tricks.sliding_window_view(joined,32,axis=1)[:,:bb.shape[1],:].astype(np.float32)*2-1
                self.rawtail=joined[:,-32:].copy()
                raw*=np.exp(-np.arange(31,-1,-1,dtype=np.float32)/12.)
                raw/=np.maximum(np.linalg.norm(raw,axis=-1,keepdims=True),1e-6)
                if self.mode=='raw':kk=np.concatenate((kk*0,raw),axis=-1)
                else:kk=np.concatenate((kk*.5,raw*np.sqrt(.75)),axis=-1)
            if self.ex is None:self.ex=[Experience(kk.shape[-1],self.capacity,1 if self.mode=='directional' else 2 if self.mode=='episodic' else 3) for _ in bb]
            if self.mode=='shuffled':
                for i,x in enumerate(kk):
                    t=np.arange(self.ex[i].clock,self.ex[i].clock+len(x))[:,None];j=np.arange(x.shape[-1])[None,:];x*=1-2*(((t*1103515245+j*12345+(t+17)*(j+7)**2)>>7)&1).astype(np.float32)
            a=np.stack([e.run(v,x,1/(1+np.exp(-z))) for e,v,x,z in zip(self.ex,bb,kk,ll)])
            if self.mode=='directional':a=a[...,:2]
            elif self.mode=='episodic':a=a[...,2:]
            a=np.clip(a,-6,6);cnew=np.stack((np.expm1(np.maximum(-a,0)),np.expm1(np.maximum(a,0))),-1);cc=np.concatenate((cc,cnew),-2)
        if self.mix is None:self.mix=[NeuralOperator(cc.shape[-2]) for _ in bb]
        a=torch.as_tensor(np.stack([op.run(v,f,z) for op,v,f,z in zip(self.mix,bb,cc,ll)]),device=n.device)
        z=(a[...,0]+a[...,1]*l).clamp(-16,16)
        return torch.stack((F.logsigmoid(-z),F.logsigmoid(z)),-1)
