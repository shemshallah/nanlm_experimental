"""Causal complementary logistic memory. The statistical/neural mixer is trained
on its own forecast; experiential corrections fit residuals in log-odds space.
No target bit is used until all forecasts for that bit have been emitted."""
import numpy as np
import torch
import torch.nn.functional as F
from numba import njit
from symbiotic293 import Fusion
from predictive_operators import NeuralOperator

MODES=('base','full','residual','joint','direct','episodic','cascade','shuffle','orthogonal')

@njit(cache=True)
def sigmoid(x):
    return 1./(1.+np.exp(-min(16.,max(-16.,x))))

@njit(cache=True)
def correction(bits, keys, base, P, W, E, R, H, ptr, size, mode, decay, gain):
    out=np.zeros((len(bits),2),np.float32)
    for t in range(len(bits)):
        k=keys[t].astype(np.float64); z=base[t]; b=bits[t]
        # A constant-offset control is deliberately not a residual learner.
        anchor=0. if mode==2 else z
        a=min(4.,max(-4.,k@W)) if mode!=3 else 0.
        ep=0.
        if (mode>=3 or mode==1) and size:
            sim=E[:size]@k
            w=np.exp(10.*(sim-1.))
            ep=min(4.,max(-4.,np.dot(w,R[:size])/(1.+np.dot(w,H[:size]))))
        out[t,0]=gain*a;out[t,1]=gain*ep
        # Each component learns what its predecessors cannot predict.
        pd=sigmoid(anchor+a+(gain*ep if mode==1 else 0.))
        if mode!=3:
            pk=P@k;curv=max(.025,pd*(1.-pd));g=pk/(decay+curv*np.dot(k,pk))
            W+=g*(b-pd);P=(P-curv*np.outer(g,pk))/decay;P=(P+P.T)*.5
        if mode>=3 or mode==1:
            pe=sigmoid(z+gain*a)  # residual after directional correction
            E[ptr]=k;R[ptr]=b-pe;H[ptr]=max(.025,pe*(1.-pe));ptr=(ptr+1)%len(R);size=min(size+1,len(R))
    return out,P,W,ptr,size

class Complement(Fusion):
    def __init__(self,mode='base',capacity=128,gain=.5):
        super().__init__(mode,capacity);self.gain=gain;self.state=None;self.clock=0;self.cross=None
    def forward(self,n,b,c,k):
        if self.mode in ('base','full'):return super().forward(n,b,c,k)
        l=(n[...,1]-n[...,0]).clamp(-8,8);bb=b.detach().cpu().numpy();cc=c.detach().cpu().numpy();ll=l.detach().cpu().numpy();kk=k.detach().cpu().numpy().astype(np.float64)
        if self.mix is None:self.mix=[NeuralOperator(cc.shape[-2]) for _ in bb]
        a=np.stack([op.run(v,f,z) for op,v,f,z in zip(self.mix,bb,cc,ll)])
        base=(a[...,0]+a[...,1]*ll).clip(-16,16)
        if self.mode=='shuffle':
            t=np.arange(self.clock,self.clock+bb.shape[1])[:,None];j=np.arange(kk.shape[-1])[None,:];kk*=1-2*(((t*1103515245+j*12345+(t+17)*(j+7)**2)>>7)&1)
        if self.mode=='orthogonal':
            # Online regression against base logit, strict-past coefficients.
            if self.cross is None:self.cross=[(np.zeros(kk.shape[-1]),1.) for _ in bb]
            for i in range(len(bb)):
                u,v=self.cross[i]
                for t in range(bb.shape[1]):
                    x=base[i,t];raw=kk[i,t].copy();kk[i,t]-=u/v*x;kk[i,t]/=max(1e-6,np.linalg.norm(kk[i,t]));u=.999*u+x*raw;v=.999*v+x*x
                self.cross[i]=(u,v)
        d=kk.shape[-1];cap=self.capacity
        if self.state is None:self.state=[(np.eye(d)*.25,np.zeros(d),np.zeros((cap,d)),np.zeros(cap),np.zeros(cap),0,0) for _ in bb]
        o=[]
        for i,(P,W,E,R,H,ptr,size) in enumerate(self.state):
            m={'residual':0,'joint':1,'direct':2,'episodic':3,'cascade':4,'shuffle':0,'orthogonal':0}[self.mode]
            z,P,W,ptr,size=correction(bb[i],np.ascontiguousarray(kk[i]),base[i],P,W,E,R,H,ptr,size,m,.9999,self.gain)
            self.state[i]=(P,W,E,R,H,ptr,size);o.append(z)
        self.clock+=bb.shape[1]
        a=torch.as_tensor(a,device=n.device);o=torch.as_tensor(np.stack(o),device=n.device)
        z=(a[...,0]+a[...,1]*l+o.sum(-1)).clamp(-16,16)
        return torch.stack((F.logsigmoid(-z),F.logsigmoid(z)),-1)

# Joint precision geometry: explicitly account for correlated context predictors.
@njit(cache=True)
def precision_mix(bits,c,neural,w,P,mode,decay,rate):
    out=np.empty((len(bits),2),np.float32);f=np.zeros(len(w))
    for t,b in enumerate(bits):
        f[0]=1.
        for j in range(c.shape[1]):
            a,z=c[t,j];f[j+1]=min(6.,max(-6.,np.log((z+1.)/(a+1.))))
        # Scale comparable features; return coefficients in original logit units.
        f[1:-1]/=3.;f[-1]=min(8.,max(-8.,neural[t]))/3.
        if mode==2:
            for j in range(c.shape[1],1,-1):f[j]-=f[j-1]
        offset=np.dot(w[:-1],f[:-1]);out[t,0]=offset;out[t,1]=w[-1]/3.
        p=sigmoid(offset+w[-1]*f[-1]);h=max(.025,p*(1-p))
        if mode==1:
            for j in range(len(w)):
                P[j,j]/=decay+h*f[j]*f[j]*P[j,j]
                w[j]+=rate*P[j,j]*f[j]*(b-p)
        else:
            pk=P@f;g=pk/(decay+h*np.dot(f,pk));w+=rate*g*(b-p);P=(P-h*np.outer(g,pk))/decay;P=(P+P.T)*.5
        w[-1]=min(6.,max(0.,w[-1]))
    return out,w,P

class PrecisionOperator:
    def __init__(self,d,mode,rate=.5):
        self.w=np.zeros(d+2);self.w[-1]=3.;self.P=np.eye(d+2)*.25;self.mode=mode;self.rate=rate
    def run(self,b,c,n):
        a,self.w,self.P=precision_mix(np.asarray(b,np.int64),np.asarray(c,np.float32),np.asarray(n,np.float32),self.w,self.P,self.mode,.9995,self.rate);return a

MODES=MODES+('precision','precision_diag','precision_diff','precision_full')
class Integrated(Complement):
    def forward(self,n,b,c,k):
        if not self.mode.startswith('precision'):return super().forward(n,b,c,k)
        l=(n[...,1]-n[...,0]).clamp(-8,8);bb=b.detach().cpu().numpy();cc=c.detach().cpu().numpy();ll=l.detach().cpu().numpy()
        if self.mode=='precision_full':
            from symbiotic293 import Experience
            kk=k.detach().cpu().numpy()
            if self.ex is None:self.ex=[Experience(kk.shape[-1],self.capacity) for _ in bb]
            z=np.stack([e.run(v,x,1/(1+np.exp(-a))) for e,v,x,a in zip(self.ex,bb,kk,ll)]).clip(-6,6)
            cc=np.concatenate((cc,np.stack((np.expm1(np.maximum(-z,0)),np.expm1(np.maximum(z,0))),-1)),-2)
        if self.mix is None:self.mix=[PrecisionOperator(cc.shape[-2],1 if self.mode=='precision_diag' else 2 if self.mode=='precision_diff' else 0,self.gain) for _ in bb]
        a=torch.as_tensor(np.stack([op.run(v,f,z) for op,v,f,z in zip(self.mix,bb,cc,ll)]),device=n.device)
        z=(a[...,0]+a[...,1]*l).clamp(-16,16)
        return torch.stack((F.logsigmoid(-z),F.logsigmoid(z)),-1)

@njit(cache=True)
def independent_mix(bits,base,neural,w,acc,mode):
    out=np.zeros((len(bits),2),np.float32)
    for t,b in enumerate(bits):
        z=min(8.,max(-8.,base[t]));n=neural[t]
        # Neural correction can specialize by statistical certainty, rather than
        # fitting the same target independently with every context statistic.
        g=min(1.,abs(z)/4.)
        f=np.array([1.,z,n,n*g])
        a=w[0]+w[1]*z;beta=min(2.,max(0.,w[2]+w[3]*g)) if mode==2 else w[2]
        if mode==1:a=z;beta=1.
        out[t,0]=a;out[t,1]=beta
        p=sigmoid(a+beta*n)
        if mode!=1:
            if mode==0:f[3]=0.
            for j in range(4):
                d=(b-p)*f[j];acc[j]=.999*acc[j]+d*d;w[j]+= .1*d/np.sqrt(1.+acc[j])
            w[1]=min(2.,max(0.,w[1]));w[2]=min(2.,max(0.,w[2]));w[3]=min(2.,max(-2.,w[3]))
    return out

MODES=MODES+('independent','independent_fixed','independent_gate')
class Decoupled(Integrated):
    def forward(self,n,b,c,k):
        if not self.mode.startswith('independent'):return super().forward(n,b,c,k)
        l=(n[...,1]-n[...,0]).clamp(-8,8);bb=b.detach().cpu().numpy();cc=c.detach().cpu().numpy();ll=l.detach().cpu().numpy()
        if self.mix is None:
            self.mix=[NeuralOperator(cc.shape[-2]) for _ in bb];self.cal=[(np.array([0.,1.,1.,0.]),np.zeros(4)) for _ in bb]
        a=np.stack([op.run(v,f,np.zeros_like(z))[:,0] for op,v,f,z in zip(self.mix,bb,cc,ll)])
        m={'independent':0,'independent_fixed':1,'independent_gate':2}[self.mode]
        a=torch.as_tensor(np.stack([independent_mix(v,q,z,w,acc,m) for v,q,z,(w,acc) in zip(bb,a,ll,self.cal)]),device=n.device)
        z=(a[...,0]+a[...,1]*l).clamp(-16,16)
        return torch.stack((F.logsigmoid(-z),F.logsigmoid(z)),-1)

@njit(cache=True)
def reliability(bits,base,a,w,acc):
    out=np.zeros(len(bits),np.float32)
    for t,b in enumerate(bits):
        f=a[t].astype(np.float64);out[t]=np.dot(w,f);p=sigmoid(base[t]+out[t])
        for j in range(len(w)):
            g=(b-p)*f[j];acc[j]=.999*acc[j]+g*g;w[j]=min(1.,max(-1.,.9999*w[j]+.05*g/np.sqrt(1.+acc[j])))
    return out

MODES=MODES+('reliable','reliable_shuffle')
class Adaptive(Decoupled):
    def forward(self,n,b,c,k):
        if self.mode not in ('reliable','reliable_shuffle'):return super().forward(n,b,c,k)
        l=(n[...,1]-n[...,0]).clamp(-8,8);bb=b.detach().cpu().numpy();cc=c.detach().cpu().numpy();ll=l.detach().cpu().numpy();kk=k.detach().cpu().numpy().astype(np.float64)
        if self.mode=='reliable_shuffle':
            t=np.arange(self.clock,self.clock+bb.shape[1])[:,None];j=np.arange(kk.shape[-1])[None,:];kk*=1-2*(((t*1103515245+j*12345+(t+17)*(j+7)**2)>>7)&1)
        if self.mix is None:
            self.mix=[NeuralOperator(cc.shape[-2]) for _ in bb];self.cal=[(np.zeros(2),np.zeros(2)) for _ in bb]
        a=np.stack([op.run(v,f,z) for op,v,f,z in zip(self.mix,bb,cc,ll)]);base=(a[...,0]+a[...,1]*ll).clip(-16,16)
        d=kk.shape[-1];cap=self.capacity
        if self.state is None:self.state=[(np.eye(d)*.25,np.zeros(d),np.zeros((cap,d)),np.zeros(cap),np.zeros(cap),0,0) for _ in bb]
        o=[]
        for i,(P,W,E,R,H,ptr,size) in enumerate(self.state):
            z,P,W,ptr,size=correction(bb[i],np.ascontiguousarray(kk[i]),base[i],P,W,E,R,H,ptr,size,4,.9999,1.)
            self.state[i]=(P,W,E,R,H,ptr,size);w,acc=self.cal[i];o.append(reliability(bb[i],base[i],z,w,acc))
        self.clock+=bb.shape[1];a=torch.as_tensor(a,device=n.device);o=torch.as_tensor(np.stack(o),device=n.device)
        z=(a[...,0]+a[...,1]*l+o).clamp(-16,16)
        return torch.stack((F.logsigmoid(-z),F.logsigmoid(z)),-1)
