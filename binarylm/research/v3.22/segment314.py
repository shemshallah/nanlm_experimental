"""Causal latent renewal grammar; soft segmentation and censored EM."""
import numpy as np
from numba import njit
@njit(cache=True)
def ladd(a,b):
    if a==-np.inf:return b
    if b==-np.inf:return a
    return max(a,b)+np.log1p(np.exp(-abs(a-b)))
@njit(cache=True)
def subtree(w):
    s=w.copy()
    for i in range(len(w)-1,1,-1):s[i//2]+=s[i]
    return s
@njit(cache=True)
def expected(bits,w,L):
    N=len(bits); sub=subtree(w); lw=np.log(np.maximum(w,1e-300)); f=np.full(N+1,-np.inf);f[0]=0.
    b=np.full(N+1,-np.inf);b[N]=0.
    for t in range(N):
        code=1
        for j in range(min(L,N-t)):
            code=2*code+bits[t+j]; f[t+j+1]=ladd(f[t+j+1],f[t]+lw[code])
    for t in range(N-1,-1,-1):
        code=1
        for j in range(min(L,N-t)):
            code=2*code+bits[t+j];b[t]=ladd(b[t],lw[code]+b[t+j+1])
        if N-t<L:
            tail=sub[code]-w[code]
            if tail>0:b[t]=ladd(b[t],np.log(tail))
    c=np.zeros_like(w)
    for t in range(N):
        code=1
        for j in range(min(L,N-t)):
            code=2*code+bits[t+j];c[code]+=np.exp(f[t]+lw[code]+b[t+j+1]-b[0])
        if N-t<L:
            for extra in range(1,L-(N-t)+1):
                for z in range(code<<extra,(code+1)<<extra):c[z]+=np.exp(f[t]+lw[z]-b[0])
    return c,b[0]
@njit(cache=True)
def filter_bits(bits,w,L,m,hist):
    sub=subtree(w);cont=sub-w;out=np.empty(len(bits));boundary=np.empty(len(bits));mask=(1<<L)-1
    for t in range(len(bits)):
        p=np.zeros(2);n=np.zeros(L+1);obs=bits[t]
        for j in range(L):
            code=(1<<j)|(hist&((1<<j)-1));den=cont[code]
            if m[j]<=0 or den<=0:continue
            for v in range(2):p[v]+=m[j]*sub[2*code+v]/den
            child=2*code+obs
            n[0]+=m[j]*w[child]/den
            n[j+1]+=m[j]*cont[child]/den
        out[t]=p[1]/max(1e-300,p.sum());m=n/max(1e-300,p[obs]);boundary[t]=m[0];hist=((hist<<1)|obs)&mask
    return out,boundary,m,hist
def prior(L):
    w=np.zeros(1<<(L+1))
    for j in range(1,L+1):w[1<<j:1<<(j+1)]=1/(L*(1<<j))
    return w
def fit(bits,L=8,iterations=30,penalty=.5,initial=None):
    w=prior(L) if initial is None else initial.copy(); base=prior(L);trace=[]
    for _ in range(iterations):
        c,ll=expected(np.asarray(bits,np.int64),w,L);trace.append(float(ll))
        c=np.maximum(0,c-penalty)+.5*base; c[:2]=0;w=c/c.sum()
    return w,trace
def forecast(bits,w,L):
    m=np.zeros(L+1);m[0]=1
    return filter_bits(np.asarray(bits,np.int64),w,L,m,0)[:2]
class Online:
    def __init__(self,L=8,interval=512,window=4096,iterations=8,penalty=.5,mode='em'):
        self.L=L;self.interval=interval;self.window=window;self.iterations=iterations;self.penalty=penalty;self.mode=mode;self.w=prior(L);self.m=np.zeros(L+1);self.m[0]=1;self.hist=0;self.clock=0;self.past=np.empty(0,np.int64)
    def run(self,bits):
        bits=np.asarray(bits,np.int64);p=[];bound=[];i=0
        while i<len(bits):
            n=min(len(bits)-i,self.interval-self.clock%self.interval);v=bits[i:i+n];a,b,self.m,self.hist=filter_bits(v,self.w,self.L,self.m,self.hist);p.extend(a);bound.extend(b);self.past=np.concatenate((self.past,v))[-self.window:];self.clock+=n;i+=n
            if self.clock%self.interval==0 and self.mode!='fixed':
                self.w,_=fit(self.past,self.L,self.iterations,self.penalty,self.w)
                if self.mode=='scramble':
                    for j in range(1,self.L+1):self.w[1<<j:1<<(j+1)]=np.roll(self.w[1<<j:1<<(j+1)],1)
                self.m=np.zeros(self.L+1);self.m[0]=1;_,_,self.m,self.hist=filter_bits(self.past,self.w,self.L,self.m,0)
        return np.array(p),np.array(bound)
