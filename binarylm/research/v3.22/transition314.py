"""Latent segment-transition grammar: learn a Markov law over discovered objects.
The raw stream alone determines both segmentation and posterior transition counts.
The dictionary is fixed during transition EM. All predictions marginalize states.
"""
import numpy as np
from numba import njit
from segment314 import fit

@njit(cache=True)
def scan(bits,emit,nxt,first,last,A,initial,collect):
    N=len(bits);S=len(emit);K=len(first);m=initial.copy();alpha=np.empty((N,S));scale=np.empty(N);out=np.empty(N);boundary=np.empty(N)
    for t in range(N):
        alpha[t]=m;out[t]=0.;n=np.zeros(S);lastmass=np.zeros(K);z=0.
        for s in range(S):
            if emit[s]==1:out[t]+=m[s]
            if emit[s]!=bits[t]:continue
            z+=m[s]
            if nxt[s]>=0:n[nxt[s]]+=m[s]
        for i in range(K):
            if emit[last[i]]==bits[t]:lastmass[i]=m[last[i]]
        boundary[t]=lastmass.sum()/max(z,1e-300)
        for j in range(K):
            for i in range(K):n[first[j]]+=lastmass[i]*A[i,j]
        scale[t]=max(z,1e-300);m=n/scale[t]
    counts=np.zeros_like(A)
    if collect:
        beta=np.ones(S)
        for t in range(N-1,-1,-1):
            g=np.zeros(S)
            for s in range(S):
                if emit[s]==bits[t] and nxt[s]>=0:g[s]=beta[nxt[s]]/scale[t]
            for i in range(K):
                s=last[i]
                if emit[s]==bits[t]:
                    for j in range(K):
                        v=A[i,j]*beta[first[j]]/scale[t];g[s]+=v
                        if t<N-1:counts[i,j]+=alpha[t,s]*v
            beta=g
    return out,boundary,m,counts,np.log(scale).sum()

class Markov:
    def __init__(self,w,capacity=12):
        self.codes=sorted(set([2,3]+np.argsort(w)[-capacity:].tolist()));self.words=[bin(i)[3:] for i in self.codes];self.mass=w[self.codes].copy();self.mass/=self.mass.sum();self.mass=.995*self.mass+.005/len(self.codes)
        first=[];last=[];emit=[];nxt=[]
        for word in self.words:
            first.append(len(emit))
            for i,b in enumerate(word):emit.append(int(b));nxt.append(len(emit) if i<len(word)-1 else -1)
            last.append(len(emit)-1)
        self.emit=np.array(emit,np.int64);self.nxt=np.array(nxt,np.int64);self.first=np.array(first,np.int64);self.last=np.array(last,np.int64);self.A=np.tile(self.mass,(len(self.codes),1));self.initial=np.zeros(len(emit))
        for i in range(len(first)):self.initial[first[i]:last[i]+1]=self.mass[i]
        self.initial/=self.initial.sum();self.state=self.initial.copy()
    def fit(self,bits,iterations=10):
        trace=[]
        for _ in range(iterations):
            _,_,_,c,ll=scan(np.asarray(bits,np.int64),self.emit,self.nxt,self.first,self.last,self.A,self.initial,True);trace.append(float(ll));c+=.2*self.mass[None,:]+.0001;self.A=c/c.sum(1,keepdims=True)
        return trace
    def run(self,bits):
        p,b,self.state,_,_=scan(np.asarray(bits,np.int64),self.emit,self.nxt,self.first,self.last,self.A,self.state,False);return p,b

class OnlineMarkov:
    def __init__(self,interval=256,window=2048,L=8,mode='markov'):
        from segment314 import prior
        self.w=prior(L);self.interval=interval;self.window=window;self.L=L;self.mode=mode;self.clock=0;self.past=np.empty(0,np.int64);self.model=None
    def run(self,bits):
        bits=np.asarray(bits,np.int64);p=[];b=[];i=0
        while i<len(bits):
            n=min(len(bits)-i,self.interval-self.clock%self.interval);v=bits[i:i+n];i+=n
            if self.model is None:p.extend(np.full(n,.5));b.extend(np.full(n,1/self.L))
            else:
                a,z=self.model.run(v);p.extend(a);b.extend(z)
            self.past=np.concatenate((self.past,v))[-self.window:];self.clock+=n
            if self.clock%self.interval==0:
                self.w,_=fit(self.past,self.L,6,.3,self.w);self.model=Markov(self.w,12)
                if self.mode=='robust':
                    from robust314 import Robust
                    self.model=Robust(self.w,12,.02);self.model.fit(self.past,4,True,False)
                elif self.mode!='iid':self.model.fit(self.past,4)
                if self.mode=='shuffle':self.model.A=np.roll(self.model.A,1,axis=0)
                self.model.run(self.past)
        return np.array(p),np.array(b)
