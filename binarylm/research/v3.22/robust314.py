"""Learn emission corruption probability from unsegmented experience.
Same discovered dictionary, soft likelihoods; optional IID segment transition law.
"""
import numpy as np
from numba import njit
from transition314 import Markov

@njit(cache=True)
def soft_scan(bits,emit,nxt,first,last,A,initial,eps,collect):
    N=len(bits);S=len(emit);K=len(first);m=initial.copy();alpha=np.empty((N,S));scale=np.empty(N);out=np.empty(N);boundary=np.empty(N)
    for t in range(N):
        alpha[t]=m;out[t]=0.;n=np.zeros(S);lm=np.zeros(K);z=0.
        for s in range(S):
            out[t]+=m[s]*(1-eps if emit[s]==1 else eps)
            v=m[s]*(1-eps if emit[s]==bits[t] else eps);z+=v
            if nxt[s]>=0:n[nxt[s]]+=v
        for i in range(K):
            s=last[i];lm[i]=m[s]*(1-eps if emit[s]==bits[t] else eps)
        boundary[t]=lm.sum()/max(z,1e-300)
        for j in range(K):
            for i in range(K):n[first[j]]+=lm[i]*A[i,j]
        scale[t]=max(z,1e-300);m=n/scale[t]
    counts=np.zeros_like(A);wrong=0.
    if collect:
        beta=np.ones(S)
        for t in range(N-1,-1,-1):
            g=np.zeros(S)
            for s in range(S):
                if nxt[s]>=0:g[s]=beta[nxt[s]]*(1-eps if emit[s]==bits[t] else eps)/scale[t]
            for i in range(K):
                s=last[i];e=1-eps if emit[s]==bits[t] else eps
                for j in range(K):
                    v=e*A[i,j]*beta[first[j]]/scale[t];g[s]+=v
                    if t<N-1:counts[i,j]+=alpha[t,s]*v
            for s in range(S):
                if emit[s]!=bits[t]:wrong+=alpha[t,s]*g[s]
            beta=g
    return out,boundary,m,counts,np.log(scale).sum(),wrong

class Robust(Markov):
    def __init__(self,w,capacity=8,eps=.02):
        super().__init__(w,capacity);self.eps=eps
    def fit(self,bits,iterations=15,learn=True,iid=True):
        trace=[];x=np.asarray(bits,np.int64)
        for _ in range(iterations):
            _,_,_,c,ll,wrong=soft_scan(x,self.emit,self.nxt,self.first,self.last,self.A,self.initial,self.eps,True);trace.append(float(ll));c+=.2*self.mass[None,:]+.0001
            if iid:c=np.tile(c.sum(0),(len(c),1))
            self.A=c/c.sum(1,keepdims=True)
            if learn:self.eps=float(np.clip((wrong+.5)/(len(x)+25),.00001,.25))
        return trace
    def run(self,bits):
        p,b,self.state,_,_,_=soft_scan(np.asarray(bits,np.int64),self.emit,self.nxt,self.first,self.last,self.A,self.state,self.eps,False);return p,b
