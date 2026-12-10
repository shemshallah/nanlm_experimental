"""Causal soft predictive-equivalence classes. Reads precede writes; the descriptor
of context at t excludes x[t] and is updated only after x[t+4] arrives.
Peer counts exclude the current context. No phase/boundary is supplied."""
import numpy as np
from numba import njit

@njit(cache=True)
def assign(c,n,s,mode,minimum):
    if n[c]<minimum:return -1
    if mode==2:
        z=np.uint64(c)+np.uint64(0x9e3779b97f4a7c15)
        z=(z^(z>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        z=(z^(z>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
        return np.int64((z^(z>>np.uint64(31)))%np.uint64(81))
    g=0
    for i in range(4):
        p=(s[c,i]+1.)/(n[c]+2.)
        g=g*3+(0 if p<.4 else 2 if p>.6 else 1)
    return g

@njit(cache=True)
def kernel():
    w=np.zeros((81,81))
    for i in range(81):
        for j in range(81):
            a,b=i,j;d=0
            for k in range(4):
                d+=abs(a%3-b%3);a//=3;b//=3
            w[i,j]=np.exp(-2.*d) if d<=2 else 0.
    return w

@njit(cache=True)
def advance(bits,depth,minimum,mode,soft,counts,seen,sums,groups,totals,weight,hist,clock):
    out=np.zeros((len(bits),2,2),np.float32);mask=(1<<depth)-1
    for t,b in enumerate(bits):
        if clock>=depth:
            c=hist&mask;g=groups[c]
            out[t,0]=counts[c]
            if g>=0:
                a=0.;z=0.
                if soft:
                    for j in range(81):
                        if weight[g,j]>0:
                            a+=weight[g,j]*(totals[j,0]-(counts[c,0] if j==g else 0))
                            z+=weight[g,j]*(totals[j,1]-(counts[c,1] if j==g else 0))
                else:
                    a=totals[g,0]-counts[c,0];z=totals[g,1]-counts[c,1]
                scale=min(1.,32./max(1.,a+z));out[t,1,0]=a*scale;out[t,1,1]=z*scale
            counts[c,b]+=1
            if g>=0:totals[g,b]+=1
        hist=((hist<<1)|int(b))&((1<<(depth+5))-1);clock+=1
        if clock>=depth+5:
            c=(hist>>5)&mask;old=groups[c];seen[c]+=1
            u=(hist>>3)&1;v=(hist>>2)&1;w=(hist>>1)&1;y=hist&1
            if mode==1: # joint Walsh moments; cannot be reduced to bit marginals
                sums[c,0]+=u^v;sums[c,1]+=v^w;sums[c,2]+=w^y;sums[c,3]+=u^v^w^y
            else:
                sums[c,0]+=u;sums[c,1]+=v;sums[c,2]+=w;sums[c,3]+=y
            new=assign(c,seen,sums,mode,minimum)
            if old!=new:
                if old>=0:totals[old]-=counts[c]
                if new>=0:totals[new]+=counts[c]
                groups[c]=new
    return out,hist,clock

class Predictive:
    def __init__(self,depth=12,mode='joint',soft=True,minimum=3):
        self.depth=depth;self.mode={'marginal':0,'joint':1,'random':2}[mode];self.soft=soft;self.minimum=minimum
        n=1<<depth;self.counts=np.zeros((n,2),np.int64);self.seen=np.zeros(n,np.int64);self.sums=np.zeros((n,4),np.int64);self.groups=np.full(n,-1,np.int16);self.totals=np.zeros((81,2),np.int64);self.weight=kernel();self.hist=self.clock=0
    def run(self,b):
        out,self.hist,self.clock=advance(np.asarray(b,np.int64),self.depth,self.minimum,self.mode,self.soft,self.counts,self.seen,self.sums,self.groups,self.totals,self.weight,self.hist,self.clock)
        return out
