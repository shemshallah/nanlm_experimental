"""Causal compositional statistical prediction. Online log-odds operator
weights acquired from preceding prediction errors. Optional sparse relative
contexts. No byte boundary inputs. Statistical state independent of neural
weights; neural integration uses the inherited causal competition.
"""
import numpy as np
from numba import njit
from morphology import Context

# Lags measured backwards from most recently observed bit (lag 0).
MASKS=np.array([[0,1,2,3,4,5,6,7],[0,2,4,6,8,10,12,14],[0,3,6,9,12,15,18,21],[0,4,8,12,16,20,24,28],[0,8,16,24,32,40,48,56],[0,1,8,9,16,17,24,25],[0,1,2,8,9,10,16,17],[0,1,2,3,8,9,10,11]],np.int64)
@njit(cache=True)
def sparse_run(bits,counts,hist,clock,relative):
    out=np.zeros((len(bits),len(MASKS),2),np.float32)
    for t,b in enumerate(bits):
        ref=np.int64(hist&np.uint64(1)) if relative else np.int64(0)
        for j in range(len(MASKS)):
            if clock<=MASKS[j,-1]:continue
            k=0
            for lag in MASKS[j]:k=(k<<1)|(np.int64((hist>>np.uint64(lag))&np.uint64(1))^ref)
            out[t,j,0]=counts[j,k,ref];out[t,j,1]=counts[j,k,1^ref];counts[j,k,int(b)^ref]+=1
        hist=(hist<<np.uint64(1))|np.uint64(b);clock+=1
    return out,hist,clock
class Sparse:
    def __init__(self,relative=False):self.relative=relative;self.counts=np.zeros((len(MASKS),256,2),np.int64);self.hist=np.uint64(0);self.clock=0
    def run(self,bits):
        p,self.hist,self.clock=sparse_run(np.asarray(bits,np.int64),self.counts,np.uint64(self.hist),self.clock,self.relative);return p

@njit(cache=True)
def mix_run(bits,c,w,acc,rate):
    out=np.empty(len(bits),np.float32);features=np.zeros(len(w))
    for t,b in enumerate(bits):
        features[0]=1.
        for j in range(c.shape[1]):
            a,z=c[t,j];features[j+1]=min(6.,max(-6.,np.log((z+1.)/(a+1.))))
        l=0.
        for j in range(len(w)):l+=w[j]*features[j]
        p=1./(1.+np.exp(-min(16.,max(-16.,l))));out[t]=p
        for j in range(len(w)):
            g=(b-p)*features[j];acc[j]=.999*acc[j]+g*g
            w[j]=min(4.,max(-4.,w[j]+rate*g/np.sqrt(1.+acc[j])))
    return out
class Operators:
    def __init__(self,mode='literal',rate=.1):
        self.mode=mode;self.rate=rate;self.context=Context(32);self.sparse=Sparse(False);self.relative=Sparse(True);n=34+(16 if mode=='sparse' else 0);self.w=np.zeros(n);self.acc=np.zeros(n)
    def run(self,bits):
        c=self.context.run(bits)
        if self.mode=='sparse':c=np.concatenate((c,self.sparse.run(bits),self.relative.run(bits)),1)
        return mix_run(np.asarray(bits,np.int64),c,self.w,self.acc,self.rate)
    def stats(self):return dict(mode=self.mode,weights=self.w.tolist(),sparse_bytes=self.sparse.counts.nbytes+self.relative.counts.nbytes)

@njit(cache=True)
def neural_mix_run(bits,c,neural,w,acc,rate):
    out=np.empty((len(bits),2),np.float32);features=np.zeros(len(w))
    for t,b in enumerate(bits):
        features[0]=1.
        for j in range(c.shape[1]):
            a,z=c[t,j];features[j+1]=min(6.,max(-6.,np.log((z+1.)/(a+1.))))
        features[-1]=min(8.,max(-8.,neural[t]))
        l=0.
        for j in range(len(w)-1):l+=w[j]*features[j]
        out[t,0]=l;out[t,1]=w[-1]
        p=1./(1.+np.exp(-min(16.,max(-16.,l+w[-1]*features[-1]))))
        for j in range(len(w)):
            g=(b-p)*features[j];acc[j]=.999*acc[j]+g*g
            w[j]=min(4.,max(-4.,w[j]+rate*g/np.sqrt(1.+acc[j])))
        w[-1]=min(2.,max(0.,w[-1]))
    return out

class NeuralOperator:
    def __init__(self,features,rate=.1):
        self.w=np.zeros(features+2);self.w[-1]=1.;self.acc=np.zeros_like(self.w);self.rate=rate
    def run(self,bits,c,neural):return neural_mix_run(np.asarray(bits,np.int64),np.asarray(c,np.float32),np.asarray(neural,np.float32),self.w,self.acc,self.rate)
