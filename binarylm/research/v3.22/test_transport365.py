"""Independent synthetic long-context and wrapper tests; no corpus claims."""
import math
import numpy as np
import torch
from torch import nn
from transport365 import BASE,Transport,Fusion,Integrated,collect,retrieve,self_test

class Dummy(nn.Module):
    names=BASE
    def forward(self,x,s=None):
        q=torch.full((*x.shape,2),-math.log(2))
        self.last_laws={k:q.clone() for k in self.names}
        return q,(None,None,None,None,None)

def main():
    self_test()
    A=b'alpha context AAA'+b'12345678'+b'X'
    B=b'beta context BBBB'+b'12345678'+b'Y'
    t=Transport(np.frombuffer((A+B)*200,dtype=np.uint8))
    x=torch.tensor(np.unpackbits(np.frombuffer(A+B,dtype=np.uint8)),dtype=torch.long)[None]
    base=Dummy();b,f,y=collect(base,t,x,64)
    assert b.shape==(1,x.shape[1],7,2) and f.shape==(1,x.shape[1],3,3)
    m=Integrated(base,t,Fusion());p,s=m(x);q,u=m(x[:,:115]);r,v=m(x[:,115:],u)
    assert (p-torch.cat((q,r),1)).abs().max()<1e-6
    assert (p.exp().sum(-1)-1).abs().max()<1e-6
    z=x.clone();z[:,143:]^=1;assert (p[:,:144]-m(z)[0][:,:144]).abs().max()<1e-6
    assert len(s)==6
    hist=np.zeros(64,np.uint8);h=np.frombuffer(A[:-1],np.uint8);hist[:len(h)]=h
    laws,_=retrieve(t.raw,t.keys,t.pos,t.dense,t.one,t.zero,hist,len(h))
    assert laws[2,ord('X')]>laws[2,ord('Y')]
    print("LONG_CONTEXT_TEST",laws[2,ord('X')],laws[2,ord('Y')])
    print("INTEGRATED_STUB_CAUSAL_SPLIT_NORM_PASS")

if __name__=='__main__':main()
