"""Online predictive equivalence: delayed future descriptors and peer-only counts.
At time t a depth-d context is the d bits strictly before t. Its descriptor
uses bits t+1..t+4 only after t+4 is observed. Target t is excluded.
Group totals are exactly migrated whenever a context changes group. No future
bits, class labels, byte boundaries, or cross-document state enter a read.
"""
import numpy as np
from numba import njit

@njit(cache=True)
def group_of(code, seen, sums, mode, depth, minimum):
    n=seen[code]
    if n<minimum:return -1
    if mode==1: # matched random grouping, 81 possible buckets
        z=np.uint64(code)+np.uint64(0x9e3779b97f4a7c15)
        z=(z^(z>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        z=(z^(z>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
        return np.int64((z^(z>>np.uint64(31)))%np.uint64(81))
    if mode==2:return code%81 # deterministic suffix-like grouping control
    g=0
    for i in range(4):
        # Four ternary coordinates, conservative shrinkage to neutral.
        v=(sums[code,i]+1.)/(n+2.)
        g=3*g+(0 if v<.4 else 2 if v>.6 else 1)
    return g

@njit(cache=True)
def run_one(bits,depth,mode,minimum,counts,seen,sums,groups,totals,hist,clock):
    out=np.zeros((len(bits),2),np.float32);mask=(1<<depth)-1
    for t,b in enumerate(bits):
        if clock>=depth:
            c=hist&mask;g=groups[c]
            if g>=0:
                a=totals[g,0]-counts[c,0];z=totals[g,1]-counts[c,1]
                # Borrow only from other contexts; saturate confidence at 32 observations.
                n=a+z
                if n>0:
                    scale=min(1.,32./n);out[t,0]=a*scale;out[t,1]=z*scale
            counts[c,b]+=1
            if g>=0:totals[g,b]+=1
        hist=((hist<<1)|int(b))&((1<<(depth+5))-1);clock+=1
        if clock>=depth+5:
            c=(hist>>5)&mask;old=groups[c];seen[c]+=1
            for i in range(4):sums[c,i]+=(hist>>i)&1
            new=group_of(c,seen,sums,mode,depth,minimum)
            if old!=new:
                if old>=0:
                    for j in range(2):totals[old,j]-=counts[c,j]
                if new>=0:
                    for j in range(2):totals[new,j]+=counts[c,j]
                groups[c]=new
    return out,hist,clock

class Equivalence:
    def __init__(self,depth=12,mode='predictive',minimum=4):
        self.depth=depth;self.mode={'predictive':0,'random':1,'suffix':2}[mode];self.minimum=minimum
        n=1<<depth
        self.counts=np.zeros((n,2),np.int64);self.seen=np.zeros(n,np.int64);self.sums=np.zeros((n,4),np.int64);self.groups=np.full(n,-1,np.int16);self.totals=np.zeros((81,2),np.int64);self.hist=self.clock=0
    def run(self,bits):
        y,self.hist,self.clock=run_one(np.asarray(bits,np.int64),self.depth,self.mode,self.minimum,self.counts,self.seen,self.sums,self.groups,self.totals,self.hist,self.clock);return y
    def stats(self):return dict(depth=self.depth,assigned=int((self.groups>=0).sum()),groups=int((self.totals.sum(-1)>0).sum()),allocated=sum(x.nbytes for x in (self.counts,self.seen,self.sums,self.groups,self.totals)))
