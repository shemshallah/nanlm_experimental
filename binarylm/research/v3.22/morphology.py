"""Causal variable-length renewal grammar. No supplied byte boundaries.
Nodes are binary prefixes. A terminal object is born by concatenating two
previously existing objects after repeated observation. Soft filtering over
all possible segmentations, not greedy parsing. CPU research implementation.
"""
import numpy as np
from numba import njit
from numba.typed import Dict
from numba import types

@njit(cache=True)
def propagate(bits, children, terminal, subtree, mass, active, nactive, codes, counts, candidates, recent, seen, clock, births, maxlen, interval, support, capacity, mode):
    # Dynamic lexicon changes are made AFTER observing a bit, at absolute clock boundaries.
    T=len(bits); probs=np.empty(T,np.float32); features=np.zeros((T,4),np.float32); ids=np.zeros((T,4),np.int64)
    for t in range(T):
        p1=0.; weights=np.zeros(2,np.float64); next_mass=np.zeros(maxlen+1,np.float64); next_nodes=np.zeros(maxlen+1,np.int64); nn=0
        # At a prefix node, choose either a longer object or renew at root.
        for j in range(nactive):
            node=active[j]; m=mass[j]; tot=subtree[node]
            if tot<=0: continue
            if node!=0 and terminal[node]>0:
                restart=m*terminal[node]/tot
                for b in range(2):
                    c=children[0,b]
                    if c>=0:weights[b]+=restart*subtree[c]/subtree[0]
            for b in range(2):
                c=children[node,b]
                if c>=0:weights[b]+=m*subtree[c]/tot
        den=weights.sum(); p1=weights[1]/den if den>0 else .5
        probs[t]=min(.99999,max(.00001,p1))
        # Posterior embedding: four highest-mass live prefixes, weighted by mass.
        for j in range(nactive):
            node=active[j]; code=codes[node]
            # use a deterministic code hash, not a supplied byte or learned boundary label
            if node==0:continue
            index=0
            while index<4 and mass[j]<=features[t,index]:index+=1
            if index<4:
                for a in range(3,index,-1):features[t,a]=features[t,a-1];ids[t,a]=ids[t,a-1]
                features[t,index]=mass[j];ids[t,index]=(code*73+19)%256
        b=int(bits[t]); observed=weights[b]
        restart_mass=0.
        for j in range(nactive):
            node=active[j];m=mass[j];tot=subtree[node]
            if tot<=0:continue
            if node!=0 and terminal[node]>0:restart_mass+=m*terminal[node]/tot
            c=children[node,b]
            if c>=0:
                next_nodes[nn]=c;next_mass[nn]=m*subtree[c]/tot;nn+=1
        c=children[0,b]
        if restart_mass>0 and c>=0:
            val=restart_mass*subtree[c]/subtree[0]; found=False
            for j in range(nn):
                if next_nodes[j]==c:next_mass[j]+=val;found=True;break
            if not found:next_nodes[nn]=c;next_mass[nn]=val;nn+=1
        if observed<=0:
            nn=1;next_nodes[0]=c;next_mass[0]=1.;observed=1.
        nactive=nn
        for j in range(nn):
            active[j]=next_nodes[j];mass[j]=next_mass[j]/observed
        recent=((recent<<1)|b)&((1<<maxlen)-1);seen=min(seen+1,maxlen);clock+=1
        # Evidence for object frequencies and recursive births. Each suffix is
        # counted once at its end, with no segmentation oracle.
        for l in range(1,seen+1):
            code=(1<<l)|(recent&((1<<l)-1))
            if code in counts:counts[code]+=1.
            elif mode!=0 and l>=2:
                # Candidate must have two already available constituents.
                for r in range(1,l):
                    right=(1<<r)|(code&((1<<r)-1));left=code>>r
                    if left in counts and right in counts:
                        candidates[code]=candidates.get(code,0)+1;break
        if clock%interval==0:
            # Birth at most eight objects per interval, ranked by support * saved bits.
            if mode!=0:
                for _ in range(8):
                    best=0;score=0.;length=0
                    for code in candidates:
                        n=candidates[code];l=0;z=code
                        while z>1:l+=1;z>>=1
                        if n>=support and n*(l-1)>score:score=n*(l-1);best=code;length=l
                    if best==0 or births[0]+length>=capacity:break
                    # Discard accumulated prebirth counts from probability estimation:
                    # birth begins with a small prior, counts accrue prospectively.
                    counts[best]=1.;candidates.pop(best)
                    node=0
                    for i in range(length-1,-1,-1):
                        bit=(best>>i)&1;c=children[node,bit]
                        if c<0:
                            c=births[0];births[0]+=1;children[node,bit]=c;codes[c]=(codes[node]<<1)|bit
                        node=c
                    births[1]+=1
            # Reestimate object mass from overlapping occurrences, not exact EM.
            # Length penalty prevents gratuitous long-object mass.
            for n in range(births[0]):
                code=codes[n];l=0;z=code
                while z>1:l+=1;z>>=1
                terminal[n]=(counts[code]+.5)/(1.+.15*l) if code in counts else 0.
                subtree[n]=terminal[n]
            for n in range(births[0]-1,-1,-1):
                for b2 in range(2):
                    c2=children[n,b2]
                    if c2>=0:subtree[n]+=subtree[c2]
    return probs,ids,features,nactive,recent,seen,clock

class Grammar:
    def __init__(self,maxlen=24,capacity=4096,interval=128,support=4,mode='recursive'):
        self.maxlen=maxlen;self.capacity=capacity;self.interval=interval;self.support=support;self.mode=mode
        self.children=np.full((capacity,2),-1,np.int64);self.children[0]=[1,2]
        self.codes=np.zeros(capacity,np.int64);self.codes[:3]=[1,2,3]
        self.terminal=np.zeros(capacity);self.terminal[1:3]=1.;self.subtree=self.terminal.copy();self.subtree[0]=2.
        self.mass=np.zeros(maxlen+1);self.mass[0]=1.;self.active=np.zeros(maxlen+1,np.int64);self.nactive=1
        self.counts=Dict.empty(types.int64,types.float64);self.counts[2]=1.;self.counts[3]=1.
        self.candidates=Dict.empty(types.int64,types.int64);self.recent=self.seen=self.clock=0;self.births=np.array([3,0],np.int64)
    def run(self,bits):
        p,i,w,self.nactive,self.recent,self.seen,self.clock=propagate(np.asarray(bits,np.int64),self.children,self.terminal,self.subtree,self.mass,self.active,self.nactive,self.codes,self.counts,self.candidates,self.recent,self.seen,self.clock,self.births,self.maxlen,self.interval,self.support,self.capacity,int(self.mode!='fixed'))
        return p,i,w
    def stats(self):
        lens=[int(k).bit_length()-1 for k in self.counts];return dict(objects=len(lens),nodes=int(self.births[0]),max_length=max(lens),length_hist={l:lens.count(l) for l in sorted(set(lens))},pending=len(self.candidates))

@njit(cache=True)
def suffix_predict(bits,counts,code,seen,depth):
    out=np.empty(len(bits),np.float32)
    for t,b in enumerate(bits):
        p=.5
        for l in range(min(seen,depth)+1):
            k=(1<<l)|(code&((1<<l)-1));n=counts[k,0]+counts[k,1];p=(counts[k,1]+4*p)/(n+4)
        out[t]=p
        for l in range(min(seen,depth)+1):
            k=(1<<l)|(code&((1<<l)-1));counts[k,b]+=1
        code=((code<<1)|b)&((1<<depth)-1);seen+=1
    return out,code,seen
class Suffix:
    def __init__(self,depth=16):self.depth=depth;self.counts=np.zeros((1<<(depth+1),2),np.int32);self.code=self.seen=0
    def run(self,bits):
        p,self.code,self.seen=suffix_predict(np.asarray(bits,np.int64),self.counts,self.code,self.seen,self.depth);return p

@njit(cache=True)
def logmix(a,b):
    m=max(a,b);return m+np.log(np.exp(a-m)+np.exp(b-m))-np.log(2.)

@njit(cache=True)
def ctw_run(bits,children,c0,c1,kt,weight,nodes,history,depth):
    """Sparse exact CTW until the node budget is reached. Zero initial past."""
    out=np.empty(len(bits),np.float32)
    path=np.empty(depth+1,np.int64);v0=np.empty(depth+1);v1=np.empty(depth+1)
    for t,bit in enumerate(bits):
        path[0]=0;L=0
        for d in range(depth):
            b=(history>>d)&1;n=path[d];c=children[n,b]
            if c<0:
                if nodes>=len(c0):break
                c=nodes;nodes+=1;children[n,b]=c
            path[d+1]=c;L=d+1
        for b in range(2):
            v=v0 if b==0 else v1
            for j in range(L,-1,-1):
                n=path[j];k=kt[n]+np.log(((c0[n] if b==0 else c1[n])+.5)/(c0[n]+c1[n]+1.))
                if j==depth or j==L:
                    v[j]=k if j==depth else logmix(k,(weight[children[n,0]] if children[n,0]>=0 else 0.)+(weight[children[n,1]] if children[n,1]>=0 else 0.))
                else:
                    other=children[n,1-((history>>j)&1)];v[j]=logmix(k,v[j+1]+(weight[other] if other>=0 else 0.))
        # Full CTW when all paths available. At resource ceiling the approximation
        # leaves the unvisited child likelihood unchanged, so normalize explicitly.
        d=v1[0]-v0[0];out[t]=1/(1+np.exp(-min(60.,max(-60.,d))))
        for j in range(L+1):
            n=path[j];kt[n]+=np.log(((c0[n] if bit==0 else c1[n])+.5)/(c0[n]+c1[n]+1.));weight[n]=v0[j] if bit==0 else v1[j]
            if bit==0:c0[n]+=1
            else:c1[n]+=1
        history=((history<<1)|int(bit))&((1<<depth)-1)
    return out,nodes,history
class CTW:
    def __init__(self,depth=24,capacity=262144):
        self.depth=depth;self.children=np.full((capacity,2),-1,np.int32);self.c0=np.zeros(capacity,np.int32);self.c1=self.c0.copy();self.kt=np.zeros(capacity);self.weight=self.kt.copy();self.nodes=1;self.history=0
    def run(self,bits):
        p,self.nodes,self.history=ctw_run(np.asarray(bits,np.int64),self.children,self.c0,self.c1,self.kt,self.weight,self.nodes,self.history,self.depth);return p
    def stats(self):return dict(nodes=int(self.nodes),depth=self.depth,capacity=len(self.c0),allocated_bytes=sum(x.nbytes for x in [self.children,self.c0,self.c1,self.kt,self.weight]))

@njit(cache=True)
def context_counts(bits,zero,one,history,seen,depth):
    counts=np.zeros((len(bits),depth+1,2),np.float32)
    for t,b in enumerate(bits):
        for d in range(min(seen,depth)+1):
            k=(1<<d)|(history&((1<<d)-1));n0=zero.get(k,0);n1=one.get(k,0);counts[t,d,0]=n0;counts[t,d,1]=n1
            if b==0:zero[k]=n0+1
            else:one[k]=n1+1
        history=((history<<1)|int(b))&((1<<depth)-1);seen+=1
    return counts,history,seen
class Context:
    def __init__(self,depth=32):
        self.depth=depth;self.zero=Dict.empty(types.int64,types.int64);self.one=Dict.empty(types.int64,types.int64);self.history=self.seen=0
    def run(self,bits):
        c,self.history,self.seen=context_counts(np.asarray(bits,np.int64),self.zero,self.one,self.history,self.seen,self.depth);return c
    def stats(self):return dict(depth=self.depth,zero_entries=len(self.zero),one_entries=len(self.one))
