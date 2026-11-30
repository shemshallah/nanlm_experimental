"""Environment only: no labels or boundaries reach model."""
import re
from collections import Counter
import numpy as np
from curriculum import ROOT,word_pool
NAMES=('binary','short_pattern','subword','word','phrase','prose')
WEIGHTS=np.array([5,10,20,25,20,20]); BLOCK=4096

def enc(s):return np.unpackbits(np.frombuffer(s,dtype=np.uint8))
def pools():
    words,prob,families=word_pool()
    phrases=[]
    for line in ((ROOT/'train.txt').read_bytes()+b'\n'+(ROOT/'nursery.txt').read_bytes()).splitlines():
        toks=re.findall(rb'[A-Za-z]{2,15}',line.lower())
        phrases.extend(b' '.join(toks[i:i+3])+b' ' for i in range(len(toks)-2))
    return words,prob,families,phrases

def layered(noise,seed,train,nursery,pool):
    rng=np.random.default_rng(seed);a=noise.copy();words,prob,families,phrases=pool
    n=len(a)//BLOCK;q=n*WEIGHTS/100;count=q.astype(int);count[np.argsort(-(q-count))[:n-count.sum()]]+=1
    labels=rng.permutation(np.repeat(np.arange(6),count));payload=Counter();pieces=Counter()
    for j,k in enumerate(labels):
        lo=j*BLOCK;hi=lo+BLOCK;i=lo+int(rng.integers(1,24))
        def insert(v):
            nonlocal i
            if i>=hi:return
            take=min(len(v),hi-i);a[i:i+take]=v[:take];payload[NAMES[k]]+=take;pieces[NAMES[k]]+=1
            i+=take+int(rng.geometric(1/max(1,len(v))))
        while i<hi:
            if k==0:
                v=rng.integers(0,2,int(rng.integers(2,24)),dtype=np.uint8);seq=[v]*int(rng.integers(2,6))
            elif k==1:
                w=words[int(rng.choice(len(words),p=prob))];v=enc(w+b' ');size=int(rng.choice([4,8]));off=int(rng.integers(0,len(v)-size+1));seq=[v[off:off+size]]*int(rng.integers(2,7))
            elif k==2:
                A,B=families[int(rng.integers(len(families)))];seq=[enc(A),enc(B+b' '),enc(A+B+b' '),enc(A+B+b' ')];seq=[seq[l] for l in rng.permutation(len(seq))]
            elif k==3:
                w=words[int(rng.choice(len(words),p=prob))];seq=[enc(w+b' ')]*int(rng.integers(2,5))
            elif k==4:
                p=phrases[int(rng.integers(len(phrases)))];ws=p.split();seq=[enc(ws[0]+b' '),enc(b' '.join(ws[:2])+b' '),enc(p),enc(b' '.join(ws[1:])+b' ')]
            else:
                src=nursery if rng.random()<.25 else train;size=int(rng.integers(256,2049));off=int(rng.integers(0,len(src)-size+1));seq=[src[off:off+size]]
            for v in seq:insert(v)
    return a,sum(payload.values())/len(a),dict(pieces),dict(payload),dict(zip(NAMES,map(int,count)))
