"""Matched word-group intervention: only environment knows boundaries.
Paired arms use identical ordered natural three-word groups and identical noise.
Move internal gaps later in group for variable arm, never remove noise.
"""
import numpy as np
from collections import Counter
import layered_environment as le

def make_pair(noise,seed,train,nursery,pool,gap_cap=None):
    le.WEIGHTS=np.array([2,3,10,15,25,45]); baseline,frac,pieces,payload,counts=le.layered(noise,seed,train,nursery,pool)
    n=len(noise)//le.BLOCK;q=n*le.WEIGHTS/100;count=q.astype(int);count[np.argsort(-(q-count))[:n-count.sum()]]+=1
    labels=np.random.default_rng(seed).permutation(np.repeat(np.arange(6),count));rng=np.random.default_rng(seed+147731)
    iso=baseline.copy();var=baseline.copy();_,_,_,phrases=pool
    stats=Counter();stats['baseline_payload_bits']=sum(payload.values());stats['baseline_word_payload_bits']=payload.get('word',0)
    for j in np.flatnonzero(labels==3):
        lo=j*le.BLOCK;hi=lo+le.BLOCK;raw=noise[lo:hi];p=int(rng.integers(1,24));i=p;aa=[raw[:p]];bb=[raw[:p]]
        while i<le.BLOCK:
            phrase=phrases[int(rng.integers(len(phrases)))]; words=[le.enc(w+b' ') for w in phrase.split()]
            gaps=[int(rng.geometric(1/max(1,len(w)))) for w in words]; lens=[len(w) for w in words];cost=sum(lens)+sum(gaps)
            if i+cost>le.BLOCK:break
            noise_parts=[];cursor=i
            for w,g in zip(words,gaps):
                cursor+=len(w);noise_parts.append(raw[cursor:cursor+g]);cursor+=g
            for w,g in zip(words,noise_parts):aa.extend([w,g])
            carry=[]
            for k,(w,g) in enumerate(zip(words,noise_parts)):
                bb.append(w);carry.append(g)
                keep=(k==len(words)-1 or rng.random()<.35)
                if keep:
                    if gap_cap is not None and k<len(words)-1:
                        c=np.concatenate(carry);bb.append(c[:gap_cap]);carry=[c[gap_cap:]]
                    else:bb.extend(carry);carry=[]
                if k<len(words)-1:
                    stats['internal_boundaries']+=1;stats['isolated_interruptions']+=1;stats['variable_interruptions']+=int(keep)
            stats['paired_word_payload_bits']+=sum(lens);stats['groups']+=1;i+=cost
        aa.append(raw[i:]);bb.append(raw[i:]);x=np.concatenate(aa);y=np.concatenate(bb);assert len(x)==len(y)==le.BLOCK;assert x.sum()==y.sum();iso[lo:hi]=x;var[lo:hi]=y
    stats['paired_total_payload_bits']=stats['baseline_payload_bits']-stats['baseline_word_payload_bits']+stats['paired_word_payload_bits'];stats['blocks']=counts
    return baseline,iso,var,dict(stats)
