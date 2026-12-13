"""v3.65: immutable long-context associative transport and learned law fusion.
Raw bytes are groups of eight bits, not learned or external text tokens.
Every returned binary law is emitted before the corresponding bit is read.
"""
import math
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from numba import njit

BASE=('native','adaptive','contextual5','calibrated_small','calibrated_large','global3','contextual3')
NEX=3

INDEX_DTYPE = np.dtype([("key", np.uint64), ("pos", np.uint32)])

@njit(cache=True)
def build_index(raw):
    # One 12-byte record per 8-byte history: reversed key + raw position.
    # Sorting records in place removes the old argsort permutation and the
    # second full sorted-key copy while retaining exact long-context weights.
    records = np.empty(len(raw)-8, dtype=INDEX_DTYPE)
    dense = np.zeros((65536,256), np.uint32)
    code = np.uint64(0)
    for i in range(len(raw)):
        y = raw[i]
        if i >= 2:
            dense[int(code & np.uint64(65535)), y] += 1
        if i >= 8:
            v = code
            w = np.uint64(0)
            for j in range(8):
                w = (w << np.uint64(8)) | (v & np.uint64(255))
                v >>= np.uint64(8)
            records[i-8]["key"] = w
            records[i-8]["pos"] = np.uint32(i-8)
        code = (code << np.uint64(8)) | np.uint64(y)
    return records, dense

@njit(cache=True)
def interval(keys,key,n):
    if n==8:
        return np.searchsorted(keys,key,'left'),np.searchsorted(keys,key,'right')
    shift=np.uint64(8*(8-n));lo=(key>>shift)<<shift
    hi=lo|((np.uint64(1)<<shift)-np.uint64(1))
    return np.searchsorted(keys,lo,'left'),np.searchsorted(keys,hi,'right')

@njit(cache=True)
def retrieve(raw,keys,pos,dense,one,zero,hist,used):
    p=zero.copy(); laws=np.empty((3,256),np.float64); support=np.zeros(3,np.float64)
    if used>=1:
        c=one[hist[used-1]].astype(np.float64);p=(c+8*p)/(c.sum()+8)
    if used>=2:
        c=dense[int(hist[used-2])*256+int(hist[used-1])].astype(np.float64)
        p=(c+12*p)/(c.sum()+12);support[0]=c.sum()
    laws[0]=p
    key=np.uint64(0)
    for j in range(min(8,used)):
        key|=np.uint64(hist[used-1-j])<<np.uint64(56-8*j)
    for n in range(3,min(8,used)+1):
        lo,hi=interval(keys,key,n);count=hi-lo
        if count:
            c=np.zeros(256,np.float64); k=min(count,512)
            for j in range(k):
                at=int(pos[lo+(j*count)//k])+8
                weight=1.
                if n==8:
                    extra=0
                    while extra<min(56,used-8,at-8) and hist[used-9-extra]==raw[at-9-extra]:extra+=1
                    weight=1.+min(32.,float(extra)*2.)
                c[raw[at]]+=weight
            p=(c+6*p)/(c.sum()+6)
        if n<=5:support[1]=count
        else:support[2]=count
        if n==5:laws[1]=p
    if used<5:laws[1]=p
    laws[2]=p
    return laws,support

@njit(cache=True)
def scan(x,raw,keys,pos,dense,one,zero,old):
    hist,used,phase,prefix,dist,support=old
    hist=hist.copy();dist=dist.copy();support=support.copy()
    f=np.empty((len(x),3,3),np.float32)
    for t in range(len(x)):
        if phase==0:dist,support=retrieve(raw,keys,pos,dense,one,zero,hist,used)
        width=1<<(8-phase);lo=prefix*width;mid=lo+width//2;hi=lo+width
        for e in range(3):
            a=dist[e,lo:mid].sum();b=dist[e,mid:hi].sum();q=min(1-1e-7,max(1e-7,b/(a+b)))
            f[t,e,0]=math.log(q/(1-q));f[t,e,1]=math.log1p(support[e])/16.
            f[t,e,2]=math.log(max(a+b,1e-20))/16.
        prefix=2*prefix+int(x[t]);phase+=1
        if phase==8:
            if used==64:
                for j in range(63):hist[j]=hist[j+1]
                hist[63]=prefix
            else:hist[used]=prefix;used+=1
            phase=prefix=0
    return f,(hist,used,phase,prefix,dist,support)

class Transport:
    """Stable-order sorted transport index with persistent read-only mmap cache."""
    ARRAY_NAMES = ("records", "dense", "one", "zero")
    FORMAT = 3

    def __init__(self, raw, cache_dir=None, cache_key=None):
        self.raw = np.ascontiguousarray(raw, dtype=np.uint8)
        assert 8 < len(self.raw) < 2**32
        self.cache_hit = False
        cache = Path(cache_dir) if cache_dir else None
        manifest = cache / "manifest.json" if cache else None
        expected = {"format": self.FORMAT, "cache_key": cache_key,
                    "raw_bytes": int(len(self.raw))}
        if cache and manifest.exists():
            try:
                saved = json.loads(manifest.read_text())
                complete = all((cache / (name + ".npy")).is_file()
                               for name in self.ARRAY_NAMES)
                if saved == expected and complete:
                    for name in self.ARRAY_NAMES:
                        setattr(self, name, np.load(cache / (name + ".npy"), mmap_mode="r"))
                    self.cache_hit = True
            except (OSError, ValueError, json.JSONDecodeError):
                self.cache_hit = False
        if not self.cache_hit:
            records, dense = build_index(self.raw)
            # Position is the stable tie-break, preserving original corpus order.
            records.sort(order=("key", "pos"), kind="quicksort")
            one = dense.reshape(256,256,256).sum(axis=0,dtype=np.uint64)
            zero = np.bincount(self.raw,minlength=256).astype(np.float64)+.5
            zero /= zero.sum()
            if cache:
                cache.mkdir(parents=True,exist_ok=True)
                arrays={"records":records,"dense":dense,"one":one,"zero":zero}
                for name,value in arrays.items():
                    tmp=cache/(name+".tmp.npy")
                    np.save(tmp,value)
                    os.replace(tmp,cache/(name+".npy"))
                manifest.write_text(json.dumps(expected,sort_keys=True))
                for name in self.ARRAY_NAMES:
                    setattr(self,name,np.load(cache/(name+".npy"),mmap_mode="r"))
                del arrays,records,dense,one,zero
            else:
                self.records,self.dense=records,dense
                self.one,self.zero=one,zero
        self.keys = self.records["key"]
        self.pos = self.records["pos"]
        for value in (self.raw,self.records,self.keys,self.pos,self.dense,self.one,self.zero):
            value.flags.writeable=False

    def read(self,x,state=None):
        if state is None:
            state=tuple((np.zeros(64,np.uint8),0,0,0,np.full((3,256),1/256.),np.zeros(3)) for _ in range(len(x)))
        rows=[scan(b,self.raw,self.keys,self.pos,self.dense,self.one,self.zero,s)
              for b,s in zip(x.contiguous().numpy(),state)]
        return torch.from_numpy(np.stack([v[0] for v in rows])),tuple(v[1] for v in rows)

