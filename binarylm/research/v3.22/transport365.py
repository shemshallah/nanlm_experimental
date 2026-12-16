"""v3.65: immutable long-context associative transport and learned law fusion.
Raw bytes are groups of eight bits, not learned or external text tokens.
Every returned binary law is emitted before the corresponding bit is read.
"""
import math
import json
import os
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from numba import njit

BASE=('native','adaptive','contextual5','calibrated_small','calibrated_large','global3','contextual3')
NEX=3
DISJOINT_CANDIDATE_BUDGET=16384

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
    long12_support=0.
    for n in range(3,min(8,used)+1):
        lo,hi=interval(keys,key,n);count=hi-lo
        if count:
            c=np.zeros(256,np.float64); k=min(count,512)
            for j in range(k):
                at=int(pos[lo+(j*count)//k])+8
                weight=1.
                if n==8:
                    # The 8-byte bucket is reweighted by exact continuation
                    # agreement over the preceding context. Four extra bytes
                    # constitute a 12-byte match; longer agreement earns a
                    # bounded bonus rather than allowing one match to dominate.
                    extra=0
                    while extra<min(56,used-8,at-8) and hist[used-9-extra]==raw[at-9-extra]:extra+=1
                    if extra>=4:
                        long12_support+=1.
                        weight=1.+min(32.,float(extra)*2.)
                        weight*=1.+min(3.,float(extra-4)*0.25)
                    else:
                        weight=0.25
                c[raw[at]]+=weight
            p=(c+6*p)/(c.sum()+6)
        if n<=5:support[1]=count
        elif n==8:support[2]=long12_support
        else:support[2]=count
        if n==5:laws[1]=p
    if used<5:laws[1]=p
    laws[2]=p
    return laws,support

@njit(cache=True)
def retrieve_disjoint(raw,keys,pos,hist,used,before):
    """Past-only 8-byte discovery with disjoint shells and independent neighborhoods.

    The transport prior is uniform: global unigram/bigram tables are deliberately
    not consulted because they contain future-corpus counts during training.
    Each 4096-byte temporal bucket contributes at most one past occurrence,
    chosen by its longest verified suffix.
    """
    parent=np.full(256,1.0/256.0,np.float64)
    laws=np.empty((3,256),np.float64)
    support=np.zeros(3,np.float64)
    for tier in range(3):
        laws[tier]=parent
    if used<8:
        return laws,support
    key=np.uint64(0)
    for j in range(8):
        key|=np.uint64(hist[used-1-j])<<np.uint64(56-8*j)
    lo,hi=interval(keys,key,8)
    counts=np.zeros((3,256),np.float64)
    current_bucket=-1
    best_tier=-1
    best_byte=0
    # Bound worst-case repetitive-key work. Records are sorted by (key,pos),
    # so deterministic rank-stratified sampling spans the full historical
    # occurrence range while preserving chronological order. Below the cap,
    # this is exactly the original exhaustive scan.
    # Causal eligibility MUST precede the cap. Because positions are sorted
    # within each key bucket, binary-search the first occurrence at/after the
    # query boundary, then stratify only over the eligible historical prefix.
    # Otherwise future entries can consume the sampling budget and erase
    # useful past evidence on repeated keys.
    eligible_count=np.searchsorted(pos[lo:hi],before-8,'left')
    sampled_count=min(eligible_count,DISJOINT_CANDIDATE_BUDGET)
    for j in range(sampled_count):
        rank=(j*eligible_count)//sampled_count
        at=int(pos[lo+rank])+8
        if at>=before:
            continue
        extra=0
        limit=min(8,used-8,at-8)
        while extra<limit and hist[used-9-extra]==raw[at-9-extra]:
            extra+=1
        tier=0
        if extra>=8:
            tier=2
        elif extra>=4:
            tier=1
        bucket=at//4096
        if bucket!=current_bucket:
            if best_tier>=0:
                counts[best_tier,best_byte]+=1.0
            current_bucket=bucket
            best_tier=tier
            best_byte=raw[at]
        elif tier>best_tier:
            best_tier=tier
            best_byte=raw[at]
    if best_tier>=0:
        counts[best_tier,best_byte]+=1.0
    for tier in range(3):
        total=counts[tier].sum()
        support[tier]=total
        if total>0.0:
            parent=(counts[tier]+6.0*parent)/(total+6.0)
        laws[tier]=parent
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


@njit(cache=True)
def scan_disjoint(x,raw,keys,pos,old,before_start):
    hist,used,phase,prefix,dist,support,clock=old
    hist=hist.copy();dist=dist.copy();support=support.copy()
    f=np.empty((len(x),3,3),np.float32)
    for t in range(len(x)):
        if phase==0:
            dist,support=retrieve_disjoint(
                raw,keys,pos,hist,used,before_start+clock
            )
        width=1<<(8-phase);lo=prefix*width;mid=lo+width//2;hi=lo+width
        for e in range(3):
            a=dist[e,lo:mid].sum();b=dist[e,mid:hi].sum()
            q=min(1-1e-7,max(1e-7,b/(a+b)))
            f[t,e,0]=math.log(q/(1-q))
            f[t,e,1]=math.log1p(support[e])/16.
            f[t,e,2]=math.log(max(a+b,1e-20))/16.
        prefix=2*prefix+int(x[t]);phase+=1
        if phase==8:
            if used==64:
                for j in range(63):hist[j]=hist[j+1]
                hist[63]=prefix
            else:
                hist[used]=prefix;used+=1
            phase=prefix=0
            clock+=1
    return f,(hist,used,phase,prefix,dist,support,clock)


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
              for b,s in zip(x.detach().to("cpu").contiguous().numpy(),state)]
        return torch.from_numpy(np.stack([v[0] for v in rows])),tuple(v[1] for v in rows)

    def read_disjoint(self,x,state=None,before=None,seed_history=False):
        """Read repaired byte laws with a strict per-stream-position past cutoff.

        before gives the byte boundary at the start of each stream. A
        checkpointed byte clock advances it across calls/chunks. If omitted,
        all indexed corpus bytes are treated as historical (validation mode).
        seed_history optionally initializes a new training stream from its
        preceding 64 raw bytes; validation streams should leave it false.
        """
        if before is None:
            before=np.full(len(x),len(self.raw),dtype=np.int64)
        before=np.asarray(before,dtype=np.int64)
        if before.shape!=(len(x),) or np.any(before<0):
            raise ValueError("before must provide one nonnegative byte boundary per batch item")
        if state is None:
            initial=[]
            for offset in before:
                hist=np.zeros(64,np.uint8);used=0
                if seed_history:
                    end=min(int(offset),len(self.raw))
                    seed=np.asarray(self.raw[max(0,end-64):end],dtype=np.uint8)
                    used=len(seed);hist[:used]=seed
                initial.append((hist,used,0,0,np.full((3,256),1/256.),np.zeros(3),0))
            state=tuple(initial)
        rows=[scan_disjoint(b,self.raw,self.keys,self.pos,s,int(o))
              for b,s,o in zip(x.detach().to("cpu").contiguous().numpy(),state,before)]
        return torch.from_numpy(np.stack([v[0] for v in rows])),tuple(v[1] for v in rows)

class DisjointTransportView:
    """Read-only view selecting disjoint-shell laws over an existing index."""
    def __init__(self, transport):
        self.base=transport
    def __getattr__(self,name):
        return getattr(self.base,name)
    def read(self,x,state=None,before=None,seed_history=False):
        return self.base.read_disjoint(x,state,before=before,seed_history=seed_history)


class HybridDisjointTransportView:
    """Diagnostic pooled adapter; changes the incumbent Fusion input law.

    Keep legacy short/mid evidence lanes byte-for-byte unchanged. Replace only
    the legacy long lane with a support-weighted pool of repaired disjoint
    8-11, 12-15, and 16-byte shells. The returned [B,T,3,3] feature tensor
    retains the original Fusion input shape but not its learned distribution.
    """
    preserves_incumbent = False
    def __init__(self, transport):
        self.base = transport

    def __getattr__(self, name):
        return getattr(self.base, name)

    def read(self, x, state=None, before=None, seed_history=False):
        if state is None:
            legacy_state = repaired_state = None
        else:
            if not isinstance(state, (tuple, list)) or len(state) != 2:
                raise ValueError("hybrid transport state must contain legacy and repaired states")
            legacy_state, repaired_state = state

        legacy, next_legacy = self.base.read(x, legacy_state)
        repaired, next_repaired = self.base.read_disjoint(
            x, repaired_state, before=before, seed_history=seed_history
        )
        # Expose all three repaired shells to the next symbiotic controller;
        # never force them through the legacy single-lane pooling adapter.
        self.last_legacy_features = legacy
        self.last_repaired_features = repaired
        # The repaired feature's support channel is log1p(count)/16.
        support = torch.expm1((repaired[..., 1] * 16.0).clamp(0.0, 20.0))
        total = support.sum(-1)
        weights = support / total.unsqueeze(-1).clamp_min(1e-12)
        pooled_odds = (weights * repaired[..., 0]).sum(-1)
        has_repaired_evidence = total > 0.0

        # Preserve the old short and mid lanes exactly. Only the long lane is
        # replaced; when repaired evidence is absent, fall back to the exact
        # legacy long lane so the incumbent remains a safe cold-start path.
        features = legacy.clone()
        features[..., 2, 0] = torch.where(
            has_repaired_evidence, pooled_odds, legacy[..., 2, 0]
        )
        features[..., 2, 1] = torch.where(
            has_repaired_evidence, torch.log1p(total) / 16.0, legacy[..., 2, 1]
        )
        # Lane 2 feature 2 is the normalized law mass and remains the legacy
        # value (normally zero), preserving its original calibration meaning.
        return features, (next_legacy, next_repaired)


class HybridParallelDisjointTransportView:
    """Parallel repaired retrieval that leaves incumbent Fusion inputs untouched.

    The original Transport.read result is returned byte-for-byte. Repaired
    shells are exposed separately for an outer symbiotic sidecar; they never
    replace or pool into any legacy lane.
    """
    preserves_incumbent = True
    def __init__(self, transport, before_start=None, seed_history=None,
                 positions_are_source_offsets=False):
        self.base = transport
        self.before_start = None if before_start is None else int(before_start)
        self.positions_are_source_offsets = bool(positions_are_source_offsets)
        if self.before_start is not None and not self.positions_are_source_offsets:
            raise ValueError(
                "before_start is a source-corpus offset; set "
                "positions_are_source_offsets=True only when index positions "
                "preserve those coordinates (never for concatenated/compressed indexes)"
            )
        self.seed_history = (
            self.before_start is not None if seed_history is None else bool(seed_history)
        )
        if self.before_start is not None and self.before_start < 0:
            raise ValueError("before_start must be a nonnegative raw-byte offset")
        self.last_legacy_features = None
        self.last_repaired_features = None

    def __getattr__(self, name):
        return getattr(self.base, name)

    def read(self, x, state=None, before=None, seed_history=None):
        if state is None:
            legacy_state = repaired_state = None
        else:
            if not isinstance(state, (tuple, list)) or len(state) != 2:
                raise ValueError("parallel transport state must contain legacy and repaired states")
            legacy_state, repaired_state = state
        if before is None and self.before_start is not None:
            before = np.full(len(x), self.before_start, dtype=np.int64)
        if seed_history is None:
            seed_history = self.seed_history
        legacy, next_legacy = self.base.read(x, legacy_state)
        repaired, next_repaired = self.base.read_disjoint(
            x, repaired_state, before=before, seed_history=seed_history
        )
        self.last_legacy_features = legacy
        self.last_repaired_features = repaired
        return legacy, (next_legacy, next_repaired)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(len(BASE)+9,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,len(BASE)+NEX+1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():self.net[-1].bias[len(BASE)-1]=2.
    def forward(self,base,f):
        z=base[...,1]-base[...,0];r=f[...,0]
        v=torch.cat((z.clamp(-16,16)/8,torch.stack((r.clamp(-16,16)/8,f[...,1],f[...,2]),-1).flatten(-2)),-1)
        gate=self.net(v);weights=gate[...,:-1].log_softmax(-1)
        retrieval=torch.stack((F.logsigmoid(-r),F.logsigmoid(r)),-1)
        laws=torch.cat((base,retrieval),-2)
        p=torch.logsumexp(laws+weights[...,None],-2);odds=p[...,1]-p[...,0]+2*gate[...,-1].tanh()
        return torch.stack((F.logsigmoid(-odds),F.logsigmoid(odds)),-1)

class Integrated(nn.Module):
    def __init__(self,base,transport,fusion):
        super().__init__();self.base=base;self.transport=transport;self.fusion=fusion
        self.names=base.names+('transport_short','transport_mid','transport_long','transport365')
        self.mode='transport365';self.generated=False
    @torch.no_grad()
    def forward(self,x,s=None):
        self.base.generated=self.generated;self.base.mode='contextual3'
        _,q=self.base(x,None if s is None else s[:-1]);f,t=self.transport.read(x,None if s is None else s[-1])
        # Prediction-time retrieval support/coverage features for outer arbitration.
        self.last_transport_features=f
        self.last_legacy_transport_features=getattr(self.transport,"last_legacy_features",f)
        self.last_repaired_transport_features=getattr(self.transport,"last_repaired_features",None)
        self.last_transport_parallel_safe=bool(getattr(self.transport,"preserves_incumbent",True))
        base=torch.stack([self.base.last_laws[k] for k in BASE],-2)
        device=next(self.fusion.parameters()).device
        lp=self.fusion(base.to(device),f.to(device)).cpu()
        z=f[...,0];ret=torch.stack((F.logsigmoid(-z),F.logsigmoid(z)),-1)
        self.last_laws=dict(self.base.last_laws)
        self.last_laws.update(zip(self.names[-4:],(*ret.unbind(-2),lp)))
        return self.last_laws[self.mode],(*q,t)

@torch.no_grad()
def collect(base,transport,x,chunk):
    base.mode='contextual3';base.generated=False;s=t=None;bs=[];fs=[]
    for b in x.split(chunk,dim=1):
        _,s=base(b,s);f,t=transport.read(b,t);fs.append(f);bs.append(torch.stack([base.last_laws[k] for k in BASE],-2))
    return torch.cat(bs,1),torch.cat(fs,1),x

def fit(rows,device):
    torch.manual_seed(36501);m=Fusion().to(device);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
    b,f,x=(torch.cat([r[i] for r in rows],1).flatten(0,1).to(device) for i in range(3))
    rng=torch.Generator().manual_seed(36502)
    for epoch in range(12):
        for ids in torch.randperm(len(x),generator=rng).split(2048):
            ids=ids.to(device);lp=m(b[ids],f[ids]);loss=-lp.gather(-1,x[ids,None]).mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    m.eval();m.requires_grad_(False);return m

def self_test():
    torch.set_num_threads(1);rng=np.random.default_rng(9)
    raw=np.tile(np.frombuffer(b'raw binary memory is causal. ',np.uint8),500)
    t=Transport(raw);x=torch.tensor(np.unpackbits(raw[:100]),dtype=torch.long)[None]
    f,s=t.read(x);g,u=t.read(x[:,:117]);h,v=t.read(x[:,117:],u)
    assert torch.equal(f,torch.cat((g,h),1));alt=x.clone();alt[:,213:]^=1
    assert torch.equal(f[:,:214],t.read(alt)[0][:,:214]);assert torch.equal(f,t.read(x)[0])
    assert all(not a.flags.writeable for a in (t.raw,t.keys,t.pos,t.dense,t.one,t.zero))
    with tempfile.TemporaryDirectory() as cache:
        first=Transport(raw,cache_dir=cache,cache_key="cache-self-test")
        second=Transport(raw,cache_dir=cache,cache_key="cache-self-test")
        assert not first.cache_hit and second.cache_hit
        cached_law,_=second.read(x)
        assert torch.equal(f,cached_law)
    fd,sd=t.read_disjoint(x)
    fa,sa=t.read_disjoint(x[:,:117])
    fb,sb=t.read_disjoint(x[:,117:],sa)
    assert torch.equal(fd,torch.cat((fa,fb),1))
    assert torch.isfinite(fd).all()
    hist=np.zeros(64,np.uint8);hist[:64]=raw[:64]
    laws,support=retrieve_disjoint(t.raw,t.keys,t.pos,hist,64,64)
    assert np.isfinite(laws).all() and np.allclose(laws.sum(-1),1.0,atol=1e-10)
    assert np.isfinite(support).all()
    assert support.sum() > 0
    # Future corpus mutations must not affect a query at byte boundary 64.
    future_changed=raw.copy();future_changed[64:]^=np.uint8(0xA5)
    future_index=Transport(future_changed)
    future_laws,future_support=retrieve_disjoint(
        future_index.raw,future_index.keys,future_index.pos,hist,64,64
    )
    assert np.allclose(laws,future_laws,atol=1e-12)
    assert np.array_equal(support,future_support)
    # Per-stream cutoff and byte clock must survive arbitrary chunk splits.
    cut_x=torch.tensor(np.unpackbits(raw[64:76])[None, :],dtype=torch.long)
    cut_full,cut_state=t.read_disjoint(cut_x,before=[64],seed_history=True)
    cut_left,cut_mid=t.read_disjoint(cut_x[:,:53],before=[64],seed_history=True)
    cut_right,cut_end=t.read_disjoint(cut_x[:,53:],cut_mid,before=[64])
    assert torch.equal(cut_full,torch.cat((cut_left,cut_right),1))
    assert cut_end[0][-1]==12
    # Mutating every indexed byte at/after the final query boundary cannot
    # change any prediction made strictly before that boundary.
    cutoff_changed=raw.copy();cutoff_changed[76:]^=np.uint8(0x5A)
    cutoff_index=Transport(cutoff_changed)
    cutoff_law,_=cutoff_index.read_disjoint(cut_x,before=[64],seed_history=True)
    assert torch.equal(cut_full,cutoff_law)
    # At most one exact 8-byte occurrence per 4096-byte neighborhood.
    assert support.sum() <= len(raw)//4096 + 1
    altered=x.clone();altered[:,213:]^=1
    assert torch.equal(fd[:,:214],t.read_disjoint(altered)[0][:,:214])
    assert torch.isfinite(fd).all()
    assert len(sd)==1
    view=DisjointTransportView(t)
    assert torch.equal(view.read(x)[0],fd)
    print("TRANSPORT365_DISJOINT_SHELL_PASS",flush=True)
    p=torch.tensor(rng.uniform(.1,.9,(1,x.shape[1],len(BASE))),dtype=torch.float32)
    base=torch.stack((torch.log1p(-p),p.log()),-1);m=fit([(base,f,x)],'cpu')
    lp=m(base,f);assert torch.isfinite(lp).all() and (lp.exp().sum(-1)-1).abs().max()<1e-6
    print('TRANSPORT365_SELF_TEST_PASS',float(-lp.gather(-1,x[...,None]).mean()*8/math.log(2)))

if __name__=='__main__':self_test()
