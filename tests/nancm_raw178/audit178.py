"""Raw178 integrated lexical transport cache: inference-only parity audit.
Uses original Raw175 law and unchanged parameter names, with cached cumulative
prior and log escape instead of raw prior. Test on frozen Raw172 weights and
a nonzero transport gate; no training or checkpoint selection.
"""
import argparse,json,math,statistics,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from audit128 import fixtures
from audit129 import corpus
from audit133 import Lexicon
from audit157 import parity
from audit175 import Trie,Transport
from train115 import digest

class CachedTransport(Transport):
    def core(self,x,state=None,remote=True):
        z,st,r,lp,base=super(Transport,self).core(x,None if state is None else state[:13],remote)
        B,T=x.shape
        if state is None:
            c0=z.new_zeros(B,self.trie175.n+1,dtype=torch.float64)
            escape0=z.new_zeros(B,dtype=torch.float64)
            e0=z.new_zeros(B,dtype=torch.float64)
            prev=z.new_full((B,256),-math.log(256),dtype=torch.float64)
            node=torch.zeros(B,dtype=torch.long,device=x.device)
        else:c0,escape0,e0,prev,node=state[13:]
        boundary=~self.letters[x]
        ix=torch.arange(1,T+1,device=x.device)[None].expand(B,T)
        last=torch.where(boundary,ix,0).cummax(1).values
        # One distribution per observed delimiter, not per byte.
        bz=z[boundary]
        q=self.wordhead(bz).double().softmax(-1)[:,1:]*self.gate175(bz).double().sigmoid()
        if self.mode175=='shuffled':q=q.roll(137,-1)
        if len(q):
            cumulative=torch.cat((c0,F.pad(q.cumsum(-1),(1,0))),0)
            escape=torch.cat((escape0,(1-q.sum(-1)).clamp_min(1e-15).log()),0)
        else:
            cumulative=c0
            escape=escape0
        lut=torch.zeros_like(x)
        lut[boundary]=torch.arange(B,B+len(q),device=x.device)
        row=torch.cat((torch.arange(B,device=x.device)[:,None],lut),1).gather(1,last)
        nodes=self.trie175.walk(x,node)
        # Sorted prefix ranges give exact next-letter and termination mass.
        lo=self.trie175.lo[nodes];hi=self.trie175.hi[nodes]
        mass=(cumulative[row[...,None],hi]-cumulative[row[...,None],lo]).clamp_min(0.)
        prefix=mass.sum(-1)
        native=base.double().log_softmax(-1)
        past=torch.cat((prev[:,None],native[:,:-1]),1)
        observed=past.gather(-1,x[...,None]).squeeze(-1).masked_fill(boundary,0.)
        sums=F.pad(observed.cumsum(1),(1,0))
        evidence=sums[:,1:]-sums.gather(1,last)+torch.where(last==0,e0[:,None],0.)
        # Escape includes class zero and the (1-alpha) native mass.
        logb=escape[row]+evidence
        weight=torch.sigmoid(prefix.clamp_min(1e-300).log()-logb)
        weight=torch.where(prefix>0,weight,0.)
        cond=mass/prefix.clamp_min(1e-300)[...,None]
        wordlaw=torch.zeros_like(native)
        wordlaw[...,self.letters175]=cond[...,:52]
        wordlaw[...,self.other175]=cond[...,52:]*native[...,self.other175].softmax(-1)
        law=((1-weight[...,None])*native.exp()+weight[...,None]*wordlaw).clamp_min(1e-300).log().to(base.dtype)
        if self.mode175=='disabled':law=base
        # No whole-vocabulary copy during letter-only incremental calls.
        cnext=cumulative[row[:,-1]] if len(q) else c0
        enext=escape[row[:,-1]] if len(q) else escape0
        return z,(*st,cnext,enext,evidence[:,-1],native[:,-1],nodes[:,-1]),r,lp,law

@torch.no_grad()
def compare(old,new,x):
    ref=old(x);got=new(x)
    torch.testing.assert_close(ref,got,rtol=2e-5,atol=5e-6)
    if new.mode175!='disabled':
        torch.testing.assert_close(got.double().exp().sum(-1),torch.ones_like(got[...,0],dtype=torch.float64),rtol=1e-5,atol=2e-6)
    # No dependence on future suffix; both models take arbitrary chunks.
    split=[1,13,7,31,2,19]
    states=[None,None];outs=[[],[]];start=0;step=0
    while start<x.shape[1]:
        n=split[step%len(split)];b=x[:,start:start+n]
        for j,m in enumerate((old,new)):
            _,states[j],_,_,law=m.core(b,states[j]);outs[j].append(law)
        start+=n;step+=1
    a,b=map(lambda v:torch.cat(v,1),outs)
    torch.testing.assert_close(a,b,rtol=3e-4,atol=7e-5)
    torch.testing.assert_close(got,b,rtol=3e-4,atol=7e-5)
    for a,b in zip(states[0][:13],states[1][:13]):torch.testing.assert_close(a,b,rtol=3e-4,atol=7e-5)
    torch.testing.assert_close(F.pad(states[0][13].cumsum(-1),(1,0)),states[1][13],rtol=1e-5,atol=2e-7)
    torch.testing.assert_close((1-states[0][13].sum(-1)).clamp_min(1e-15).log(),states[1][14],rtol=1e-5,atol=2e-7)
    return float((ref-got).abs().max())

@torch.no_grad()
def timed(net,seq):
    # Actual native core, identical observed bytes; no greedy trajectory drift.
    _,st,_,_,_=net.core(seq[:,:128])
    t=time.perf_counter()
    for k in range(128,seq.shape[1]):
        _,st,_,_,_=net.core(seq[:,k:k+1],st)
    return (time.perf_counter()-t)/(seq.shape[1]-128)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(17801)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw172Diagnostic'
    chunks,_,tm=corpus(a.books,6000000);rows,dm=fixtures(a.books)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==ck['native158']['words']
    state=ck['native172']['variants']['control']['state'];trie=Trie(lex.words)
    old=Transport(len(lex.words),trie);new=CachedTransport(len(lex.words),trie)
    missing=old.load_state_dict(state,strict=False)
    assert not missing.unexpected_keys and set(missing.missing_keys)=={'gate175.weight','gate175.bias'}
    # Gate deliberately exercises appreciable lexical mass, not trained Raw175.
    with torch.no_grad():old.gate175.bias.fill_(-.7);old.gate175.weight.normal_(0,.015)
    new.load_state_dict(old.state_dict());old.eval().requires_grad_(False);new.eval().requires_grad_(False)
    x=torch.tensor([list((b'The river rose. Xylophonic zzzword. '+bytes([255,0,128]))*8)]*3)
    diffs={}
    for mode in ('correct','shuffled','disabled'):
        old.mode175=new.mode175=mode;diffs[mode]=compare(old,new,x)
    old.mode175=new.mode175='correct';parity(new)
    # Real held-out histories and continuations, never used for fitting.
    raw=[r['context']+r['target'] for r in rows[:8]]
    seq=torch.tensor([list(v[:384]) for v in raw]);assert seq.shape==(8,384)
    diffs['real']=compare(old,new,seq)
    print('RAW178_INTEGRATED_PARITY '+json.dumps(dict(diffs=diffs,causal=True,chunk=True,normalized=True,checkpoint_unchanged=True)),flush=True)
    times=[]
    for B in (1,4,8):
        s=seq[:B];timed(old,s[:,:160]);timed(new,s[:,:160])
        a0=[];a1=[]
        for k in range(3):
            if k%2==0:a0.append(timed(old,s));a1.append(timed(new,s))
            else:a1.append(timed(new,s));a0.append(timed(old,s))
        p,q=statistics.median(a0),statistics.median(a1)
        rec=dict(batch=B,bytes_per_stream=256,old_ms_per_step=1000*p,new_ms_per_step=1000*q,speedup=p/q,
            old_bytes_per_second=B/p,new_bytes_per_second=B/q)
        times.append(rec);print('RAW178_INTEGRATED_SPEED '+json.dumps(rec),flush=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,diffs=diffs,times=times,training=False,promotion=False,
        gate='synthetic_nonzero_on_frozen_parent'),indent=2,allow_nan=False))
if __name__=='__main__':main()
