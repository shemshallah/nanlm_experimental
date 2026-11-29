"""Raw149: reciprocal signed byte-word field; exact inherited rollback.
The byte->word message uses only bytes before the current word begins.
The resulting word distribution also conditions the original spelling field.
Freeze both inherited fields; preserve every inherited optimizer state.
"""
import argparse,json
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import batch
from audit128 import fixtures,run,word_search
from audit129 import corpus,Suffix
from audit131 import WORD
from audit132 import ContextWords
from audit133 import Lexicon
from audit137 import bounded_search
from audit148 import Subword,Bridge,Integrated,spelling,recover
from train115 import digest

class ReturnField(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(96,192)
        self.exchange=nn.Linear(192,192,bias=False)
        self.norm=nn.LayerNorm(192)
        self.out=nn.Linear(192,192,bias=False)
        nn.init.zeros_(self.out.weight)
    def forward(self,local):
        v=self.project(local)
        w=self.exchange.weight
        w=w/w.abs().sum(-1,keepdim=True).clamp_min(1.)
        p,n=(v+.5*F.linear(v.tanh(),w)).chunk(2,-1)
        s=self.norm(torch.cat((p.tanh()*torch.sigmoid(p-n),n.tanh()*torch.sigmoid(n-p)),-1))
        return self.out(s).tanh()

class Reciprocal:
    def __init__(self,learn,sub,ret,scale):
        self.parent=learn;self.lex=learn.lex;self.field=learn.field
        self.sub=sub;self.ret=ret;self.scale=scale
    def state(self,raw):
        h,p=self.parent.state(raw)
        boundary=raw[:-len(p)] if p else raw
        return (h,tuple(spelling(boundary))),p
    @lru_cache(maxsize=4096)
    @torch.no_grad()
    def distribution(self,context):
        h,x=context
        if not self.scale:return self.parent.distribution(h)
        z=self.field(torch.tensor([h]))
        local=self.sub.gru(self.sub.embed(torch.tensor([x])))[0][:,-1]
        r=F.linear(self.ret(local),self.field.read.weight)
        return (z+self.scale*r).double().softmax(-1)[0].numpy()
    def law(self,raw,base):
        if not self.scale:return self.parent.law(raw,base)
        # Reuse inherited normalized open-vocabulary transport unchanged.
        return self.parent.__class__.law(self,raw,base)
    def candidates(self,raw,n=48):
        if not self.scale:return self.parent.candidates(raw,n)
        return self.parent.__class__.candidates(self,raw,n)

@torch.no_grad()
def features(learn,sub,raws):
    h=[];x=[]
    for raw in raws:
        a,p=learn.state(raw)
        assert not p
        h.append(a);x.append(spelling(raw))
    z=learn.field(torch.tensor(h))
    local=sub.gru(sub.embed(torch.tensor(x)))[0][:,-1]
    return z,local

class Training:
    def __init__(self,chunks):
        self.chunks=chunks
        self.pos=[np.fromiter((m.start() for m in WORD.finditer(c) if m.start()>=64),np.int32) for c in chunks]
        self.valid=[i for i,v in enumerate(self.pos) if len(v)]
        assert self.valid
    def sample(self,rng,lex,n):
        raws=[];ys=[]
        for i in rng.choice(self.valid,n):
            c=self.chunks[i];at=int(rng.choice(self.pos[i]));m=WORD.match(c,at)
            raws.append(c[max(0,at-512):at]);ys.append(lex.ids.get(m.group(),0))
        return raws,torch.tensor(ys)

@torch.no_grad()
def panel(learn,sub,ret,rows):
    raws=[];ys=[];keys=[]
    for h,t,key,*_ in rows:
        raw=h+t
        for m in WORD.finditer(raw):
            if m.start()<len(h) or m.end()>=len(raw):continue
            if m.start()==0 or raw[m.start()-1] in b'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ':continue
            raws.append(raw[:m.start()]);ys.append(learn.lex.ids.get(m.group(),0));keys.append(key)
    assert len(set(keys))>1
    zz=[];ll=[]
    for i in range(0,len(raws),128):
        z,l=features(learn,sub,raws[i:i+128]);zz.append(z);ll.append(l)
    z=torch.cat(zz);l=torch.cat(ll);y=torch.tensor(ys)
    other=[]
    for j in range(len(y)):
        k=(j+len(y)//2)%len(y)
        while keys[k]==keys[j]:k=(k+1)%len(y)
        other.append(k)
    def measure(v):
        rank=v[:,1:].topk(5).indices+1
        return dict(ce=float(F.cross_entropy(v,y)),top1=int((rank[:,0]==y).sum()),
            top5=int((rank==y[:,None]).any(-1).sum()),n=len(y),known=int((y!=0).sum()))
    return dict(base=measure(z),correct=measure(z+F.linear(ret(l),learn.field.read.weight)),
        unrelated=measure(z+F.linear(ret(l[other]),learn.field.read.weight)))

def make(args,learn,sub,ret,scale,strength,weight):
    rw=Reciprocal(learn,sub,ret,scale)
    ar=list(args);ar[5]=rw
    # Disabled return path keeps even the original Bridge context cache semantics.
    bridge=Bridge(rw if scale else learn,sub)
    return Integrated(*ar,bridge=bridge,strength=strength,weight148=weight),rw

@torch.no_grad()
def cal_score(model,cal):
    loss=0.;n=0
    for i in range(0,len(cal),8):
        rr=cal[i:i+8];x,y,p=batch(rr);z=model(x,p).double()
        v=y>=0
        loss+=float(F.cross_entropy(z[v],y[v],reduction='sum'))/np.log(2);n+=int(v.sum())
    return loss/n

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=2048);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(14900);rng=np.random.default_rng(14901)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw148'
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {v['sha256'] for v in tm}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);expert=Suffix(chunks);words=ContextWords(chunks)
    raw145=dict(ck,architecture='Raw145')
    _,args,learn=recover(raw145,lex,expert,words)
    sc=ck['subword148'];sub=Subword().eval().requires_grad_(False);sub.load_state_dict(sc['state'])
    ret=ReturnField();opt=torch.optim.AdamW(ret.parameters(),lr=.001,weight_decay=.01)
    train=Training(chunks);trace=[]
    for i in range(a.steps):
        raw,y=train.sample(rng,lex,64);z,local=features(learn,sub,raw)
        r=F.linear(ret(local),learn.field.read.weight)
        v=z+r
        # Word-level objective plus modest retention to prevent overwhelming
        # the inherited signed distribution on ambiguous local evidence.
        ce=F.cross_entropy(v,y);keep=F.kl_div(v.log_softmax(-1),z.softmax(-1),reduction='batchmean')
        loss=ce+.08*keep
        opt.zero_grad();assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(ret.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i==0 or (i+1)%256==0 or i+1==a.steps:
            rec=dict(step=i+1,ce=float(ce.detach()),retain=float(keep.detach()))
            trace.append(rec);print('RAW149_TRACE '+json.dumps(rec),flush=True)
    ret.eval().requires_grad_(False)
    strength=ck['recurrence144']['strength'];weight=sc['weight']
    parent=Integrated(*args,bridge=Bridge(learn,sub),strength=strength,weight148=weight)
    grid=[]
    for s in (0.,.125,.25,.5,1.):
        m,_=make(args,learn,sub,ret,s,strength,weight)
        grid.append(dict(scale=s,bpb=cal_score(m,cal)))
    best=min(grid,key=lambda r:(r['bpb'],r['scale']))
    scale=best['scale'] if best['bpb']<grid[0]['bpb']-.002 else 0.
    print('RAW149_CAL '+json.dumps(dict(grid=grid,selected=scale)),flush=True)
    zero,_=make(args,learn,sub,ret,0.,strength,weight)
    candidate,_=make(args,learn,sub,ret,max(scale,.125),strength,weight)
    with torch.no_grad():
        for r in rows[:5]:
            h=r['context'];t=r['target'][:32];x,y,n=batch([(h,t,'','')])
            assert torch.equal(zero(x,n),parent(x,n))
            law=candidate(x,n).double().softmax(-1);st,an,q=candidate.prefill(h)
            for j,b in enumerate(t):
                np.testing.assert_allclose(q,law[0,len(h)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-6
                st,q=candidate.advance(st,an,b)
        x,y,n=batch([(b'User: Color?\\nAssistant: ',b'Blue.','a','chat')])
        assert torch.equal(candidate(x,n),parent(x,n))
    model,rw=make(args,learn,sub,ret,scale,strength,weight)
    controls=panel(learn,sub,ret,[(r['context'],r['target'],r['book'],'dev') for r in rows])
    print('RAW149_CONTROL '+json.dumps(controls),flush=True)
    results={};cert={}
    for label,m,l in [('raw148',parent,learn),('reciprocal149',model,rw)]:
        results[label]=run(m,rows)
        rec=[]
        for r in rows:
            h=r['context'];seed=set(word_search(m,h))|set(words.candidates(h,32))|set(l.candidates(h,32))
            f=bounded_search(m,h,budget=1024,seed=sorted(seed));rank=f['words']
            rec.append(dict(book=r['book'],target=r['word'].decode(),known=r['word'] in lex.ids,
                certified=bool(f['certified']),top1=bool(rank and rank[0]==r['word']),top5=r['word'] in rank))
        cert[label]=dict(n=len(rec),records=rec,summary={k:sum(v[k] for v in rec) for k in ('certified','top1','top5')})
        print('RAW149_CERT '+json.dumps(dict(model=label,**cert[label]['summary'])),flush=True)
    assert digest(a.parent)==sha
    assert all(int(opt.state[p]['step'])==a.steps for p in ret.parameters())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(ck);payload.update(architecture='Raw149',parent_sha256=sha,
        return149=dict(state=ret.state_dict(),optimizer=opt.state_dict(),steps=a.steps,scale=scale),promotion=False)
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,scale=scale,grid=grid,trace=trace,control=controls,
        results=results,certified=cert,train_manifest=tm,dev_manifest=dm,causal_parity=True,chat_exact=True,
        rollback=True,promotion=False),indent=2,allow_nan=False))
    print('RAW149_FINAL '+json.dumps(dict(scale=scale,steps=a.steps,promotion=False)),flush=True)
if __name__=='__main__':main()
