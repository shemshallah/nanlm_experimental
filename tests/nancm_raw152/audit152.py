"""Raw152: remote completed-sentence signed field.
The sentence input excludes the most recent 48 complete words.
All Raw149/150 optimizer histories remain intact. New module only.
Train on book-disjoint TRAIN, choose strength on remote CAL, audit DEV.
"""
import argparse,hashlib,json,re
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
from audit135 import expanded
from audit137 import bounded_search
from audit148 import Bridge,Integrated,spelling
from audit149 import Reciprocal,make,cal_score
from audit150 import restore
from train115 import digest

NS=12
NW=24
HORIZON=4096
STOP=re.compile(rb'[.!?]+(?:["\x27)]*)\s+')

def sentences(raw,lex):
    raw=raw[-HORIZON:]
    words=list(WORD.finditer(raw))
    if len(words)<=48:return ()
    # Cut before the recent 48 words. Discard the leading possibly partial
    # sentence and trailing incomplete sentence. Punctuation heuristic only.
    old=raw[:words[-48].start()]
    ends=[m.end() for m in STOP.finditer(old)]
    if len(ends)<2:return ()
    seq=[]
    for a,b in zip(ends[:-1],ends[1:]):
        w=[lex.inputs.get(m.group().lower(),0) for m in WORD.finditer(old[a:b])]
        if not w:continue
        w=w[-NW:];seq.append(tuple([-1]*(NW-len(w))+w))
    return tuple(seq[-NS:])

def pack(seq):
    empty=tuple([-1]*NW)
    return torch.tensor([(empty,)*(NS-len(v))+v for v in seq],dtype=torch.long)

class SentenceField(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Linear(96,192)
        self.gru=nn.GRUCell(192,192)
        self.exchange=nn.Linear(192,192,bias=False)
        self.norm=nn.LayerNorm(192)
        self.gate=nn.Linear(384,192)
        self.out=nn.Linear(192,192,bias=False)
        nn.init.zeros_(self.out.weight)
    def forward(self,x,embedding,context):
        mask=x>=0
        e=embedding(x.clamp_min(0))*mask[...,None]
        pooled=e.sum(2)/mask.sum(2,keepdim=True).clamp_min(1)
        v=self.project(pooled);h=v.new_zeros((len(x),192))
        for i in range(NS):
            z=self.gru(v[:,i],h)
            h=torch.where(mask[:,i].any(-1,keepdim=True),z,h)
        w=self.exchange.weight
        w=w/w.abs().sum(-1,keepdim=True).clamp_min(1.)
        p,n=(h+.5*F.linear(h.tanh(),w)).chunk(2,-1)
        s=self.norm(torch.cat((p.tanh()*torch.sigmoid(p-n),n.tanh()*torch.sigmoid(n-p)),-1))
        g=torch.sigmoid(self.gate(torch.cat((s,context),-1)))
        return self.out(s*g).tanh()*mask.any(-1).any(-1)[:,None]

class Remote(Reciprocal):
    def __init__(self,learn,sub,ret,scale,sent,amount):
        super().__init__(learn,sub,ret,scale);self.sent=sent;self.amount=amount
    def state(self,raw):
        c,p=super().state(raw)
        boundary=raw[:-len(p)] if p else raw
        return (c,sentences(boundary,self.lex) if self.amount else ()),p
    @lru_cache(maxsize=4096)
    @torch.no_grad()
    def distribution(self,context):
        c,s=context
        if not s or not self.amount:return super().distribution(c)
        h,b=c
        z=self.field(torch.tensor([h]))
        l=self.sub.gru(self.sub.embed(torch.tensor([b])))[0][:,-1]
        z=z+self.scale*F.linear(self.ret(l),self.field.read.weight)
        ctx=z.softmax(-1)@self.field.read.weight
        z=z+self.amount*F.linear(self.sent(pack([s]),self.field.embed,ctx),self.field.read.weight)
        return z.double().softmax(-1)[0].numpy()
    def law(self,raw,base):
        return self.parent.__class__.law(self,raw,base)
    def candidates(self,raw,n=48):
        return self.parent.__class__.candidates(self,raw,n)

def model_for(args,learn,sub,ret,scale,sent,amount,strength,weight):
    if not amount:return make(args,learn,sub,ret,scale,strength,weight)
    remote=Remote(learn,sub,ret,scale,sent,amount)
    ar=list(args);ar[5]=remote
    return Integrated(*ar,bridge=Bridge(remote,sub),strength=strength,weight148=weight),remote

@torch.no_grad()
def features(learn,sub,ret,scale,raws):
    h=[];x=[];ss=[]
    for raw in raws:
        a,p=learn.state(raw);assert not p
        h.append(a);x.append(spelling(raw));ss.append(sentences(raw,learn.lex))
    z=learn.field(torch.tensor(h))
    l=sub.gru(sub.embed(torch.tensor(x)))[0][:,-1]
    z=z+scale*F.linear(ret(l),learn.field.read.weight)
    return z,z.softmax(-1)@learn.field.read.weight,pack(ss)

class Train:
    def __init__(self,chunks):
        self.chunks=chunks
        self.valid=[i for i,c in enumerate(chunks) if len(c)>HORIZON+128]
        self.positions={i:np.fromiter((m.start() for m in WORD.finditer(chunks[i]) if m.start()>=HORIZON),np.int32) for i in self.valid}
        self.valid=[i for i in self.valid if len(self.positions[i])]
        assert self.valid
    def sample(self,rng,lex,n):
        raw=[];y=[]
        for i in rng.choice(self.valid,n):
            c=self.chunks[i];at=int(rng.choice(self.positions[i]));m=WORD.match(c,at)
            raw.append(c[at-HORIZON:at]);y.append(lex.ids.get(m.group(),0))
        return raw,torch.tensor(y)

def remote_rows(root,manifest,seed):
    rows=[];names={r['book']:r for r in manifest}
    for f in sorted(root.rglob('*.txt')):
        if f.stem not in names:continue
        raw=f.read_bytes();rec=names.pop(f.stem)
        assert hashlib.sha256(raw).hexdigest()==rec['sha256']
        raw=re.sub(rb'\s+',b' ',raw)
        if len(raw)<=HORIZON+256:continue
        rng=np.random.default_rng(int(rec['sha256'][16:24],16)^seed)
        for _ in range(2):
            at=int(rng.integers(HORIZON,len(raw)-128))
            rows.append((raw[at-HORIZON:at],raw[at:at+128],f.stem,'remote'))
    assert not names and len(rows)>30
    return rows

@torch.no_grad()
def dataset(learn,sub,ret,scale,rows):
    raw=[];gold=[];books=[]
    for h,t,key,*_ in rows:
        v=h+t
        for m in WORD.finditer(v):
            if m.start()<len(h) or m.end()>=len(v):continue
            r=v[:m.start()]
            if not sentences(r,learn.lex):continue
            raw.append(r);gold.append(learn.lex.ids.get(m.group(),0));books.append(key)
    assert len(set(books))>10
    zs=[];cs=[];xs=[]
    for i in range(0,len(raw),64):
        z,c,x=features(learn,sub,ret,scale,raw[i:i+64]);zs.append(z);cs.append(c);xs.append(x)
    return torch.cat(zs),torch.cat(cs),torch.cat(xs),torch.tensor(gold),books

@torch.no_grad()
def evaluate(sent,learn,data,amount,wrong=False):
    z,c,x,y,keys=data
    if wrong:
        other=[]
        for j in range(len(keys)):
            k=(j+len(keys)//2)%len(keys)
            while keys[k]==keys[j]:k=(k+1)%len(keys)
            other.append(k)
        x=x[other]
    preds=[]
    for zz,cc,xx in zip(z.split(64),c.split(64),x.split(64)):
        preds.append(zz+amount*F.linear(sent(xx,learn.field.embed,cc),learn.field.read.weight))
    p=torch.cat(preds);top=p[:,1:].topk(5).indices+1
    return dict(ce=float(F.cross_entropy(p,y)),top1=int((top[:,0]==y).sum()),
        top5=int((top==y[:,None]).any(-1).sum()),n=len(y),known=int((y!=0).sum()),books=len(set(keys)))

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=2048);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(15200);rng=np.random.default_rng(15201)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture'] in ('Raw149','Raw150')
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);expert=Suffix(chunks);words=ContextWords(chunks)
    args,learn,sub,ret=restore(ck,lex,expert,words)
    sub.requires_grad_(False);ret.requires_grad_(False)
    scale=ck['return149']['scale'];strength=ck['recurrence144']['strength'];weight=ck['subword148']['weight']
    sent=SentenceField();opt=torch.optim.AdamW(sent.parameters(),lr=.0007,weight_decay=.01)
    train=Train(more);trace=[]
    for i in range(a.steps):
        raw,y=train.sample(rng,lex,48);z,c,x=features(learn,sub,ret,scale,raw)
        p=z+F.linear(sent(x,learn.field.embed,c),learn.field.read.weight)
        ce=F.cross_entropy(p,y);keep=F.kl_div(p.log_softmax(-1),z.softmax(-1),reduction='batchmean')
        loss=ce+.08*keep
        opt.zero_grad();assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(sent.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i==0 or (i+1)%256==0 or i+1==a.steps:
            rec=dict(step=i+1,ce=float(ce.detach()),retain=float(keep.detach()))
            trace.append(rec);print('RAW152_TRACE '+json.dumps(rec),flush=True)
    sent.eval().requires_grad_(False)
    remote_cal=remote_rows(a.books,[v for v in tm if v['split']=='calibration'],15201)
    remote_dev=remote_rows(a.books,dm,15202)
    cp=dataset(learn,sub,ret,scale,remote_cal);dp=dataset(learn,sub,ret,scale,remote_dev)
    grid=[dict(amount=s,**evaluate(sent,learn,cp,s)) for s in (0.,.125,.25,.5,1.)]
    best=min(grid,key=lambda v:(v['ce'],v['amount']))
    amount=best['amount'] if best['ce']<grid[0]['ce']-.005 else 0.
    print('RAW152_CAL '+json.dumps(dict(grid=grid,amount=amount)),flush=True)
    ctl=dict(parent=evaluate(sent,learn,dp,0.),correct=evaluate(sent,learn,dp,1.),
        unrelated=evaluate(sent,learn,dp,1.,True),selected=evaluate(sent,learn,dp,amount))
    print('RAW152_CONTROL '+json.dumps(ctl),flush=True)
    base,old=model_for(args,learn,sub,ret,scale,sent,0.,strength,weight)
    forced,rw=model_for(args,learn,sub,ret,scale,sent,max(amount,.125),strength,weight)
    model,selected=model_for(args,learn,sub,ret,scale,sent,amount,strength,weight)
    with torch.no_grad():
        for h,t,_,_ in remote_dev[:4]:
            # Word distribution must not change within the same unfinished word.
            h=h[:-1] if h and h[-1] in b'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ' else h
            # Use a known ASCII boundary, then compare active forward/rollout.
            h=h+b' '
            c,p=rw.state(h);d,q=rw.state(h+b'A')
            assert not p and q==b'A' and c==d
            x,y,n=batch([(h,t[:16],'','')])
            law=forced(x,n).double().softmax(-1);st,an,q=forced.prefill(h)
            for j,b in enumerate(t[:16]):
                np.testing.assert_allclose(q,law[0,len(h)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and abs(q.sum()-1)<1e-6
                st,q=forced.advance(st,an,b)
        x,y,n=batch([(b'User: Color?\\nAssistant: ',b'Blue.','a','chat')])
        assert torch.equal(forced(x,n),base(x,n))
        # No remote sentence means the inherited law is exactly preserved.
        x,y,n=batch([(b'The sky is ',b'blue.','a','short')])
        assert torch.equal(forced(x,n),base(x,n))
    results={};cert={}
    for label,m,l in [('parent',base,old),('sentence152',model,selected)]:
        results[label]=run(m,rows)
        rec=[]
        for r in rows:
            h=r['context'];seed=set(word_search(m,h))|set(words.candidates(h,32))|set(l.candidates(h,32))
            f=bounded_search(m,h,budget=1024,seed=sorted(seed));rank=f['words']
            rec.append(dict(book=r['book'],certified=bool(f['certified']),top1=bool(rank and rank[0]==r['word']),top5=r['word'] in rank))
        cert[label]={k:sum(v[k] for v in rec) for k in ('certified','top1','top5')}
        print('RAW152_CERT '+json.dumps(dict(model=label,**cert[label])),flush=True)
    # Measure deployed byte law at long contexts, not merely internal word CE.
    long_bpb=dict(parent=cal_score(base,remote_dev),candidate=cal_score(model,remote_dev))
    print('RAW152_LONG '+json.dumps(long_bpb),flush=True)
    assert digest(a.parent)==sha
    assert all(int(opt.state[p]['step'])==a.steps for p in sent.parameters())
    payload=dict(ck,architecture='Raw152',parent_sha256=sha,promotion=False,
        sentence152=dict(state=sent.state_dict(),optimizer=opt.state_dict(),steps=a.steps,amount=amount))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,grid=grid,controls=ctl,long_bpb=long_bpb,trace=trace,
        results=results,certified=cert,train_manifest=tm,expanded_manifest=em,dev_manifest=dm,amount=amount,
        causal_parity=True,chat_exact=True,short_exact=True,promotion=False),indent=2,allow_nan=False))
    print('RAW152_FINAL '+json.dumps(dict(amount=amount,steps=a.steps,promotion=False)),flush=True)
if __name__=='__main__':main()
