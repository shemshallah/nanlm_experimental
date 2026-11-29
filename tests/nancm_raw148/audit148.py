"""Raw148: signed subword field conditioned on the inherited word distribution.
TRAIN only for new tensors, CAL only for mixture selection, untouched book DEV.
Retains all Raw145 tensors and optimizer histories; candidate, not promotion.
"""
import argparse, json, math
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import batch
from field127 import Chat127
from audit128 import fixtures,run,word_search
from audit129 import corpus,Suffix
from audit130 import Gate
from audit132 import ContextWords
from audit133 import Lexicon
from audit137 import bounded_search
from audit142 import LongWords
from audit144 import Repair
from audit145 import Field145
from train115 import digest

WIDTH=32

class Subword(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Embedding(257,48,padding_idx=256)
        self.gru=nn.GRU(48,96,batch_first=True)
        self.word=nn.Linear(192,96,bias=False)
        self.exchange=nn.Linear(96,96,bias=False)
        self.gate=nn.Linear(192,96)
        self.norm=nn.LayerNorm(96)
        self.read=nn.Linear(96,256)
    def forward(self,x,context):
        h=self.gru(self.embed(x))[0][:,-1]
        c=self.word(context)
        v=h+torch.sigmoid(self.gate(torch.cat((h,c),-1)))*c
        w=self.exchange.weight
        w=w/w.abs().sum(-1,keepdim=True).clamp_min(1.)
        p,n=(v+.5*F.linear(v.tanh(),w)).chunk(2,-1)
        return self.read(self.norm(torch.cat((p.tanh()*torch.sigmoid(p-n),n.tanh()*torch.sigmoid(n-p)),-1)))

def spelling(raw):
    b=list(raw[-WIDTH:])
    return [256]*(WIDTH-len(b))+b

class Bridge:
    def __init__(self,learn,net):
        self.learn=learn;self.net=net
    @lru_cache(maxsize=4096)
    @torch.no_grad()
    def context(self,h):
        q=torch.from_numpy(self.learn.distribution(h)).float()
        return (q@self.learn.field.read.weight).detach()
    @torch.no_grad()
    def law(self,raw):
        h,_=self.learn.state(raw)
        x=torch.tensor([spelling(raw)])
        return self.net(x,self.context(h)[None]).double().softmax(-1)[0].numpy()

class Integrated(Repair):
    def __init__(self,*args,bridge,weight148=0.,**kw):
        super().__init__(*args,**kw);self.bridge=bridge;self.weight148=weight148
    def law(self,q0,q1,prompt,history):
        p=super().law(q0,q1,prompt,history)
        if self.weight148==0. or prompt.startswith(b'User: '):return p
        q=self.bridge.law(prompt+history)
        return (1-self.weight148)*p+self.weight148*q

def recover(ck,lex,expert,words):
    wc=ck['word_checkpoint']
    assert ck['architecture']=='Raw145'
    assert lex.words==wc['words'] and lex.inputs==wc['inputs']
    net=Chat127().eval().requires_grad_(False);net.load_state_dict(ck['chat_checkpoint']['chat127']);net.scale127=1.
    gate=Gate().eval().requires_grad_(False);gate.load_state_dict(ck['selector_checkpoint']['gate130'])
    field=Field145(len(lex.inputs),len(lex.words)).eval().requires_grad_(False)
    field.load_state_dict(wc['field145'])
    learn=LongWords(lex,field)
    args=(net,expert,gate,words,wc['weight131'],learn,wc['weight145'])
    return Repair(*args,strength=ck['recurrence144']['strength']),args,learn

@torch.no_grad()
def context_batch(learn,h):
    q=learn.field(torch.tensor(h)).softmax(-1)
    return q@learn.field.read.weight

def stream_batch(chunks,rng,learn,n):
    xs=[];hs=[];ys=[]
    for _ in range(n):
        c=chunks[int(rng.integers(len(chunks)))]
        at=int(rng.integers(64,len(c)))
        raw=c[max(0,at-int(rng.choice([64,256,512]))):at]
        xs.append(spelling(raw));hs.append(learn.state(raw)[0]);ys.append(c[at])
    return torch.tensor(xs),context_batch(learn,hs),torch.tensor(ys)

@torch.no_grad()
def calibrate(base,bridge,cal):
    grid=np.array([0.,.025,.05,.1,.2,.35,.5])
    loss=np.zeros(len(grid));n=0
    for i in range(0,len(cal),8):
        rr=cal[i:i+8];x,y,p=batch(rr);probs=base(x,p).double().softmax(-1).numpy()
        for k,(h,t,*_) in enumerate(rr):
            for j,b in enumerate(t):
                v=probs[k,len(h)-1+j,b];w=bridge.law(h+t[:j])[b]
                loss-=np.log2(np.maximum(1e-300,(1-grid)*v+grid*w));n+=1
    loss/=n
    best=int(np.argmin(loss));weight=float(grid[best]) if loss[best]<loss[0]-.002 else 0.
    print('RAW148_CAL '+json.dumps(dict(weights=grid.tolist(),bpb=loss.tolist(),weight=weight,bytes=n)),flush=True)
    return weight,loss.tolist()

@torch.no_grad()
def control(bridge,rows):
    xs=[];hs=[];ys=[];keys=[]
    for h,t,key,*_ in rows:
        for j,b in enumerate(t):
            raw=h+t[:j];xs.append(spelling(raw));hs.append(bridge.learn.state(raw)[0]);ys.append(b);keys.append(key)
    out=np.zeros(3);n=0
    # Different book contextual features, same local observed byte spelling.
    for i in range(0,len(xs),128):
        ix=list(range(i,min(i+128,len(xs))))
        wrong=[]
        for j in ix:
            k=(j+len(xs)//2)%len(xs)
            while keys[k]==keys[j]:k=(k+1)%len(xs)
            wrong.append(k)
        x=torch.tensor([xs[j] for j in ix]);y=torch.tensor([ys[j] for j in ix])
        c=context_batch(bridge.learn,[hs[j] for j in ix])
        w=context_batch(bridge.learn,[hs[j] for j in wrong])
        for k,v in enumerate((c,w,torch.zeros_like(c))):
            out[k]+=float(F.cross_entropy(bridge.net(x,v),y,reduction='sum'))/math.log(2)
        n+=len(ix)
    report=dict(bytes=n,correct_bpb=out[0]/n,unrelated_bpb=out[1]/n,zero_bpb=out[2]/n)
    print('RAW148_CONTROL '+json.dumps(report),flush=True);return report

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=2048);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(14800);rng=np.random.default_rng(14801)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {v['sha256'] for v in tm}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);expert=Suffix(chunks);words=ContextWords(chunks)
    base,args,learn=recover(ck,lex,expert,words)
    net=Subword();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    trace=[]
    for i in range(a.steps):
        x,c,y=stream_batch(chunks,rng,learn,64)
        z=net(x,c);loss=F.cross_entropy(z,y)
        # Require a useful spelling route when word evidence is weak.
        mask=torch.rand(len(x))<.15
        if mask.any():loss=loss+.15*F.cross_entropy(net(x[mask],torch.zeros_like(c[mask])),y[mask])
        opt.zero_grad();assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i==0 or (i+1)%256==0 or i+1==a.steps:
            rec=dict(step=i+1,loss=float(loss.detach()),top1=float((z.argmax(-1)==y).float().mean()))
            trace.append(rec);print('RAW148_TRACE '+json.dumps(rec),flush=True)
    net.eval().requires_grad_(False);bridge=Bridge(learn,net)
    weight,grid=calibrate(base,bridge,cal)
    model=Integrated(*args,strength=base.strength,bridge=bridge,weight148=weight)
    with torch.no_grad():
        for r in rows[:5]:
            h=r['context'];t=r['target'][:32];x,y,n=batch([(h,t,'','')])
            model.weight148=0.;assert torch.equal(base(x,n),model(x,n));model.weight148=max(weight,.1)
            law=model(x,n).double().softmax(-1);st,an,q=model.prefill(h)
            for j,b in enumerate(t):
                np.testing.assert_allclose(q,law[0,len(h)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-6
                st,q=model.advance(st,an,b)
        x,y,n=batch([(b'User: Color?\\nAssistant: ',b'Blue.','a','chat')])
        assert torch.equal(base(x,n),model(x,n))
    model.weight148=weight
    ctl=control(bridge,[(r['context'],r['target'],r['book'],'dev') for r in rows])
    results={};cert={}
    for label,m in [('raw145',base),('subword148',model)]:
        results[label]=run(m,rows)
        rec=[]
        for r in rows:
            h=r['context'];seed=set(word_search(m,h))|set(words.candidates(h,32))|set(learn.candidates(h,32))
            f=bounded_search(m,h,budget=1024,seed=sorted(seed));rank=f['words']
            rec.append(dict(book=r['book'],target=r['word'].decode(),known=r['word'] in lex.ids,
                certified=bool(f['certified']),top1=bool(rank and rank[0]==r['word']),top5=r['word'] in rank))
        cert[label]=dict(n=len(rec),records=rec,summary={k:sum(v[k] for v in rec) for k in ('certified','top1','top5')})
        print('RAW148_CERT '+json.dumps(dict(model=label,**cert[label]['summary'])),flush=True)
    assert digest(a.parent)==sha
    assert all(int(opt.state[p]['step'])==a.steps for p in net.parameters())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(ck);payload.update(architecture='Raw148',parent_sha256=sha,
        subword148=dict(state=net.state_dict(),optimizer=opt.state_dict(),steps=a.steps,weight=weight),promotion=False)
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,weight=weight,grid=grid,trace=trace,control=ctl,
        results=results,certified=cert,train_manifest=tm,dev_manifest=dm,causal_parity=True,chat_exact=True,
        rollback=True,promotion=False),indent=2,allow_nan=False))
    print('RAW148_FINAL '+json.dumps(dict(weight=weight,control=ctl,steps=a.steps,promotion=False)),flush=True)
if __name__=='__main__':main()
