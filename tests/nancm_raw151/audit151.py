"""Raw151: confidence-conditioned, exact whole-word probability transport.
Read-only Raw149/150 audit; no weight replacement. Fit on disjoint CAL books,
validate on separate CAL books, then audit DEV. The latent word-source
responsibility is updated by Bayes after each emitted byte (Raw138).
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from field96 import batch
from audit128 import fixtures,run,word_search,LETTERS,DELIMS
from audit129 import corpus,Suffix
from audit131 import WORD
from audit132 import ContextWords
from audit133 import Lexicon
from audit137 import bounded_search,target_mass
from audit138 import Transport,Model,LETTERSET
from audit149 import make,cal_score
from audit150 import restore
from train115 import digest

def feature(q):
    v=np.sort(q[1:])
    entropy=-(q*np.log(np.maximum(q,1e-300))).sum()/math.log(len(q))
    return np.array([1.,float(q[0]),float(v[-1]),float(v[-5:].sum()),
        float(v[-1]-v[-2]),float(entropy)],dtype=np.float64)

class AdaptiveTransport(Transport):
    def __init__(self,learn,coef,alpha):
        super().__init__(learn,alpha);self.coef=np.asarray(coef,dtype=np.float64)
    def start(self,raw):
        if not self.alpha or not raw or raw[-1] in LETTERSET:return (0.,(),b'')
        h,prefix=self.learn.state(raw);assert prefix==b''
        q=self.learn.distribution(h)
        w=self.alpha*(1-float(q[0]))/(1+np.exp(-np.clip(feature(q)@self.coef,-30,30)))
        return (min(.999,max(0.,w)),h,b'')

class AdaptiveModel(Model):
    def __init__(self,base,learn,coef,alpha):
        super().__init__(base,learn,alpha)
        self.transport=AdaptiveTransport(learn,coef,alpha)
    # Keep complete causal history for the same boundary context as forward.
    @torch.no_grad()
    def prefill(self,prompt):
        st,an,p=self.base.prefill(prompt);p=np.asarray(p,dtype=np.float64)
        chat=prompt.startswith(b'User: ')
        rec=(0.,(),b'') if chat else self.transport.start(prompt)
        return (st,p,prompt,rec,chat),an,self.transport.law(rec,p)
    @torch.no_grad()
    def advance(self,state,anchor,b):
        st,p,raw,rec,chat=state
        raw=raw+bytes([b])
        rec=(0.,(),b'') if chat else self.transport.update(rec,p,b,raw)
        st,q=self.base.advance(st,anchor,b);q=np.asarray(q,dtype=np.float64)
        return (st,q,raw,rec,chat),self.transport.law(rec,q)

@torch.no_grad()
def event_data(base,learn,rows):
    fs=[];bs=[];ls=[];esc=[];known=[]
    for i in range(0,len(rows),8):
        rr=rows[i:i+8];x,y,n=batch(rr);law=base(x,n).double().softmax(-1).numpy()
        for k,(h,t,*_) in enumerate(rr):
            raw=h+t
            for m in WORD.finditer(raw):
                a,b=m.span()
                if a<len(h) or b>=len(raw) or a==0 or raw[a-1] in LETTERSET or raw[b] in LETTERSET:continue
                word=m.group()
                if len(word)>20:continue
                ctx,prefix=learn.state(raw[:a]);assert not prefix
                q=learn.distribution(ctx);ident=learn.lex.ids.get(word,0)
                p=law[k,a-1:b]
                inherited=float(np.prod(p[np.arange(len(word)),list(word)]))*float(p[-1,DELIMS].sum())
                lexical=float(p[0,LETTERS].sum())*float(q[ident])/max(1-float(q[0]),1e-300) if ident else 0.
                fs.append(feature(q));bs.append(inherited);ls.append(lexical);esc.append(1-float(q[0]));known.append(bool(ident))
    assert len(fs)>100
    return tuple(torch.tensor(np.asarray(v),dtype=torch.float64) for v in (fs,bs,ls,esc)),sum(known)

def event_loss(pack,coef,alpha=1.):
    f,b,l,e=pack;w=alpha*e*(f@coef).sigmoid()
    return -((1-w)*b+w*l).clamp_min(1e-300).log().mean()

def fit(base,learn,cal):
    ordered=sorted(cal,key=lambda r:hashlib.sha256(r[2].encode()).digest())
    fitrows,valid=ordered[::2],ordered[1::2]
    assert len(fitrows)>=10 and len(valid)>=10 and not {r[2] for r in fitrows}&{r[2] for r in valid}
    pack,known=event_data(base,learn,fitrows)
    initial=torch.tensor([-2.,0.,0.,0.,0.,0.],dtype=torch.float64)
    coef=nn.Parameter(initial.clone());opt=torch.optim.AdamW([coef],lr=.03,weight_decay=0.)
    for _ in range(400):
        loss=event_loss(pack,coef)+.002*(coef-initial).square().mean()
        opt.zero_grad();assert torch.isfinite(loss);loss.backward();opt.step()
    coeff=coef.detach().numpy()
    vpack,vknown=event_data(base,learn,valid)
    grid=[]
    # Selection only on the independent calibration subset. Both byte
    # likelihood and complete-word event likelihood must not regress.
    for alpha in (0.,.25,.5,.75,1.):
        m=AdaptiveModel(base,learn,coeff,alpha)
        row=dict(alpha=alpha,bpb=cal_score(m,valid),event_ce=float(event_loss(vpack,coef,alpha).detach()))
        grid.append(row);print('RAW151_CAL_POINT '+json.dumps(row),flush=True)
    eligible=[v for v in grid if v['event_ce']<=grid[0]['event_ce']+1e-8]
    best=min(eligible,key=lambda r:(r['bpb'],r['alpha']))
    if best['bpb']>grid[0]['bpb']-.001:best=grid[0]
    out=dict(grid=grid,selected=best,fit_events=len(pack[0]),fit_known=known,
        validation_events=len(vpack[0]),validation_known=vknown,
        fit_books=[r[2] for r in fitrows],validation_books=[r[2] for r in valid])
    print('RAW151_CAL '+json.dumps(out),flush=True)
    return coeff,best['alpha'],out

@torch.no_grad()
def checks(base,learn,coef,rows):
    zero=AdaptiveModel(base,learn,coef,0.)
    m=AdaptiveModel(base,learn,coef,1.)
    events=0
    for r in rows[:5]:
        h=r['context'];t=r['target'][:32];x,y,n=batch([(h,t,'','')])
        assert torch.equal(zero(x,n),base(x,n))
        law=m(x,n).double().softmax(-1);st,an,q=m.prefill(h)
        for j,b in enumerate(t):
            np.testing.assert_allclose(q,law[0,len(h)-1+j].numpy(),rtol=3e-4,atol=3e-6)
            assert np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-6
            st,q=m.advance(st,an,b)
        w,ctx,prefix=m.transport.start(h);assert not prefix
        dist=learn.distribution(ctx);_,_,p=base.prefill(h)
        for word in [r['word']]+learn.candidates(h,3):
            ident=learn.lex.ids.get(word,0)
            lexical=float(p[LETTERS].sum())*float(dist[ident])/max(1-float(dist[0]),1e-300) if ident else 0.
            expected=(1-w)*target_mass(base,h,word)+w*lexical
            np.testing.assert_allclose(target_mass(m,h,word),expected,rtol=2e-7,atol=1e-12)
            events+=1
    x,y,n=batch([(b'User: Color?\\nAssistant: ',b'Blue.','a','chat')])
    assert torch.equal(m(x,n),base(x,n))
    print('RAW151_PARITY '+json.dumps(dict(rollback=True,chat_exact=True,causal=True,exact_events=events)),flush=True)
    return events

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(15100)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture'] in ('Raw149','Raw150')
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {v['sha256'] for v in tm}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);expert=Suffix(chunks);words=ContextWords(chunks)
    args,learn,sub,ret=restore(ck,lex,expert,words)
    sub.requires_grad_(False);ret.requires_grad_(False)
    base,rw=make(args,learn,sub,ret,ck['return149']['scale'],ck['recurrence144']['strength'],ck['subword148']['weight'])
    coef,alpha,calreport=fit(base,rw,cal)
    events=checks(base,rw,coef,rows)
    model=AdaptiveModel(base,rw,coef,alpha)
    results={};cert={}
    for label,m in [('parent',base),('adaptive151',model)]:
        results[label]=run(m,rows)
        rec=[]
        for r in rows:
            h=r['context'];seed=set(word_search(m,h))|set(words.candidates(h,32))|set(rw.candidates(h,32))
            f=bounded_search(m,h,budget=1024,seed=sorted(seed));rank=f['words']
            ident=lex.ids.get(r['word'],0)
            rec.append(dict(book=r['book'],target=r['word'].decode(),known=bool(ident),
                internal_rank=int(np.sum(rw.distribution(rw.state(h)[0])[1:]>rw.distribution(rw.state(h)[0])[ident]))+1 if ident else None,
                certified=bool(f['certified']),top1=bool(rank and rank[0]==r['word']),top5=r['word'] in rank,
                target_mass=target_mass(m,h,r['word']),rank=[w.decode() for w in rank]))
        cert[label]=dict(n=len(rec),records=rec,summary={k:sum(v[k] for v in rec) for k in ('certified','top1','top5')})
        print('RAW151_CERT '+json.dumps(dict(model=label,**cert[label]['summary'])),flush=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,parent_architecture=ck['architecture'],coef=coef.tolist(),alpha=alpha,
        calibration=calreport,exact_events=events,results=results,certified=cert,train_manifest=tm,dev_manifest=dm,
        causal_parity=True,chat_exact=True,rollback=True,promotion=False),indent=2,allow_nan=False))
    print('RAW151_FINAL '+json.dumps(dict(alpha=alpha,parent=ck['architecture'],promotion=False)),flush=True)
if __name__=='__main__':main()
