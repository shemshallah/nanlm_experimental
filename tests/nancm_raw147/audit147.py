"""Raw147: causal adaptive word-to-byte transport, with independent CAL split.
Frozen Raw144 backbone and optimizer states. No external TEST access.
Gate sees only probability and observed prefix evidence, never target bytes.
"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from field96 import batch
from audit128 import fixtures,run,word_search
from audit129 import corpus,Suffix
from audit131 import WordMix
from audit132 import ContextWords
from audit133 import Lexicon
from audit137 import bounded_search
from audit144 import Repair,recurrence,corrected
from audit146 import recover
from train115 import digest

def features(learn,raw,p,q):
    h,prefix=learn.state(raw)
    dist=learn.distribution(h)
    ids,_=learn.lex.branch(prefix)
    mass=float(dist[ids].sum())
    def entropy(v):
        return float(-(v*np.log(np.maximum(v,1e-300))).sum()/math.log(len(v)))
    return np.array([1.,min(len(prefix),20)/20.,float(not prefix),
        mass,float(dist[0]),entropy(dist),entropy(p),entropy(q),
        float(p.max()),float(q.max()),float(np.abs(p-q).sum()/2),
        min(1.,len(ids)/max(1,len(learn.lex.words)))],dtype=np.float64)

class Adaptive(Repair):
    def __init__(self,*args,coef=None,blend=0.,**kwargs):
        super().__init__(*args,**kwargs)
        self.coef=np.zeros(12) if coef is None else np.asarray(coef,dtype=np.float64)
        self.blend=blend
    def law(self,q0,q1,prompt,history):
        if not self.blend or prompt.startswith(b'User: '):
            return super().law(q0,q1,prompt,history)
        p=WordMix.law(self,q0,q1,prompt,history)
        q=self.learned.law(prompt+history,p)
        f=features(self.learned,prompt+history,p,q)
        w=1/(1+np.exp(-np.clip(f@self.coef,-30,30)))
        w=(1-self.blend)*self.neural_weight+self.blend*w
        return corrected((1-w)*p+w*q,history,self.strength)

@torch.no_grad()
def pack(base,rows):
    fs=[]; ps=[]; qs=[]; norms0=[]; norms1=[]
    for i in range(0,len(rows),8):
        rr=rows[i:i+8];x,y,n=batch(rr)
        _,q0,q1=base.distributions(x,n)
        for k,(h,t,*_) in enumerate(rr):
            for j,b in enumerate(t):
                prior=WordMix.law(base,q0[k,len(h)-1+j],q1[k,len(h)-1+j],h,t[:j])
                candidate=base.learned.law(h+t[:j],prior)
                penalty=np.exp(-base.strength*recurrence(t[:j]))
                fs.append(features(base.learned,h+t[:j],prior,candidate))
                ps.append(prior[b]*penalty[b]);qs.append(candidate[b]*penalty[b])
                norms0.append(prior@penalty);norms1.append(candidate@penalty)
    return tuple(torch.tensor(np.asarray(v),dtype=torch.float64) for v in (fs,ps,qs,norms0,norms1))

def objective(pack,w):
    _,p,q,a,b=pack
    return -(torch.log(((1-w)*p+w*q).clamp_min(1e-300))-
             torch.log(((1-w)*a+w*b).clamp_min(1e-300))).mean()/math.log(2)

def fit(base,cal):
    ordered=sorted(cal,key=lambda r:hashlib.sha256(r[2].encode()).digest())
    train,valid=ordered[::2],ordered[1::2]
    assert len(train)>=10 and len(valid)>=10 and not {r[2] for r in train}&{r[2] for r in valid}
    a,b=pack(base,train),pack(base,valid)
    w0=base.neural_weight
    initial=torch.zeros(12,dtype=torch.float64)
    clipped=min(.99,max(.01,w0));initial[0]=math.log(clipped/(1-clipped))
    coef=nn.Parameter(initial.clone());opt=torch.optim.AdamW([coef],lr=.03,weight_decay=0.)
    for step in range(400):
        w=(a[0]@coef).sigmoid()
        loss=objective(a,w)+.003*(coef-initial).square().mean()
        opt.zero_grad();assert torch.isfinite(loss);loss.backward();opt.step()
    with torch.no_grad():
        grid=[dict(blend=s,bpb=float(objective(b,(1-s)*w0+s*(b[0]@coef).sigmoid()))) for s in (0.,.25,.5,.75,1.)]
        selected=min(grid,key=lambda r:(r['bpb'],r['blend']))
        if selected['bpb']>grid[0]['bpb']-.002:selected=grid[0]
    result=dict(fit_books=[r[2] for r in train],validation_books=[r[2] for r in valid],
        grid=grid,selected=selected,static_weight=w0,fit_bpb=float(objective(a,(a[0]@coef).sigmoid()).detach()))
    print('RAW147_CAL '+json.dumps(result),flush=True)
    return coef.detach().numpy(),selected['blend'],result

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(14700)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw144'
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {v['sha256'] for v in tm}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);expert=Suffix(chunks);words=ContextWords(chunks)
    base,learn=recover(ck,lex,expert,words)
    coef,blend,calreport=fit(base,cal)
    model=Adaptive(base.base,expert,base.gate,words,base.weight,learn,base.neural_weight,
        strength=base.strength,coef=coef,blend=blend)
    with torch.no_grad():
        for r in rows[:5]:
            h=r['context'];t=r['target'][:32];x,y,n=batch([(h,t,'','')])
            model.blend=0.;assert torch.equal(model(x,n),base(x,n));model.blend=1.
            law=model(x,n).double().softmax(-1);st,an,q=model.prefill(h)
            for j,b in enumerate(t):
                np.testing.assert_allclose(q,law[0,len(h)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-6
                st,q=model.advance(st,an,b)
        x,y,n=batch([(b'User: Color?\\nAssistant: ',b'Blue.','a','chat')])
        assert torch.equal(model(x,n),base(x,n))
    model.blend=blend
    results={};cert={}
    for label,m in [('raw144',base),('adaptive147',model)]:
        results[label]=run(m,rows)
        rec=[]
        for r in rows:
            h=r['context'];seed=set(word_search(m,h))|set(words.candidates(h,32))|set(learn.candidates(h,32))
            f=bounded_search(m,h,budget=1024,seed=sorted(seed));rank=f['words']
            rec.append(dict(book=r['book'],target=r['word'].decode(),known=r['word'] in lex.ids,
                certified=bool(f['certified']),top1=bool(rank and rank[0]==r['word']),top5=r['word'] in rank))
        cert[label]=dict(n=len(rec),records=rec,summary={k:sum(v[k] for v in rec) for k in ('certified','top1','top5')})
        print('RAW147_CERT '+json.dumps(dict(model=label,**cert[label]['summary'])),flush=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    # Candidate config only: original checkpoint and optimizer state never rewritten.
    a.out.write_text(json.dumps(dict(parent_sha256=sha,coef=coef.tolist(),blend=blend,
        calibration=calreport,results=results,certified=cert,train_manifest=tm,dev_manifest=dm,
        rollback=True,chat_exact=True,causal_parity=True,promotion=False),indent=2,allow_nan=False))
    print('RAW147_FINAL '+json.dumps(dict(blend=blend,promotion=False)),flush=True)
if __name__=='__main__':main()
