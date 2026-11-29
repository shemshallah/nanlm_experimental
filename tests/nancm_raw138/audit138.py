"""Raw138: Bayesian word-event transport on the exact Raw135 checkpoint.

A latent word source is selected once per word boundary. Its posterior
responsibility is updated using each observed byte. This yields a coherent
whole-word mixture, rather than reapplying a constant mixture at each byte.
The inherited open-vocabulary law always retains positive mass.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from field96 import batch
from field127 import Chat127
from audit128 import fixtures,run,LETTERS,DELIMS,word_search
from audit129 import corpus,Suffix
from audit130 import Gate
from audit132 import ContextWords
from audit133 import Lexicon,NeuralWords,NeuralMix
from audit134 import Field134
from audit137 import bounded_search,target_mass
from train115 import digest

LETTERSET=set(map(int,LETTERS))

class Transport:
    def __init__(self,learn,alpha):
        self.learn=learn;self.alpha=alpha
    def start(self,raw):
        if not raw or raw[-1] in LETTERSET:return (0.,(),b'')
        h,prefix=self.learn.state(raw)
        assert prefix==b''
        q=self.learn.distribution(h)
        return (self.alpha*float(1-q[0]),h,b'')
    def source(self,record,p):
        weight,h,prefix=record
        if weight==0.:return p
        q=self.learn.distribution(h)
        ids,branches=self.learn.lex.branch(prefix)
        a=np.bincount(branches,weights=q[ids],minlength=257)
        mass=float(a.sum())
        assert mass>0
        z=np.zeros(256,dtype=np.float64)
        if not prefix:
            z[LETTERS]=p[LETTERS].sum()*a[LETTERS]/mass
            z[DELIMS]=p[DELIMS]
        else:
            z[LETTERS]=a[LETTERS]/mass
            z[DELIMS]=(a[256]/mass)*p[DELIMS]/max(float(p[DELIMS].sum()),1e-300)
        assert abs(z.sum()-1)<1e-8
        return z/z.sum()
    def law(self,record,p):
        w=record[0]
        if w==0.:return p
        return (1-w)*p+w*self.source(record,p)
    def update(self,record,p,b,raw):
        if b not in LETTERSET:return self.start(raw)
        w,h,prefix=record
        if w==0.:return (0.,(),b'')
        q=self.source(record,p)
        joint=w*float(q[b])
        denom=(1-w)*float(p[b])+joint
        posterior=joint/denom if denom>0 else 0.
        return (min(1.,max(0.,posterior)),h,prefix+bytes([b]))

class Model(nn.Module):
    def __init__(self,base,learn,alpha):
        super().__init__();self.base=base;self.transport=Transport(learn,alpha)
    @torch.no_grad()
    def forward(self,x,plen):
        z=self.base(x,plen)
        if self.transport.alpha==0.:return z
        out=z.clone();p=z.double().softmax(-1).numpy()
        for i,n in enumerate(plen.tolist()):
            raw=bytes(x[i].tolist());prompt=raw[:n]
            if prompt.startswith(b'User: '):continue
            rec=self.transport.start(prompt)
            for j in range(n-1,x.shape[1]):
                q=self.transport.law(rec,p[i,j])
                out[i,j]=torch.from_numpy(np.log(np.maximum(q,1e-300))).to(out.dtype)
                if j+1<x.shape[1]:
                    rec=self.transport.update(rec,p[i,j],raw[j+1],raw[:j+2])
        return out
    @torch.no_grad()
    def prefill(self,prompt):
        st,an,p=self.base.prefill(prompt);p=np.asarray(p,dtype=np.float64)
        chat=prompt.startswith(b'User: ')
        rec=(0.,(),b'') if chat else self.transport.start(prompt)
        return (st,p,prompt[-1024:],rec,chat),an,self.transport.law(rec,p)
    @torch.no_grad()
    def advance(self,state,anchor,b):
        st,p,raw,rec,chat=state
        raw=(raw+bytes([b]))[-1024:]
        rec=(0.,(),b'') if chat else self.transport.update(rec,p,b,raw)
        st,q=self.base.advance(st,anchor,b);q=np.asarray(q,dtype=np.float64)
        return (st,q,raw,rec,chat),self.transport.law(rec,q)

@torch.no_grad()
def calibrate(base,learn,cal):
    weights=[0.,.1,.25,.5,.75,.9];loss=np.zeros(len(weights));n=0
    transports=[Transport(learn,w) for w in weights]
    for i in range(0,len(cal),8):
        rr=cal[i:i+8];x,y,p=batch(rr)
        probs=base(x,p).double().softmax(-1).numpy()
        for k,(h,t,*_) in enumerate(rr):
            recs=[tr.start(h) for tr in transports]
            for j,b in enumerate(t):
                v=probs[k,len(h)-1+j]
                for m,tr in enumerate(transports):
                    q=tr.law(recs[m],v)
                    loss[m]-=math.log2(max(float(q[b]),1e-300))
                    recs[m]=tr.update(recs[m],v,b,h+t[:j+1])
                n+=1
    loss/=n;chosen=weights[int(np.argmin(loss))]
    print('RAW138_CAL '+json.dumps(dict(weights=weights,bpb=loss.tolist(),selected=chosen,bytes=n)),flush=True)
    return chosen,loss.tolist()

def exact_event_checks(base,model,learn,rows):
    checked=0
    for r in rows[:8]:
        h=r['context'];st,an,q=base.prefill(h)
        rec=model.transport.start(h);w,ctx,prefix=rec
        assert prefix==b''
        dist=learn.distribution(ctx)
        for word in [r['word']]+learn.candidates(h,3):
            inherited=target_mass(base,h,word)
            ident=learn.lex.ids.get(word,0)
            lexical=float(q[LETTERS].sum())*float(dist[ident])/(1-float(dist[0])) if ident else 0.
            expected=(1-w)*inherited+w*lexical
            actual=target_mass(model,h,word)
            np.testing.assert_allclose(actual,expected,rtol=2e-7,atol=1e-12)
            checked+=1
    print('RAW138_EVENT_PARITY '+json.dumps(dict(events=checked,exact_mixture=True)),flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True);wc=ck['word_checkpoint']
    assert ck['architecture']=='Raw135'
    net=Chat127().eval().requires_grad_(False);net.load_state_dict(ck['chat_checkpoint']['chat127']);net.scale127=1.
    gate=Gate().eval().requires_grad_(False);gate.load_state_dict(ck['selector_checkpoint']['gate130'])
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    expert=Suffix(chunks);words=ContextWords(chunks);lex=Lexicon(chunks)
    assert lex.words==wc['words'] and lex.inputs==wc['inputs']
    field=Field134(len(lex.inputs),len(lex.words)).eval().requires_grad_(False)
    field.load_state_dict(wc['field134']);field.scale134=1.
    learn=NeuralWords(lex,field)
    base=NeuralMix(net,expert,gate,words,wc['weight131'],learn,wc['weight134'])
    alpha,grid=calibrate(base,learn,cal)
    model=Model(base,learn,alpha)
    # Nonzero test independent of the selected deployment strength.
    exact_event_checks(base,Model(base,learn,.5),learn,rows)
    with torch.no_grad():
        for r in rows[:8]:
            h=r['context'];t=r['target'][:32];x,y,n=batch([(h,t,'','')])
            model.transport.alpha=0.;assert torch.equal(model(x,n),base(x,n));model.transport.alpha=alpha
            law=model(x,n).double().softmax(-1);st,an,q=model.prefill(h)
            for j,b in enumerate(t):
                np.testing.assert_allclose(q,law[0,len(h)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert abs(q.sum()-1)<1e-6 and (q>=0).all()
                st,q=model.advance(st,an,b)
        chat=[(b'User: Name the color.\nAssistant: ',b'Blue.','a','chat')]
        x,y,n=batch(chat);assert torch.equal(model(x,n),base(x,n))
    print('RAW138_PARITY '+json.dumps(dict(rollback=True,chat_exact=True,causal_rollout=True)),flush=True)
    results={};cert={}
    for label,m in [('joint135',base),('bayes138',model)]:
        print('RAW138_MODEL '+label,flush=True);results[label]=run(m,rows)
        records=[]
        for r in rows:
            h=r['context'];seed=set(word_search(m,h))|set(words.candidates(h,32))|set(learn.candidates(h,32))
            f=bounded_search(m,h,budget=1024,seed=sorted(seed));rank=f['words']
            records.append(dict(book=r['book'],target=r['word'].decode(),rank=[w.decode() for w in rank],
                certified=f['certified'],top1=bool(rank and rank[0]==r['word']),top5=r['word'] in rank,
                calls=f['calls']))
        stats={k:sum(r[k] for r in records) for k in ('certified','top1','top5','calls')}
        stats['n']=len(records)
        print('RAW138_CERT '+json.dumps(dict(label=label,**stats)),flush=True)
        cert[label]=dict(summary=stats,records=records)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,alpha=alpha,calibration=grid,results=results,certified=cert,
        train_manifest=tm,dev_manifest=dm,causal_parity=True,exact_rollback=True,exact_event_mixture=True,
        promotion=False),indent=2,allow_nan=False))
    print('RAW138_FINAL '+json.dumps(dict(alpha=alpha,causal_parity=True,exact_event_mixture=True)),flush=True)
if __name__=='__main__':main()
