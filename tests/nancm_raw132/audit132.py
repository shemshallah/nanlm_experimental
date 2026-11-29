"""Raw132: longer and gapped word context + probability-consistent candidate search.
All counts are fitted on Raw129 TRAIN chunks, and all mixing weights are
selected only on CAL. The candidate reranker evaluates complete word events
under the deployed byte law, including delimiter mass; it never sees targets.
"""
import argparse,json,math
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from field96 import batch
from field127 import Chat127
from audit128 import fixtures,run,word_search,LETTERS,DELIMS
from audit129 import corpus,Suffix
from audit130 import Gate,Unified
from audit131 import WORD,Words,WordMix,calibrate as calibrate131
from train115 import digest

class ContextWords(Words):
    def __init__(self,chunks):
        super().__init__(chunks)
        self.three=defaultdict(Counter);self.gap=defaultdict(Counter)
        # Retain repeated contextual addresses only; the first pass contains
        # no target labels other than the naturally observed corpus tokens.
        freq3=Counter();freqg=Counter()
        for chunk in chunks:
            seq=[m.group().lower() for m in WORD.finditer(chunk)][1:-1]
            for j in range(3,len(seq)):
                h=seq[j-3:j]
                if max(map(len,h))<=20:
                    freq3[tuple(h)]+=1;freqg[(h[0],h[2])]+=1
        for chunk in chunks:
            seq=[m.group() for m in WORD.finditer(chunk)][1:-1]
            for j in range(3,len(seq)):
                w=seq[j];h=tuple(v.lower() for v in seq[j-3:j])
                if len(w)>20 or max(map(len,h))>20:continue
                if freq3[h]>=2:self.three[h][w]+=1
                g=(h[0],h[2])
                if freqg[g]>=2:self.gap[g][w]+=1
        print('RAW132_CONTEXT '+json.dumps(dict(three=len(self.three),gap=len(self.gap),
            three_edges=sum(map(len,self.three.values())),gap_edges=sum(map(len,self.gap.values())))),flush=True)
    def context3(self,raw):
        ms=list(WORD.finditer(raw[-512:]))
        if not ms:return (),b''
        if raw[-1] in set(map(int,LETTERS)):prefix=ms[-1].group();ms=ms[:-1]
        else:prefix=b''
        return tuple(m.group().lower() for m in ms[-3:]),prefix
    @lru_cache(maxsize=32768)
    def extended(self,h,prefix):
        old=self.local(h[-2:],prefix)
        if len(h)<3:return old
        g,ng=self.prefix_counts(self.gap.get((h[0],h[2]),{}),prefix)
        t,nt=self.prefix_counts(self.three.get(h,{}),prefix)
        # A gapped address is weak evidence; exact longer suffix is stronger.
        p=(g+32*old)/(ng+32)
        return (t+12*p)/(nt+12)
    def extended_law(self,raw,base):
        h,prefix=self.context3(raw)
        if len(prefix)>20:return base
        a=self.extended(h,prefix);mass=a.sum()
        if mass<=0:return base
        p=np.zeros(256,dtype=np.float64)
        if not prefix:
            n=a[LETTERS].sum()
            if n<=0:return base
            p[LETTERS]=base[LETTERS].sum()*a[LETTERS]/n;p[DELIMS]=base[DELIMS]
        else:
            p[LETTERS]=a[LETTERS]/mass
            p[DELIMS]=(a[256]/mass)*base[DELIMS]/max(base[DELIMS].sum(),1e-300)
        return p/p.sum()
    def candidates(self,raw,limit=48):
        h,prefix=self.context3(raw);assert prefix==b''
        a=self.one.get(h[-1],{}) if h else {}
        b=self.two.get(h[-2:],{}) if len(h)>=2 else {}
        g=self.gap.get((h[0],h[2]),{}) if len(h)==3 else {}
        t=self.three.get(h,{}) if len(h)==3 else {}
        na,nb,ng,nt=map(lambda c:sum(c.values()),(a,b,g,t))
        cand=set(w for w,_ in self.count.most_common(64))
        for c in (a,b,g,t):cand.update(c)
        def prob(w):
            p=(a.get(w,0)+16*self.count.get(w,0)/self.total)/(na+16)
            p=(b.get(w,0)+8*p)/(nb+8)
            p=(g.get(w,0)+32*p)/(ng+32)
            return (t.get(w,0)+12*p)/(nt+12)
        return sorted(cand,key=lambda w:(-prob(w),w))[:limit]

class ExtendedMix(WordMix):
    def __init__(self,base,expert,gate,words,weight,extra):
        super().__init__(base,expert,gate,words,weight);self.extra=extra
    def law(self,q0,q1,prompt,history):
        p=super().law(q0,q1,prompt,history)
        if self.extra==0. or prompt.startswith(b'User: '):return p
        q=self.words.extended_law(prompt+history,p)
        return (1-self.extra)*p+self.extra*q

@torch.no_grad()
def calibrate_extra(net,words,cal):
    weights=np.array([0.,.1,.2,.35,.5,.65,.8]);loss=np.zeros(len(weights));n=0
    for i in range(0,len(cal),8):
        rr=cal[i:i+8];x,y,p=batch(rr);q=net(x,p).double().softmax(-1).numpy()
        for k,(h,t,*_) in enumerate(rr):
            for j,b in enumerate(t):
                v=q[k,len(h)-1+j];w=words.extended_law(h+t[:j],v)
                loss-=np.log2(np.maximum(1e-300,(1-weights)*v[b]+weights*w[b]));n+=1
    loss/=n;w=float(weights[np.argmin(loss)])
    print('RAW132_CAL '+json.dumps(dict(weights=weights.tolist(),bpb=loss.tolist(),selected=w,bytes=n)),flush=True)
    return w,loss.tolist()

@torch.no_grad()
def verify_candidates(net,prompt,words):
    """Share each prefix state across candidate spellings, no target input."""
    state,anchor,q=net.prefill(prompt)
    cache={b'':(state,np.asarray(q),0.)}
    def prefix(w):
        if w not in cache:
            st,law,lp=prefix(w[:-1]);b=w[-1]
            nxt,nq=net.advance(st,anchor,b)
            cache[w]=(nxt,np.asarray(nq),lp+math.log(max(float(law[b]),1e-300)))
        return cache[w]
    result={}
    for w in words:
        if not w or len(w)>20:continue
        _,q,lp=prefix(w)
        result[w]=lp+math.log(max(float(q[DELIMS].sum()),1e-300))
    return sorted(result,key=lambda w:(-result[w],w))[:5],len(cache)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','selector','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2)
    ck=torch.load(a.parent,map_location='cpu',weights_only=True);gc=torch.load(a.selector,map_location='cpu',weights_only=True)
    assert gc['parent_sha256']==digest(a.parent)
    net=Chat127().eval().requires_grad_(False);net.load_state_dict(ck['chat127']);net.scale127=1.
    gate=Gate().eval().requires_grad_(False);gate.load_state_dict(gc['gate130'])
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    expert=Suffix(chunks);words=ContextWords(chunks)
    core=Unified(net,expert,gate);w131,grid131=calibrate131(core,words,cal)
    prior=WordMix(net,expert,gate,words,w131)
    w132,grid132=calibrate_extra(prior,words,cal)
    model=ExtendedMix(net,expert,gate,words,w131,w132)
    with torch.no_grad():
        for r in rows[:5]:
            p=r['context'];y=r['target'][:24];x,t,n=batch([(p,y,'','')])
            model.extra=0.;assert torch.equal(model(x,n),prior(x,n));model.extra=w132
            law=model(x,n).double().softmax(-1);st,an,q=model.prefill(p)
            for j,b in enumerate(y):
                np.testing.assert_allclose(q,law[0,len(p)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and abs(q.sum()-1)<1e-6
                st,q=model.advance(st,an,b)
        chat=[(b'User: What is the color of grass?\nAssistant: ',b'Green.','a','chat'),
              (b'User: A=red B=blue. Return B.\nAssistant: ',b'blue','b','chat')]
        x,y,p=batch(chat);assert torch.equal(core(x,p),model(x,p))
    print('RAW132_PARITY '+json.dumps(dict(rollback=True,rollout=True,chat_fixture=True)),flush=True)
    results={}
    for label,m in [('word131',prior),('context132',model)]:
        print('RAW132_MODEL '+label,flush=True);results[label]=run(m,rows)
    search={}
    for ctx in (64,256):
        records=[]
        for r in rows[:48]:
            p=r['context'][-ctx:];beam=word_search(model,p)
            proposed=words.candidates(p,48)
            union=set(beam)|set(proposed)
            ranked,nodes=verify_candidates(model,p,union)
            records.append(dict(book=r['book'],target=r['word'].decode(),beam=[w.decode() for w in beam],
                ranked=[w.decode() for w in ranked],candidate_hit=r['word'] in union,
                beam1=bool(beam and beam[0]==r['word']),beam5=r['word'] in beam,
                verified1=bool(ranked and ranked[0]==r['word']),verified5=r['word'] in ranked,
                nodes=nodes))
        summary={k:sum(r[k] for r in records) for k in ('candidate_hit','beam1','beam5','verified1','verified5','nodes')}
        summary.update(n=len(records),context=ctx)
        print('RAW132_SEARCH '+json.dumps(summary),flush=True)
        search[str(ctx)]=dict(summary=summary,records=records)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(weight131=w131,weight132=w132,grid131=grid131,grid132=grid132,results=results,
        search=search,train_manifest=tm,dev_manifest=dm,causal_parity=True,exact_rollback=True,promotion=False),indent=2,allow_nan=False))
    print('RAW132_FINAL '+json.dumps(dict(weight131=w131,weight132=w132)),flush=True)
if __name__=='__main__':main()
