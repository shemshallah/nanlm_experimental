"""Raw131: causal hierarchical word-to-byte probability transport.
TRAIN-only word counts; CAL-only mixture fitting; matched untouched DEV.
The word expert conditions on the last two completed words and partial
spelling. Its termination mass is distributed across inherited delimiters.
Chat prompts retain the exact Raw130 law. No hard vocabulary restriction.
"""
import argparse,hashlib,json,math,re
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from field96 import batch,load_data
from field127 import Chat127
from audit128 import fixtures,run,LETTERS,DELIMS
from audit129 import corpus,Suffix
from audit130 import Gate,Unified
from train126 import sample,score
from train119 import natural
from train115 import digest

WORD=re.compile(rb'[A-Za-z]+')
LETTERSET=set(map(int,LETTERS))

class Words:
    def __init__(self,chunks):
        self.count=Counter();self.one=defaultdict(Counter);self.two=defaultdict(Counter)
        for chunk in chunks:
            seq=[m.group() for m in WORD.finditer(chunk)][1:-1]
            hist=[]
            for w in seq:
                if len(w)>20:hist=[];continue
                self.count[w]+=1
                if hist:self.one[hist[-1]][w]+=1
                if len(hist)>1:self.two[tuple(hist[-2:])][w]+=1
                hist.append(w.lower())
        self.total=sum(self.count.values())
        print('RAW131_WORDS '+json.dumps(dict(tokens=self.total,types=len(self.count),one_contexts=len(self.one),two_contexts=len(self.two),
            one_edges=sum(map(len,self.one.values())),two_edges=sum(map(len,self.two.values())))),flush=True)
    @staticmethod
    def prefix_counts(count,prefix):
        p=np.zeros(257,dtype=np.float64)
        total=sum(count.values())
        for word,n in count.items():
            if word.startswith(prefix):
                p[word[len(prefix)] if len(word)>len(prefix) else 256]+=n
        return p,total
    @lru_cache(maxsize=8192)
    def uni(self,prefix):
        return self.prefix_counts(self.count,prefix)[0]/self.total
    @lru_cache(maxsize=32768)
    def local(self,context,prefix):
        # Interpolate joint word-prefix masses, then condition on the prefix.
        u=self.uni(prefix)
        a,n=self.prefix_counts(self.one.get(context[-1],{}),prefix) if context else (np.zeros(257),0)
        p=(a+16*u)/(n+16)
        if len(context)>1:
            b,m=self.prefix_counts(self.two.get(context[-2:],{}),prefix)
            p=(b+8*p)/(m+8)
        return p
    def state(self,raw):
        if not raw:return (),b''
        matches=list(WORD.finditer(raw[-512:]))
        if not matches:return (),b''
        tail=matches[-1]
        if raw[-1] in LETTERSET:
            prefix=tail.group();complete=matches[:-1]
        else:
            prefix=b'';complete=matches
        return tuple(m.group().lower() for m in complete[-2:]),prefix
    def law(self,raw,base):
        context,prefix=self.state(raw)
        if len(prefix)>20:return base,False
        a=self.local(context,prefix)
        mass=a.sum()
        if mass<=0:return base,False
        p=np.zeros(256,dtype=np.float64)
        if not prefix:
            # At a boundary, preserve the inherited chance of starting a word.
            letters=base[LETTERS].sum()
            p[LETTERS]=letters*a[LETTERS]/a[LETTERS].sum()
            p[DELIMS]=base[DELIMS]
        else:
            # A complete word emits a delimiter according to the inherited
            # distribution; known spelling continuations compete with it.
            p[LETTERS]=a[LETTERS]/mass
            stop=a[256]/mass
            d=base[DELIMS].sum()
            p[DELIMS]=stop*base[DELIMS]/max(d,1e-300)
        return p/p.sum(),True

class WordMix(Unified):
    def __init__(self,base,expert,gate,words,weight):
        super().__init__(base,expert,gate);self.words=words;self.weight=weight
    def law(self,q0,q1,prompt,history):
        base=super().law(q0,q1,prompt,history)
        if self.weight==0. or prompt.startswith(b'User: '):return base
        p,ok=self.words.law(prompt+history,base)
        if not ok:return base
        return (1-self.weight)*base+self.weight*p

@torch.no_grad()
def calibrate(net,words,cal):
    weights=np.array([0.,.05,.1,.2,.35,.5,.65,.8,.9]);loss=np.zeros(len(weights));n=0;covered=0
    for i in range(0,len(cal),8):
        rr=cal[i:i+8];x,y,p=batch(rr);q=net(x,p).double().softmax(-1).numpy()
        for k,(h,t,*_) in enumerate(rr):
            for j,b in enumerate(t):
                bq=q[k,len(h)-1+j];wq,ok=words.law(h+t[:j],bq)
                loss-=np.log2(np.maximum(1e-300,(1-weights)*bq[b]+weights*wq[b]));n+=1;covered+=ok
    loss/=n
    w=float(weights[np.argmin(loss)])
    print('RAW131_CAL '+json.dumps(dict(weights=weights.tolist(),bpb=loss.tolist(),selected=w,bytes=n,coverage=covered/n)),flush=True)
    return w,loss.tolist()

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','selector','books','data','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2)
    ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    gck=torch.load(a.selector,map_location='cpu',weights_only=True)
    assert gck['parent_sha256']==digest(a.parent)
    net=Chat127().eval().requires_grad_(False);net.load_state_dict(ck['chat127']);net.scale127=1.
    gate=Gate().eval().requires_grad_(False);gate.load_state_dict(gck['gate130'])
    rows,devmanifest=fixtures(a.books);chunks,cal,manifest=corpus(a.books,6000000)
    assert not {r['sha256'] for r in manifest}&{r['sha256'] for r in devmanifest}
    expert=Suffix(chunks);words=Words(chunks)
    base=Unified(net,expert,gate);mixed=WordMix(net,expert,gate,words,0.)
    weight,grid=calibrate(base,words,cal);mixed.weight=weight
    train,dev,dmanifest=load_data(a.data);assert dmanifest['sha256']==ck['data_sha256']
    general=sample(dev,12623,256);nd=natural(dev,12622,128)
    with torch.no_grad():
        for r in rows[:5]:
            p=r['context'];y=r['target'][:24];x,t,n=batch([(p,y,'','')])
            mixed.weight=0.;assert torch.equal(mixed(x,n),base(x,n));mixed.weight=weight
            law=mixed(x,n).double().softmax(-1);st,an,q=mixed.prefill(p)
            for j,b in enumerate(y):
                np.testing.assert_allclose(q,law[0,len(p)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and abs(q.sum()-1)<1e-6
                st,q=mixed.advance(st,an,b)
        for rr in (general,nd):
            for i in range(0,len(rr),8):
                x,y,n=batch(rr[i:i+8]);assert torch.equal(mixed(x,n),base(x,n))
    print('RAW131_PARITY '+json.dumps(dict(raw_rollout=True,exact_rollback=True,chat_logits_exact=True)),flush=True)
    results={}
    for label,model in [('raw130',base),('word131',mixed)]:
        print('RAW131_MODEL '+label,flush=True);results[label]=run(model,rows)
    # Direct context-conditioned word ranking, separately from the deployed
    # byte beam, measures whether word candidate construction is the bottleneck.
    records=[]
    for r in rows[:48]:
        context,prefix=words.state(r['context']);assert prefix==b''
        cand=set(w for w,_ in words.count.most_common(64))
        if context:cand.update(words.one.get(context[-1],{}))
        if len(context)>1:cand.update(words.two.get(context[-2:],{}))
        one=words.one.get(context[-1],{}) if context else {};n=sum(one.values())
        b=words.two.get(context[-2:],{}) if len(context)>1 else {};m=sum(b.values())
        def prob(w):return (b.get(w,0)+8*(one.get(w,0)+16*words.count.get(w,0)/words.total)/(n+16))/(m+8)
        ranked=sorted(cand,key=lambda w:(-prob(w),w))[:5]
        records.append(dict(book=r['book'],target=r['word'].decode(),candidates=[w.decode() for w in ranked],top1=bool(ranked and ranked[0]==r['word']),top5=r['word'] in ranked))
    direct=dict(n=len(records),top1=sum(r['top1'] for r in records),top5=sum(r['top5'] for r in records))
    print('RAW131_DIRECT '+json.dumps(direct),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(weight=weight,calibration=grid,train_manifest=manifest,dev_manifest=devmanifest,results=results,
        direct=direct,records=records,raw_rollout=True,exact_rollback=True,chat_logits_exact=True,promotion=False),indent=2,allow_nan=False))
    print('RAW131_FINAL '+json.dumps(dict(weight=weight,chat_logits_exact=True,raw_rollout=True)),flush=True)
if __name__=='__main__':main()
