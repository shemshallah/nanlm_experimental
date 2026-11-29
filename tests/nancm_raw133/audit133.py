"""Raw133: learned signed word-context field, with open-vocabulary byte transport.
The training vocabulary and supervised windows come solely from Raw129 TRAIN.
Calibration selects the transport weight on separate CAL books. DEV is not
used for training or selecting the model. Existing chat path remains exact.
"""
import argparse,json,math,bisect
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import batch
from field127 import Chat127
from audit128 import fixtures,run,word_search,LETTERS,DELIMS
from audit129 import corpus,Suffix
from audit130 import Gate,Unified
from audit131 import WORD,WordMix,calibrate as calibrate131
from audit132 import ContextWords,verify_candidates
from train115 import digest

HORIZON=12
LETTERSET=set(map(int,LETTERS))
class Lexicon:
    def __init__(self,chunks,limit=8192):
        cnt=Counter(w.group() for c in chunks for w in WORD.finditer(c) if len(w.group())<=20)
        self.words=sorted(w for w,_ in cnt.most_common(limit))
        self.ids={w:i+1 for i,w in enumerate(self.words)}
        lower=Counter(w.group().lower() for c in chunks for w in WORD.finditer(c))
        self.inputs={w:i+1 for i,(w,_) in enumerate(lower.most_common(limit))}
        self.groups={}
        self.total=sum(cnt.values())
        self.coverage=sum(cnt[w] for w in self.words)/self.total
        print('RAW133_VOCAB '+json.dumps(dict(types=len(self.words),train_coverage=self.coverage)),flush=True)
    def encode(self,words):
        h=[self.inputs.get(w.lower(),0) for w in words[-HORIZON:]]
        return [0]*(HORIZON-len(h))+h
    def training(self,chunks):
        xx=[];yy=[]
        for c in chunks:
            seq=[m.group() for m in WORD.finditer(c)][1:-1]
            if len(seq)<=HORIZON:continue
            h=np.array([self.inputs.get(w.lower(),0) for w in seq],dtype=np.int32)
            y=np.array([self.ids.get(w,0) for w in seq],dtype=np.int32)
            xx.append(np.lib.stride_tricks.sliding_window_view(h,HORIZON)[:-1].copy())
            yy.append(y[HORIZON:])
        return np.concatenate(xx),np.concatenate(yy)
    @lru_cache(maxsize=32768)
    def branch(self,prefix):
        lo=bisect.bisect_left(self.words,prefix)
        hi=bisect.bisect_left(self.words,prefix+b'\xff')
        ids=[];branches=[]
        for i in range(lo,hi):
            w=self.words[i]
            ids.append(i+1);branches.append(w[len(prefix)] if len(w)>len(prefix) else 256)
        return np.asarray(ids,dtype=np.int64),np.asarray(branches,dtype=np.int64)

class Field(nn.Module):
    def __init__(self,nin,nout):
        super().__init__()
        self.embed=nn.Embedding(nin+1,96,padding_idx=0)
        self.gru=nn.GRU(96,192,batch_first=True)
        self.exchange=nn.Linear(192,192,bias=False)
        self.norm=nn.LayerNorm(192)
        self.read=nn.Linear(192,nout+1)
    def forward(self,x):
        h,_=self.gru(self.embed(x))
        h=h[:,-1]
        w=self.exchange.weight
        w=w/w.abs().sum(-1,keepdim=True).clamp_min(1.)
        p,n=(h+.5*F.linear(h.tanh(),w)).chunk(2,-1)
        signed=self.norm(torch.cat((p.tanh()*torch.sigmoid(p-n),n.tanh()*torch.sigmoid(n-p)),-1))
        return self.read(signed)

class NeuralWords:
    def __init__(self,lex,field):
        self.lex=lex;self.field=field
    def state(self,raw):
        if not raw:return (),b''
        ms=list(WORD.finditer(raw[-1024:]))
        if not ms:return (),b''
        if raw[-1] in LETTERSET:prefix=ms[-1].group();ms=ms[:-1]
        else:prefix=b''
        return tuple(self.lex.encode([m.group() for m in ms[-HORIZON:]])),prefix
    @lru_cache(maxsize=2048)
    @torch.no_grad()
    def distribution(self,context):
        if not context:context=(0,)*HORIZON
        return self.field(torch.tensor([context])).double().softmax(-1)[0].numpy()
    def law(self,raw,base):
        h,prefix=self.state(raw)
        if len(prefix)>20:return base
        q=self.distribution(h);ids,branches=self.lex.branch(prefix)
        if len(ids)==0:return base
        a=np.bincount(branches,weights=q[ids],minlength=257)
        mass=a.sum()
        if mass<=0:return base
        p=np.zeros(256,dtype=np.float64)
        if not prefix:
            p[LETTERS]=base[LETTERS].sum()*a[LETTERS]/max(a[LETTERS].sum(),1e-300)
            p[DELIMS]=base[DELIMS]
        else:
            p[LETTERS]=a[LETTERS]/mass
            p[DELIMS]=a[256]/mass*base[DELIMS]/max(base[DELIMS].sum(),1e-300)
        # Unknown class leaves residual probability in the inherited law.
        # Prefix-dependent attenuation prevents a tiny known-word prefix
        # mass from overwhelming the open-vocabulary spelling path.
        trust=mass/(mass+q[0]*max(.002,.35**len(prefix)))
        return (1-trust)*base+trust*p/p.sum()
    def candidates(self,raw,n=48):
        h,prefix=self.state(raw);assert prefix==b''
        q=self.distribution(h)
        ii=np.argsort(-q[1:],kind='stable')[:n]
        return [self.lex.words[int(i)] for i in ii]

class NeuralMix(WordMix):
    def __init__(self,base,expert,gate,words,w131,learned,weight):
        super().__init__(base,expert,gate,words,w131)
        self.learned=learned;self.neural_weight=weight
    def law(self,q0,q1,prompt,history):
        p=super().law(q0,q1,prompt,history)
        if self.neural_weight==0. or prompt.startswith(b'User: '):return p
        q=self.learned.law(prompt+history,p)
        return (1-self.neural_weight)*p+self.neural_weight*q

@torch.no_grad()
def calibrate(net,learned,cal):
    weights=np.array([0.,.1,.2,.35,.5,.65,.8]);loss=np.zeros(len(weights));n=0
    for i in range(0,len(cal),8):
        rr=cal[i:i+8];x,y,p=batch(rr);q=net(x,p).double().softmax(-1).numpy()
        for k,(h,t,*_) in enumerate(rr):
            for j,b in enumerate(t):
                v=q[k,len(h)-1+j];w=learned.law(h+t[:j],v)
                loss-=np.log2(np.maximum(1e-300,(1-weights)*v[b]+weights*w[b]));n+=1
    loss/=n;w=float(weights[np.argmin(loss)])
    print('RAW133_CAL '+json.dumps(dict(weights=weights.tolist(),bpb=loss.tolist(),selected=w,bytes=n)),flush=True)
    return w,loss.tolist()

@torch.no_grad()
def search_audit(model,words,learned,rows):
    records=[]
    for r in rows[:48]:
        p=r['context'];beam=word_search(model,p)
        local=words.candidates(p,48);neural=learned.candidates(p,48)
        union=set(beam)|set(local)|set(neural)
        ranked,nodes=verify_candidates(model,p,union)
        h,_=learned.state(p)
        q=learned.distribution(h);wrong=learned.distribution(tuple(reversed(h)))
        target=learned.lex.ids.get(r['word'],0)
        records.append(dict(book=r['book'],target=r['word'].decode(),in_vocab=bool(target),
            local_hit=r['word'] in local,neural_hit=r['word'] in neural,union_hit=r['word'] in union,
            verified1=bool(ranked and ranked[0]==r['word']),verified5=r['word'] in ranked,
            candidates=[w.decode() for w in ranked],nodes=nodes,
            true_nll=-math.log(max(q[target],1e-300)),reversed_nll=-math.log(max(wrong[target],1e-300))))
    summary={k:sum(r[k] for r in records) for k in ('in_vocab','local_hit','neural_hit','union_hit','verified1','verified5','nodes')}
    summary.update(n=len(records),true_nll=float(np.mean([r['true_nll'] for r in records])),
        reversed_nll=float(np.mean([r['reversed_nll'] for r in records])))
    print('RAW133_SEARCH '+json.dumps(summary),flush=True)
    return dict(summary=summary,records=records)

@torch.no_grad()
def calibration_word_audit(lex,field,cal):
    """Independent complete-word targets; unknown is not a correct word."""
    xx=[];yy=[]
    for h,t,*_ in cal:
        raw=h+t;matches=list(WORD.finditer(raw))
        for i,m in enumerate(matches):
            if m.start()<len(h) or m.end()>=len(raw) or i<HORIZON:continue
            if len(m.group())>20:continue
            xx.append(lex.encode([z.group() for z in matches[i-HORIZON:i]]))
            yy.append(lex.ids.get(m.group(),0))
    assert xx
    x=torch.tensor(xx);y=torch.tensor(yy);known=y!=0
    logits=torch.cat([field(z) for z in x.split(128)])
    reversed_logits=torch.cat([field(z.flip(-1)) for z in x.split(128)])
    # Rank actual words only; do not credit a prediction of the escape class.
    top=logits[:,1:].topk(min(5,logits.shape[-1]-1),dim=-1).indices+1
    hit1=(top[:,0]==y)&known;hit5=(top==y[:,None]).any(-1)&known
    ans=dict(n=len(y),known=int(known.sum()),top1=int(hit1.sum()),top5=int(hit5.sum()),
        ce=float(F.cross_entropy(logits,y)),reverse_ce=float(F.cross_entropy(reversed_logits,y)),
        known_ce=float(F.cross_entropy(logits[known],y[known])) if known.any() else None,
        known_reverse_ce=float(F.cross_entropy(reversed_logits[known],y[known])) if known.any() else None)
    print('RAW133_WORD_CAL '+json.dumps(ans),flush=True)
    return ans

def preflight():
    """Exercise real token extraction, case folding, window alignment,
    signed-field gradients, and open-vocabulary normalized transport."""
    toy=[b'One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen.']
    lex=Lexicon(toy,limit=32)
    assert b'one' in lex.inputs and b'One' in lex.ids
    x,y=lex.training(toy)
    assert x.shape[1]==HORIZON and x.shape[0]==len(y)>0
    assert lex.inputs[b'two']==x[0,0]
    assert lex.ids[b'fourteen']==y[0]
    ids,branches=lex.branch(b'th')
    assert len(ids)>0 and all(lex.words[i-1].startswith(b'th') for i in ids)
    field=Field(len(lex.inputs),len(lex.words))
    z=field(torch.from_numpy(x).long())
    loss=F.cross_entropy(z,torch.from_numpy(y).long());loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in field.parameters())
    field.eval().requires_grad_(False);nw=NeuralWords(lex,field)
    base=np.full(256,1/256,dtype=np.float64)
    for raw in (b'One two three ',b'One two th',b'One two qzxv'):
        q=nw.law(raw,base)
        assert np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-9
    assert np.array_equal(nw.law(b'One two qzxv',base),base)
    print('RAW133_PREFLIGHT '+json.dumps(dict(tokenization=True,alignment=True,gradients=True,normalization=True,escape=True)),flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','selector','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=2048);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(13301);preflight();torch.manual_seed(13301);rng=np.random.default_rng(13302)
    ck=torch.load(a.parent,map_location='cpu',weights_only=True);gc=torch.load(a.selector,map_location='cpu',weights_only=True)
    assert gc['parent_sha256']==digest(a.parent)
    net=Chat127().eval().requires_grad_(False);net.load_state_dict(ck['chat127']);net.scale127=1.
    gate=Gate().eval().requires_grad_(False);gate.load_state_dict(gc['gate130'])
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    expert=Suffix(chunks);words=ContextWords(chunks)
    lex=Lexicon(chunks);xx,yy=lex.training(chunks)
    field=Field(len(lex.inputs),len(lex.words))
    opt=torch.optim.AdamW(field.parameters(),lr=.002,weight_decay=.01)
    trace=[]
    for i in range(a.steps):
        ix=rng.integers(len(yy),size=128)
        x=torch.from_numpy(xx[ix]).long();y=torch.from_numpy(yy[ix]).long()
        logits=field(x);loss=F.cross_entropy(logits,y)
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(field.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i==0 or (i+1)%256==0 or i+1==a.steps:
            item=dict(step=i+1,train_ce=float(loss.detach()),train_top1=float((logits.argmax(-1)==y).float().mean()))
            trace.append(item);print('RAW133_TRACE '+json.dumps(item),flush=True)
    field.eval().requires_grad_(False);learned=NeuralWords(lex,field)
    word_cal=calibration_word_audit(lex,field,cal)
    core=Unified(net,expert,gate);w131,grid131=calibrate131(core,words,cal)
    prior=WordMix(net,expert,gate,words,w131)
    weight,grid=calibrate(prior,learned,cal)
    model=NeuralMix(net,expert,gate,words,w131,learned,weight)
    with torch.no_grad():
        for r in rows[:5]:
            p=r['context'];y=r['target'][:24];x,t,n=batch([(p,y,'','')])
            model.neural_weight=0.;assert torch.equal(model(x,n),prior(x,n));model.neural_weight=weight
            law=model(x,n).double().softmax(-1);st,an,q=model.prefill(p)
            for j,b in enumerate(y):
                np.testing.assert_allclose(q,law[0,len(p)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and abs(q.sum()-1)<1e-6
                st,q=model.advance(st,an,b)
        chat=[(b'User: What is the color of grass?\nAssistant: ',b'Green.','a','chat'),
              (b'User: A=red B=blue. Return B.\nAssistant: ',b'blue','b','chat')]
        x,y,p=batch(chat);assert torch.equal(core(x,p),model(x,p))
    results={}
    for label,m in [('word131',prior),('neural133',model)]:
        print('RAW133_MODEL '+label,flush=True);results[label]=run(m,rows)
    search=search_audit(model,words,learned,rows)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(field133=field.state_dict(),optimizer133=opt.state_dict(),words=lex.words,inputs=lex.inputs,
        parent_sha256=digest(a.parent),selector_sha256=digest(a.selector),weight131=w131,weight133=weight,steps=a.steps),a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(weight131=w131,weight133=weight,grid131=grid131,grid133=grid,trace=trace,
        results=results,search=search,word_cal=word_cal,train_manifest=tm,dev_manifest=dm,causal_parity=True,exact_rollback=True,promotion=False),indent=2,allow_nan=False))
    print('RAW133_FINAL '+json.dumps(dict(weight131=w131,weight133=weight,steps=a.steps,parameters=sum(p.numel() for p in field.parameters()))),flush=True)
if __name__=='__main__':main()
