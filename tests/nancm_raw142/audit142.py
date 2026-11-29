"""Raw142: extend the unified recurrent word field from 12 to 48 words.

Preserve all Raw135 tensors and both Adam groups. The only additional
parameters are 36 older-position attention biases. Exact 12-word execution
is retained before training, and short-window replay protects it thereafter.
All new long windows are sampled within SHA-verified TRAIN books.
"""
import argparse,json,math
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
from audit131 import WORD,WordMix
from audit132 import ContextWords
from audit133 import Lexicon,NeuralWords,NeuralMix,calibrate,search_audit
from audit134 import Field134,word_panel
from audit135 import expanded,fresh_rows,prefix_groups,prefix_loss
from audit137 import bounded_search
from train115 import digest

SHORT=12
LONG=48
LETTERSET=set(b'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')

def encode(lex,words):
    h=[lex.inputs.get(w.lower(),0) for w in words[-LONG:]]
    return [-1]*(LONG-len(h))+h

class Field142(Field134):
    def __init__(self,nin,nout):
        super().__init__(nin,nout)
        self.position142=nn.Parameter(torch.full((LONG-SHORT,),-1.5))
        self.scale134=1.
        self.enabled142=True
    def long(self,x):
        states,_=self.gru(self.embed(x))
        h=states[:,-1]
        w=self.exchange.weight
        w=w/w.abs().sum(-1,keepdim=True).clamp_min(1.)
        p,n=(h+.5*F.linear(h.tanh(),w)).chunk(2,-1)
        signed=self.norm(torch.cat((p.tanh()*torch.sigmoid(p-n),n.tanh()*torch.sigmoid(n-p)),-1))
        logits=self.read(signed)
        q=self.query134(h);k=self.key134(states)
        pos=torch.cat((self.position142,self.position134))[-x.shape[-1]:]
        score=torch.einsum('bd,btd->bt',q,k)/math.sqrt(96.)+pos
        mem=torch.einsum('bt,btd->bd',score.softmax(-1),self.value134(states))
        w=self.cross134.weight
        w=w/w.abs().sum(-1,keepdim=True).clamp_min(1.)
        p,n=(mem+.5*F.linear(mem.tanh(),w)).chunk(2,-1)
        s=self.norm134(torch.cat((p.tanh()*torch.sigmoid(p-n),n.tanh()*torch.sigmoid(n-p)),-1))
        gate=self.gate134(torch.cat((h,mem),-1)).sigmoid()
        r=self.out134(s*gate).tanh()
        return logits+self.scale134*F.linear(r,self.read.weight)
    def forward(self,x):
        short=x[:,-SHORT:].clamp_min(0)
        if not self.enabled142 or x.shape[1]<=SHORT:
            return super().forward(short)
        # Negative sentinel is padding, not the learned unknown-word ID.
        # Group by true history length so no padding enters the long GRU.
        lengths=(x>=0).sum(-1).clamp_min(SHORT)
        if int(lengths.min())==LONG:return self.long(x)
        out=self.read.weight.new_empty((len(x),self.read.out_features))
        for l in lengths.unique().tolist():
            ix=torch.where(lengths==l)[0]
            v=x[ix,-l:].clamp_min(0)
            z=super().forward(v) if l==SHORT else self.long(v)
            out=out.index_copy(0,ix,z)
        return out

class LongWords(NeuralWords):
    def state(self,raw):
        if not raw:return tuple([-1]*LONG),b''
        matches=list(WORD.finditer(raw[-2048:]))
        if not matches:return tuple([-1]*LONG),b''
        if raw[-1] in LETTERSET:
            prefix=matches[-1].group();matches=matches[:-1]
        else:prefix=b''
        return tuple(encode(self.lex,[m.group() for m in matches[-LONG:]])),prefix
    @lru_cache(maxsize=2048)
    @torch.no_grad()
    def distribution(self,context):
        if not context:context=tuple([-1]*LONG)
        return self.field(torch.tensor([context])).double().softmax(-1)[0].numpy()

class Stream:
    """Compact book-local token streams; sample windows without allocating
    an O(corpus_words * horizon) matrix."""
    def __init__(self,lex,chunks,horizon):
        self.horizon=horizon;self.x=[];self.y=[];counts=[]
        for c in chunks:
            words=[m.group() for m in WORD.finditer(c)][1:-1]
            if len(words)<=horizon:continue
            self.x.append(np.fromiter((lex.inputs.get(w.lower(),0) for w in words),np.int16,len(words)))
            self.y.append(np.fromiter((lex.ids.get(w,0) for w in words),np.int16,len(words)))
            counts.append(len(words)-horizon)
        self.ends=np.cumsum(counts,dtype=np.int64)
        assert len(self.ends) and self.ends[-1]>0
    def __len__(self):return int(self.ends[-1])
    def sample(self,rng,n):
        ix=rng.integers(len(self),size=n)
        books=np.searchsorted(self.ends,ix,side='right')
        x=np.empty((n,self.horizon),dtype=np.int64);y=np.empty(n,dtype=np.int64)
        for i,(b,k) in enumerate(zip(books,ix)):
            start=int(k)-(int(self.ends[b-1]) if b else 0)
            x[i]=self.x[b][start:start+self.horizon]
            y[i]=self.y[b][start+self.horizon]
        return torch.from_numpy(x),torch.from_numpy(y)

def panel48(lex,rows):
    # Same positions, same case-sensitive labels and same book keys as Raw135.
    xx=[];yy=[];books=[]
    for h,t,key,*_ in rows:
        raw=h+t;matches=list(WORD.finditer(raw))
        for i,m in enumerate(matches):
            if m.start()<len(h) or m.end()>=len(raw) or i<SHORT:continue
            if not 1<=len(m.group())<=20:continue
            xx.append(encode(lex,[z.group() for z in matches[max(0,i-LONG):i]]))
            yy.append(lex.ids.get(m.group(),0));books.append(key)
    x=torch.tensor(xx);y=torch.tensor(yy)
    sx,sy,sb=word_panel(lex,rows)
    assert torch.equal(x[:,-SHORT:].clamp_min(0),sx) and torch.equal(y,sy) and books==sb
    return x,y,books

@torch.no_grad()
def measure(field,panel,long):
    x,y,books=panel;known=y!=0
    v=x if long else x[:,-SHORT:].clamp_min(0)
    def pred(a):return torch.cat([field(b) for b in a.split(128)])
    z=pred(v);top=z[:,1:].topk(5,dim=-1).indices+1
    rev=v.clone()
    if long:
        for i,row in enumerate(v):
            ix=torch.where(row>=0)[0];rev[i,ix]=row[ix].flip(0)
    else:rev=v.flip(-1)
    r=pred(rev)
    # Counterfactual: retain the most recent 12 words but replace the older
    # prefix with a different held-out book's history. Never used in training.
    counter=None
    if long:
        other=v.clone();keys=np.asarray(books)
        for i in range(len(v)):
            j=(i+max(1,len(v)//2))%len(v)
            while keys[j]==keys[i]:j=(j+1)%len(v)
            other[i,:-SHORT]=v[j,:-SHORT]
        counter=float(F.cross_entropy(pred(other),y))
    return dict(n=len(y),books=len(set(books)),known=int(known.sum()),
        top1=int(((top[:,0]==y)&known).sum()),top5=int(((top==y[:,None]).any(-1)&known).sum()),
        ce=float(F.cross_entropy(z,y)),known_ce=float(F.cross_entropy(z[known],y[known])),
        reverse_ce=float(F.cross_entropy(r,y)),unrelated_old_prefix_ce=counter,
        mean_context=float((x>=0).sum(-1).float().mean()))

def preflight():
    torch.manual_seed(14200)
    p=Field134(31,31).eval();p.scale134=1.
    q=Field142(31,31).eval();load=q.load_state_dict(p.state_dict(),strict=False)
    assert load.missing_keys==['position142'] and not load.unexpected_keys
    x=torch.randint(0,32,(4,LONG))
    q.enabled142=False;assert torch.equal(p(x[:,-SHORT:]),q(x))
    q.enabled142=True;short=x.clone();short[:,:-SHORT]=-1
    assert torch.equal(p(short[:,-SHORT:]),q(short))
    mix=x.clone();mix[0,:-SHORT]=-1;mix[1,:-23]=-1
    torch.testing.assert_close(q(mix),torch.cat([q(z[None]) for z in mix]),rtol=2e-5,atol=2e-6)
    F.cross_entropy(q(x),torch.arange(4)).backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in q.parameters())
    print('RAW142_PREFLIGHT '+json.dumps(dict(rollback=True,short_parity=True,variable_length=True,gradient=True)),flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=8192);a=ap.parse_args()
    torch.set_num_threads(2);preflight();torch.manual_seed(14201);rng=np.random.default_rng(14202)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw135';wc=ck['word_checkpoint']
    net=Chat127().eval().requires_grad_(False);net.load_state_dict(ck['chat_checkpoint']['chat127']);net.scale127=1.
    gate=Gate().eval().requires_grad_(False);gate.load_state_dict(ck['selector_checkpoint']['gate130'])
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    expert=Suffix(chunks);words=ContextWords(chunks);lex=Lexicon(chunks)
    assert lex.words==wc['words'] and lex.inputs==wc['inputs']
    more,em=expanded(a.books,tm,64000000)
    assert not {r['sha256'] for r in em}&{r['sha256'] for r in dm}
    stream=Stream(lex,more,LONG);replay=Stream(lex,chunks,SHORT)
    print('RAW142_DATA '+json.dumps(dict(train_books=len(em),expanded_bytes=sum(map(len,more)),long_windows=len(stream),replay_windows=len(replay))),flush=True)
    del more
    old=Field134(len(lex.inputs),len(lex.words)).eval().requires_grad_(False)
    old.load_state_dict(wc['field134']);old.scale134=1.
    field=Field142(len(lex.inputs),len(lex.words))
    load=field.load_state_dict(wc['field134'],strict=False)
    assert load.missing_keys==['position142'] and not load.unexpected_keys
    oldparams=[p for n,p in field.named_parameters() if '134' not in n and '142' not in n]
    attnparams=[p for n,p in field.named_parameters() if '134' in n]
    opt=torch.optim.AdamW(oldparams,lr=.002,weight_decay=.01)
    opt.add_param_group({'params':attnparams,'lr':.001,'weight_decay':.01})
    opt.load_state_dict(wc['optimizer134'])
    expected=[wc['inherited_steps'],wc['additional_steps']]
    for group,step in zip(opt.param_groups,expected):
        assert all(int(opt.state[p]['step'])==step for p in group['params'])
    opt.param_groups[0]['lr']=.0004;opt.param_groups[1]['lr']=.00025
    opt.add_param_group({'params':[field.position142],'lr':.0005,'weight_decay':.01})
    cp=panel48(lex,cal);dp=panel48(lex,[(r['context'],r['target'],r['book'],'dev') for r in rows])
    fp=panel48(lex,fresh_rows(a.books,rows,dm))
    panels=[('cal',cp),('dev',dp),('fresh',fp)]
    field.enabled142=False
    with torch.no_grad():assert torch.equal(old(dp[0][:16,-SHORT:].clamp_min(0)),field(dp[0][:16]))
    field.enabled142=True
    before={k:measure(old,p,False) for k,p in panels}
    initial={k:measure(field,p,True) for k,p in panels}
    print('RAW142_BASE '+json.dumps(dict(inherited=before,untrained_long=initial)),flush=True)
    g1,s1=prefix_groups(lex,1);g2,s2=prefix_groups(lex,2);trace=[]
    for i in range(a.steps):
        # Long contexts learn from expanded corpus; short replay uses the
        # original 12-word route, not truncated long-state approximations.
        x,y=stream.sample(rng,64);rx,ry=replay.sample(rng,32)
        z=field(x);rz=field(rx)
        ce=F.cross_entropy(z,y);short_ce=F.cross_entropy(rz,ry)
        p1=prefix_loss(z,y,g1,s1);p2=prefix_loss(z,y,g2,s2)
        with torch.no_grad():teacher=old(rx).softmax(-1)
        keep=F.kl_div(rz.log_softmax(-1),teacher,reduction='batchmean')
        loss=ce+.5*short_ce+.12*p1+.08*p2+.05*keep
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(field.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i==0 or (i+1)%512==0 or i+1==a.steps:
            item=dict(step=i+1,long_ce=float(ce.detach()),short_ce=float(short_ce.detach()),
                prefix1=float(p1.detach()),prefix2=float(p2.detach()),retain=float(keep.detach()))
            trace.append(item);print('RAW142_TRACE '+json.dumps(item),flush=True)
    field.eval().requires_grad_(False)
    for group,step in zip(opt.param_groups,expected+[0]):
        assert all(int(opt.state[p]['step'])==step+a.steps for p in group['params'])
    final={k:measure(field,p,True) for k,p in panels}
    short_final={k:measure(field,p,False) for k,p in panels}
    print('RAW142_WORD '+json.dumps(dict(baseline=before,untrained_long=initial,final=final,short_after=short_final)),flush=True)
    inherited=NeuralWords(lex,old);learn=LongWords(lex,field)
    w131=wc['weight131'];oldweight=wc['weight134']
    prior=WordMix(net,expert,gate,words,w131)
    baseline=NeuralMix(net,expert,gate,words,w131,inherited,oldweight)
    weight,grid=calibrate(prior,learn,cal)
    model=NeuralMix(net,expert,gate,words,w131,learn,weight)
    with torch.no_grad():
        for r in rows[:5]:
            h=r['context'];t=r['target'][:32];x,y,n=batch([(h,t,'','')])
            law=model(x,n).double().softmax(-1);st,an,q=model.prefill(h)
            for j,b in enumerate(t):
                np.testing.assert_allclose(q,law[0,len(h)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and abs(q.sum()-1)<1e-6
                st,q=model.advance(st,an,b)
        x,y,n=batch([(b'User: Color?\nAssistant: ',b'Blue.','a','chat')])
        assert torch.equal(model(x,n),baseline(x,n))
    results={};cert={}
    for label,m,l in [('joint135',baseline,inherited),('long142',model,learn)]:
        print('RAW142_MODEL '+label,flush=True);results[label]=run(m,rows)
        records=[]
        for r in rows:
            h=r['context'];seed=set(word_search(m,h))|set(words.candidates(h,32))|set(l.candidates(h,32))
            f=bounded_search(m,h,budget=1024,seed=sorted(seed));rank=f['words']
            records.append(dict(book=r['book'],target=r['word'].decode(),rank=[w.decode() for w in rank],
                certified=f['certified'],top1=bool(rank and rank[0]==r['word']),top5=r['word'] in rank))
        stats={k:sum(r[k] for r in records) for k in ('certified','top1','top5')};stats['n']=len(records)
        print('RAW142_CERT '+json.dumps(dict(label=label,**stats)),flush=True)
        cert[label]=dict(summary=stats,records=records)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(ck);payload.update(architecture='Raw142',parent_sha256=sha,
        word_checkpoint=dict(field142=field.state_dict(),optimizer142=opt.state_dict(),words=lex.words,inputs=lex.inputs,
            weight131=w131,weight142=weight,horizon=LONG,optimizer_steps=[v+a.steps for v in expected+[0]]))
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,weight=weight,grid=grid,trace=trace,
        word=dict(baseline=before,untrained_long=initial,final=final,short_after=short_final),
        results=results,certified=cert,expanded_manifest=em,train_manifest=tm,dev_manifest=dm,
        causal_parity=True,chat_exact=True,initial_rollback=True,optimizer_history=True,promotion=False),
        indent=2,allow_nan=False))
    print('RAW142_FINAL '+json.dumps(dict(weight=weight,steps=a.steps,optimizer_steps=[v+a.steps for v in expected+[0]],
        causal_parity=True,chat_exact=True)),flush=True)
if __name__=='__main__':main()
