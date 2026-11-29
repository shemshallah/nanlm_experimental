"""Raw154: learned causal contextual occurrence pointer, open vocabulary.
Rank objective acts on aggregated complete-word events, not byte proxies.
Sparse pointer supports literal previously observed OOV words. Exact
Bayesian event mixture preserves the inherited Raw153 open byte law.
No inherited weights or optimizer histories are modified.
"""
import argparse,json,math,hashlib
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import batch
from audit128 import fixtures,run,LETTERS,DELIMS
from audit129 import corpus,Suffix
from audit131 import WORD
from audit132 import ContextWords
from audit133 import Lexicon
from audit135 import expanded
from audit137 import target_mass
from audit138 import Transport,LETTERSET
from audit149 import Training,cal_score
from audit151 import AdaptiveModel
from audit153 import load_model,fresh,audit_words,compare
from train115 import digest

N=96
D=13
H=1024

def completed(raw):
    raw=raw[-H:]
    ms=list(WORD.finditer(raw))
    if raw and raw[-1] in LETTERSET and ms:ms=ms[:-1]
    # Leading word may be truncated by the bounded window.
    if ms and ms[0].start()==0:ms=ms[1:]
    return [m.group() for m in ms]

class Occurrences:
    def __init__(self,lex,weight):
        self.lex=lex
        e=weight.detach().cpu().numpy().copy()
        self.e=e/np.maximum(np.linalg.norm(e,axis=1,keepdims=True),1e-8)
    def feature(self,raw,query=None):
        seq=completed(raw)
        q=seq[-4:] if query is None else query[-4:]
        q=[w.lower() for w in q]
        q=[None]*(4-len(q))+q
        qi=np.asarray([self.lex.inputs.get(w,0) for w in q])
        lower=[w.lower() for w in seq]
        si=np.asarray([self.lex.inputs.get(w,0) for w in lower],dtype=np.int64)
        cnt=Counter(seq)
        candidates=[];x=np.zeros((N,D),np.float32);groups=np.zeros(N,np.int64)
        ids={}
        for j in range(max(0,len(seq)-N),len(seq)):
            w=seq[j]
            if not 1<=len(w)<=20:continue
            i=len(candidates);candidates.append(w)
            ident=ids.setdefault(w,len(ids)+1);groups[i]=ident
            ctx=lower[max(0,j-4):j]
            ctx=[None]*(4-len(ctx))+ctx
            ci=np.asarray([self.lex.inputs.get(v,0) for v in ctx])
            exact=[float(a is not None and a==b) for a,b in zip(q,ctx)]
            sim=(self.e[qi]*self.e[ci]).sum(-1)*(qi!=0)*(ci!=0)
            x[i]=[*exact,*sim,1/(1+math.log1p(len(seq)-1-j)),
                math.log1p(cnt[w])/4.,len(w)/20.,float(w[:1].isupper()),1.]
        mask=np.arange(N)<len(candidates)
        return x,mask,groups,candidates,ids

class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.rank=nn.Sequential(nn.Linear(D,48),nn.GELU(),nn.Linear(48,24),nn.GELU(),nn.Linear(24,1))
        self.escape=nn.Sequential(nn.Linear(D+1,24),nn.GELU(),nn.Linear(24,1))
    def forward(self,x,mask):
        logits=self.rank(x).squeeze(-1).masked_fill(~mask,-1e9)
        pool=x.masked_fill(~mask[...,None],-1e9).amax(1)
        pool=torch.where(mask.any(-1)[:,None],pool,torch.zeros_like(pool))
        esc=self.escape(torch.cat((pool,mask.sum(-1,keepdim=True)/N),-1))
        return torch.cat((esc,logits),-1).softmax(-1)

def packed(occ,raws,ys,queries=None):
    records=[occ.feature(r,None if queries is None else queries[i]) for i,r in enumerate(raws)]
    x,mask,groups,_,ids=zip(*records)
    y=[d.get(w,0) for d,w in zip(ids,ys)]
    return (torch.tensor(np.stack(x)),torch.tensor(np.stack(mask)),
        torch.tensor(np.stack(groups)),torch.tensor(y))

def aggregate(net,pack):
    x,m,g,y=pack
    p=net(x,m)
    index=torch.cat((torch.zeros((len(g),1),dtype=torch.long),g),-1)
    return torch.zeros_like(p).scatter_add(1,index,p),y

class Sample(Training):
    def sample(self,rng,n):
        raw=[];gold=[]
        for i in rng.choice(self.valid,n):
            c=self.chunks[i];at=int(rng.choice(self.pos[i]));m=WORD.match(c,at)
            raw.append(c[max(0,at-H):at]);gold.append(m.group())
        return raw,gold

class Memory:
    def __init__(self,occ,net):
        self.occ=occ;self.net=net
    @lru_cache(maxsize=8192)
    @torch.no_grad()
    def predict(self,raw):
        x,m,g,words,ids=self.occ.feature(raw)
        p=self.net(torch.tensor(x[None]),torch.tensor(m[None]))[0].double().numpy()
        masses={}
        for w,v in zip(words,p[1:]):masses[w]=masses.get(w,0.)+float(v)
        total=sum(masses.values())
        if not total:return 0.,()
        return total,tuple(sorted((w,v/total) for w,v in masses.items()))

class CopyTransport(Transport):
    def __init__(self,mem,alpha):
        self.mem=mem;self.alpha=alpha
    def start(self,raw):
        if not self.alpha or not raw or raw[-1] in LETTERSET:return (0.,(),b'')
        mass,words=self.mem.predict(raw[-H:])
        return (min(.999,self.alpha*mass),words,b'')
    def source(self,record,p):
        weight,words,prefix=record
        if not weight:return p
        a=np.zeros(257,dtype=np.float64)
        for w,v in words:
            if w.startswith(prefix):a[w[len(prefix)] if len(w)>len(prefix) else 256]+=v
        mass=a.sum();assert mass>0
        q=np.zeros(256,dtype=np.float64)
        if not prefix:
            q[LETTERS]=p[LETTERS].sum()*a[LETTERS]/mass
            q[DELIMS]=p[DELIMS]
        else:
            q[LETTERS]=a[LETTERS]/mass
            q[DELIMS]=a[256]/mass*p[DELIMS]/max(float(p[DELIMS].sum()),1e-300)
        assert abs(q.sum()-1)<1e-8
        return q/q.sum()

class CopyModel(AdaptiveModel):
    def __init__(self,base,mem,alpha):
        nn.Module.__init__(self);self.base=base;self.transport=CopyTransport(mem,alpha)

@torch.no_grad()
def events(rows):
    raw=[];gold=[];keys=[]
    for h,t,k,*_ in rows:
        text=h+t
        for m in WORD.finditer(text):
            if m.start()<len(h) or m.end()>=len(text):continue
            raw.append(text[:m.start()]);gold.append(m.group());keys.append(k)
    return raw,gold,keys

@torch.no_grad()
def control(net,occ,rows):
    raw,gold,keys=events(rows)
    wrong=[]
    for i in range(len(raw)):
        j=(i+len(raw)//2)%len(raw)
        while keys[j]==keys[i]:j=(j+1)%len(raw)
        wrong.append(completed(raw[j])[-4:])
    out={}
    for label,query in [('correct',None),('unrelated',wrong)]:
        nll=0.;hit=one=five=oov=0
        for i in range(0,len(raw),128):
            rr=raw[i:i+128];yy=gold[i:i+128]
            pack=packed(occ,rr,yy,None if query is None else query[i:i+128])
            p,y=aggregate(net,pack)
            nll+=float(-p.gather(1,y[:,None]).clamp_min(1e-30).log().sum())
            rank=p[:,1:].topk(5).indices+1
            hit+=int((y!=0).sum());one+=int((rank[:,0]==y).sum());five+=int((rank==y[:,None]).any(-1).sum())
            oov+=sum(int(v!=0 and w not in occ.lex.ids) for v,w in zip(y.tolist(),yy))
        out[label]=dict(n=len(raw),coverage=hit,top1=one,top5=five,oov_recoverable=oov,ce=nll/len(raw))
    return out

@torch.no_grad()
def calibration(base,mem,rows):
    grid=np.asarray([0.,.025,.05,.1,.2,.35,.5])
    loss=np.zeros(len(grid));wordloss=np.zeros(len(grid));n=wn=0
    transports=[CopyTransport(mem,float(v)) for v in grid]
    for i in range(0,len(rows),8):
        rr=rows[i:i+8];x,y,p=batch(rr);laws=base(x,p).double().softmax(-1).numpy()
        for k,(h,t,*_) in enumerate(rr):
            raw=h+t;recs=[tr.start(h) for tr in transports]
            for j,b in enumerate(t):
                q=laws[k,len(h)-1+j]
                for g,tr in enumerate(transports):
                    z=tr.law(recs[g],q)
                    loss[g]-=math.log2(max(float(z[b]),1e-300))
                    recs[g]=tr.update(recs[g],q,b,raw[:len(h)+j+1])
                n+=1
            for m in WORD.finditer(raw):
                a,b=m.span()
                if a<len(h) or b>=len(raw) or a==0 or raw[a-1] in LETTERSET:continue
                w=m.group();p=laws[k,a-1:b]
                inherited=float(np.prod(p[np.arange(len(w)),list(w)]))*float(p[-1,DELIMS].sum())
                prob,items=mem.predict(raw[:a][-H:]);lexical=float(p[0,LETTERS].sum())*dict(items).get(w,0.)
                gate=np.minimum(.999,grid*prob)
                wordloss-=np.log(np.maximum((1-gate)*inherited+gate*lexical,1e-300));wn+=1
    loss/=n;wordloss/=wn
    report=[dict(alpha=float(a),bpb=float(b),event_ce=float(c)) for a,b,c in zip(grid,loss,wordloss)]
    eligible=[r for r in report if r['event_ce']<=report[0]['event_ce']+1e-8]
    best=min(eligible,key=lambda v:(v['bpb'],v['alpha']))
    if best['bpb']>report[0]['bpb']-.001:best=report[0]
    print('RAW154_CAL '+json.dumps(dict(grid=report,selected=best,bytes=n,events=wn)),flush=True)
    return best['alpha'],report

@torch.no_grad()
def checks(base,mem,rows):
    zero=CopyModel(base,mem,0.);forced=CopyModel(base,mem,.5);n=0
    for r in rows[:5]:
        h=r['context'];t=r['target'][:32];x,y,p=batch([(h,t,'','')])
        assert torch.equal(zero(x,p),base(x,p))
        law=forced(x,p).double().softmax(-1);st,an,q=forced.prefill(h)
        for j,b in enumerate(t):
            np.testing.assert_allclose(q,law[0,len(h)-1+j].numpy(),rtol=3e-4,atol=3e-6)
            assert np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-6
            st,q=forced.advance(st,an,b)
        g,items,_=forced.transport.start(h);_,_,p=base.prefill(h)
        words=[r['word']]+[w for w,v in sorted(items,key=lambda v:-v[1])[:3]]
        for w in words:
            expect=(1-g)*target_mass(base,h,w)+g*float(p[LETTERS].sum())*dict(items).get(w,0.)
            np.testing.assert_allclose(target_mass(forced,h,w),expect,rtol=2e-7,atol=1e-12);n+=1
    x,y,p=batch([(b'User: Color?\\nAssistant: ',b'Blue.','a','chat')])
    assert torch.equal(forced(x,p),base(x,p))
    print('RAW154_PARITY '+json.dumps(dict(events=n,causal=True,rollback=True,chat_exact=True)),flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=2048);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(15400);rng=np.random.default_rng(15401)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw153'
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {r['sha256'] for r in tm+em}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);expert=Suffix(chunks);words=ContextWords(chunks)
    b,rw=load_model(ck,lex,expert,words)
    sc=ck['transport153'];base=AdaptiveModel(b,rw,sc['coef'],sc['alpha'])
    occ=Occurrences(lex,rw.field.embed.weight);net=Pointer();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    train=Sample(more);trace=[]
    for i in range(a.steps):
        raw,y=train.sample(rng,48);pack=packed(occ,raw,y)
        p,g=aggregate(net,pack);gold=p.gather(1,g[:,None]).squeeze(1).clamp_min(1e-30)
        known=g!=0
        # Contrast true aggregate word mass against its strongest actual
        # competitor (duplicate occurrences have already been summed).
        wrong=p[:,1:].masked_fill(F.one_hot(g,p.shape[-1]).bool()[:,1:],0.).amax(-1).clamp_min(1e-30)
        rank=F.softplus(wrong[known].log()-gold[known].log()).mean() if known.any() else gold.sum()*0.
        ce=-gold.log().mean();loss=ce+.4*rank
        opt.zero_grad();assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i==0 or (i+1)%256==0 or i+1==a.steps:
            r=dict(step=i+1,ce=float(ce.detach()),rank=float(rank.detach()),copy_coverage=float(known.float().mean()))
            trace.append(r);print('RAW154_TRACE '+json.dumps(r),flush=True)
    net.eval().requires_grad_(False);mem=Memory(occ,net)
    alpha,grid=calibration(base,mem,cal)
    checks(base,mem,rows)
    model=CopyModel(base,mem,alpha)
    freshrows=fresh(a.books,dm,rows)
    ctl=control(net,occ,[(r['context'],r['target'],r['book'],'fresh') for r in freshrows])
    print('RAW154_CONTROL '+json.dumps(ctl),flush=True)
    results={};fixed={};extra={}
    for label,m in [('raw153',base),('pointer154',model)]:
        results[label]=run(m,rows);fixed[label]=audit_words(m,rw,words,rows);extra[label]=audit_words(m,rw,words,freshrows)
        extra[label]['bpb']=cal_score(m,[(r['context'],r['target'],r['book'],'fresh') for r in freshrows])
        print('RAW154_CERT '+json.dumps(dict(model=label,panel='fixed',**fixed[label]['summary'])),flush=True)
        print('RAW154_CERT '+json.dumps(dict(model=label,panel='fresh',**extra[label]['summary'],bpb=extra[label]['bpb'])),flush=True)
    intervals=compare(extra['raw153'],extra['pointer154'])
    assert digest(a.parent)==sha
    assert all(int(opt.state[p]['step'])==a.steps for p in net.parameters())
    payload=dict(ck,architecture='Raw154',parent_sha256=sha,promotion=False,
        pointer154=dict(state=net.state_dict(),optimizer=opt.state_dict(),steps=a.steps,alpha=alpha))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,grid=grid,alpha=alpha,controls=ctl,trace=trace,results=results,
        fixed=fixed,fresh=extra,intervals=intervals,train_manifest=tm,expanded_manifest=em,dev_manifest=dm,
        causal_parity=True,chat_exact=True,rollback=True,promotion=False),indent=2,allow_nan=False))
    print('RAW154_FINAL '+json.dumps(dict(alpha=alpha,steps=a.steps,intervals=intervals,promotion=False)),flush=True)
if __name__=='__main__':main()
