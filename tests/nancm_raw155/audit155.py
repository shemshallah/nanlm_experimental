"""Raw155: rank-aware admission of occurrence memory with causal cycle control.
Preserve Raw154 pointer and all inherited neural weights/optimizer histories.
Fit new admission coefficients on CAL-fit; select on disjoint CAL-validation.
No DEV-derived decisions. Ranking uses exact event masses on a fixed
candidate shortlist; full certification is performed separately on DEV.
"""
import argparse,hashlib,json,math
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from audit128 import fixtures,run,word_search,LETTERS,generate
from audit129 import corpus,Suffix
from audit131 import WORD
from audit132 import ContextWords
from audit133 import Lexicon
from audit137 import target_mass
from audit149 import cal_score
from audit151 import AdaptiveModel
from audit153 import load_model,fresh,audit_words,compare
from audit154 import Occurrences,Pointer,Memory,CopyModel,completed,checks
from train115 import digest

def repeat(raw):
    grams=[raw[j:j+4] for j in range(max(0,len(raw)-3))]
    return 1-len(set(grams))/max(1,len(grams))

class Evidence:
    def __init__(self,mem):self.mem=mem
    @lru_cache(maxsize=8192)
    def analyze(self,raw):
        mass,items=self.mem.predict(raw)
        seq=[w.lower() for w in completed(raw)]
        bi=Counter(zip(seq,seq[1:]));tri=Counter(zip(seq,seq[1:],seq[2:]))
        risk=[]
        for w,p in items:
            w=w.lower()
            a=bi.get((seq[-1],w),0) if seq else 0
            b=tri.get((seq[-2],seq[-1],w),0) if len(seq)>1 else 0
            risk.append(.35*math.log1p(a)+1.0*math.log1p(b))
        prob=np.asarray([v for w,v in items])
        risk=np.asarray(risk)
        top=np.sort(prob)
        entropy=float(-(prob*np.log(np.maximum(prob,1e-300))).sum()/math.log(max(2,len(prob))))
        f=np.array([1.,mass,float(top[-1]) if len(top) else 0.,
            float(top[-5:].sum()),entropy,float(prob@risk),
            repeat(raw[-128:]),1-len(set(seq))/max(1,len(seq))],np.float64)
        return mass,items,prob,risk,f

class Admission:
    def __init__(self,evidence,coef,beta):
        self.evidence=evidence;self.coef=np.asarray(coef);self.beta=beta
    @lru_cache(maxsize=8192)
    def predict(self,raw):
        mass,items,p,risk,f=self.evidence.analyze(raw)
        if not len(items):return 0.,()
        q=p*np.exp(-self.beta*risk)
        total=float(q.sum())
        if not total:return 0.,()
        gate=1/(1+math.exp(-float(np.clip(f@self.coef,-30,30))))
        # Lost cycle mass returns to the inherited open byte law.
        return mass*gate*total,tuple((w,float(v/total)) for (w,_),v in zip(items,q))

@torch.no_grad()
def panel(base,rw,evidence,rows,beta):
    data=[]
    for h,t,key,*_ in rows:
        raw=h+t
        starts=[m for m in WORD.finditer(raw) if m.start()>=len(h)
            and m.end()<len(raw) and 1<=len(m.group())<=20 and m.start()>0]
        if not starts:continue
        for idx in np.linspace(0,len(starts)-1,min(3,len(starts)),dtype=int):
            m=starts[idx];ctx=raw[:m.start()];target=m.group()
            mass,items,p,risk,f=evidence.analyze(ctx[-1024:])
            q=p*np.exp(-beta*risk);total=float(q.sum())
            copy={w:float(v) for (w,_),v in zip(items,q)}
            candidates=set(word_search(base,ctx))|set(rw.candidates(ctx,3))
            candidates|={w for w,v in sorted(copy.items(),key=lambda v:-v[1])[:4]}
            candidates.discard(target)
            ws=[target]+sorted(candidates)
            _,_,law=base.prefill(ctx)
            native=np.array([target_mass(base,ctx,w) for w in ws])
            lexical=np.array([copy.get(w,0.) for w in ws])*float(law[LETTERS].sum())
            data.append((f,mass*total,native,mass*lexical,key))
    assert len(data)>40
    n=max(len(d[2]) for d in data)
    def padded(v):return np.pad(v,(0,n-len(v)))
    return tuple(torch.tensor(np.asarray(v),dtype=torch.float64) for v in
        ([d[0] for d in data],[d[1] for d in data],[padded(d[2]) for d in data],
         [padded(d[3]) for d in data]))

def predicted(pack,coef,alpha):
    f,m,b,c=pack
    g=alpha*(f@coef).sigmoid()
    return (1-g[:,None]*m[:,None])*b+g[:,None]*c

def measure(pack,coef,alpha):
    p=predicted(pack,coef,alpha)
    gold=p[:,0].clamp_min(1e-300)
    rank=(p[:,1:]>gold[:,None]).sum(-1)+1
    return dict(event_ce=float(-gold.log().mean()),top1=int((rank==1).sum()),
        top5=int((rank<=5).sum()),n=len(rank))

@torch.no_grad()
def generation(model,rows):
    values=[]
    for h,t,k,*_ in rows[:12]:
        raw,_=generate(model,h,96);values.append(repeat(raw))
    return float(np.mean(values))

def calibrate(base,rw,mem,cal):
    ordered=sorted(cal,key=lambda r:hashlib.sha256(r[2].encode()).digest())
    train,valid=ordered[::2],ordered[1::2]
    assert not {r[2] for r in train}&{r[2] for r in valid}
    evidence=Evidence(mem);beta=2.
    tp=panel(base,rw,evidence,train,beta);vp=panel(base,rw,evidence,valid,beta)
    initial=torch.tensor([-1.,0.,0.,0.,0.,-1.,-1.,0.],dtype=torch.float64)
    coef=nn.Parameter(initial.clone());opt=torch.optim.AdamW([coef],lr=.03,weight_decay=0.)
    for i in range(400):
        p=predicted(tp,coef,.5)
        gold=p[:,0].clamp_min(1e-300)
        wrong=p[:,1:].amax(-1).clamp_min(1e-300)
        ce=-gold.log().mean()
        rank=F.softplus(wrong.log()-gold.log()).mean()
        loss=ce+.5*rank+.005*(coef-initial).square().mean()
        opt.zero_grad();assert torch.isfinite(loss);loss.backward();opt.step()
    c=coef.detach();admit=Admission(evidence,c.numpy(),beta)
    grid=[]
    for alpha in (0.,.1,.2,.35,.5):
        model=CopyModel(base,admit,alpha)
        row=dict(alpha=alpha,bpb=cal_score(model,valid),
            repetition=generation(model,valid),**measure(vp,c,alpha))
        grid.append(row);print('RAW155_CAL_POINT '+json.dumps(row),flush=True)
    # Require retained rank, word event likelihood, and limited repetition.
    b=grid[0]
    eligible=[v for v in grid if v['event_ce']<=b['event_ce']+1e-8
        and v['top1']>=b['top1'] and v['top5']>=b['top5']
        and v['repetition']<=b['repetition']+.015]
    best=min(eligible,key=lambda r:(r['bpb'],r['alpha']))
    if best['bpb']>b['bpb']-.001:best=b
    print('RAW155_CAL '+json.dumps(dict(selected=best,fit_n=len(tp[0]),valid_n=len(vp[0]),
        coef=c.tolist(),beta=beta)),flush=True)
    return admit,best['alpha'],grid,opt.state_dict(),c.tolist(),beta

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(15500)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw154'
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {v['sha256'] for v in tm}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);expert=Suffix(chunks);words=ContextWords(chunks)
    native,rw=load_model(ck,lex,expert,words)
    sc=ck['transport153'];base=AdaptiveModel(native,rw,sc['coef'],sc['alpha'])
    ptr=Pointer().eval().requires_grad_(False);ptr.load_state_dict(ck['pointer154']['state'])
    mem=Memory(Occurrences(lex,rw.field.embed.weight),ptr)
    inherited=CopyModel(base,mem,ck['pointer154']['alpha'])
    admit,alpha,grid,opt,coef,beta=calibrate(base,rw,mem,cal)
    checks(base,admit,rows)
    model=CopyModel(base,admit,alpha);freshrows=fresh(a.books,dm,rows)
    results={};fixed={};extra={}
    for label,m in [('raw153',base),('raw154',inherited),('admission155',model)]:
        results[label]=run(m,rows);fixed[label]=audit_words(m,rw,words,rows)
        extra[label]=audit_words(m,rw,words,freshrows)
        extra[label]['bpb']=cal_score(m,[(r['context'],r['target'],r['book'],'fresh') for r in freshrows])
        print('RAW155_CERT '+json.dumps(dict(model=label,panel='fixed',**fixed[label]['summary'])),flush=True)
        print('RAW155_CERT '+json.dumps(dict(model=label,panel='fresh',**extra[label]['summary'],bpb=extra[label]['bpb'])),flush=True)
    intervals={k:compare(extra[k],extra['admission155']) for k in ('raw153','raw154')}
    assert digest(a.parent)==sha
    payload=dict(ck,architecture='Raw155',parent_sha256=sha,promotion=False,
        admission155=dict(coef=coef,beta=beta,alpha=alpha,optimizer=opt,steps=400))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,grid=grid,alpha=alpha,coef=coef,beta=beta,
        results=results,fixed=fixed,fresh=extra,intervals=intervals,train_manifest=tm,dev_manifest=dm,
        causal_parity=True,chat_exact=True,rollback=True,promotion=False),indent=2,allow_nan=False))
    print('RAW155_FINAL '+json.dumps(dict(alpha=alpha,intervals=intervals,promotion=False)),flush=True)
if __name__=='__main__':main()
