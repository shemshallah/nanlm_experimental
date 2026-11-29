"""Raw141: train retrieval geometry without changing Raw135's language tensors.

Metric fitting books and index books are disjoint subsets of TRAIN. Positive
pairs share a genuinely observed continuation but originate in different
books. The untrained and learned index use exactly the same memory entries.
CAL selects mixture parameters; DEV and fresh passages are evaluation only.
"""
import argparse,json
from collections import defaultdict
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
from audit131 import WORD
from audit132 import ContextWords
from audit133 import Lexicon,NeuralWords,NeuralMix,HORIZON
from audit134 import Field134,word_panel
from audit135 import expanded,fresh_rows
from audit137 import bounded_search
from audit138 import Model,calibrate,exact_event_checks
from audit139 import representation,Memory,RetrievalWords,fit,evaluate_panel
from train115 import digest

class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.delta=nn.Linear(192,192,bias=False)
        nn.init.zeros_(self.delta.weight)
    def forward(self,h):
        return F.normalize(h+.5*self.delta(h),dim=-1)

class ProjectedMemory(Memory):
    def __init__(self,base,projection):
        self.field=base.field;self.projection=projection
        self.labels=base.labels;self.shuffled=base.shuffled
        self.size=base.size;self.k=base.k
        with torch.no_grad():
            self.keys=torch.cat([projection(x) for x in base.keys.split(2048)]).contiguous()
    @torch.no_grad()
    def neighbors(self,x):
        ss=[];ii=[]
        for b in x.split(64):
            h=self.projection(F.normalize(representation(self.field,b),dim=-1))
            s,i=(h@self.keys.T).topk(self.k,dim=-1)
            ss.append(s.numpy());ii.append(i.numpy())
        return np.concatenate(ss),np.concatenate(ii)

def windows(lex,chunks):
    xx=[];yy=[];books=[]
    for book,c in enumerate(chunks):
        if len(WORD.findall(c))<=HORIZON+2:continue
        x,y=lex.training([c]);xx.append(x);yy.append(y)
        books.append(np.full(len(y),book,dtype=np.int32))
    assert xx
    return np.concatenate(xx),np.concatenate(yy),np.concatenate(books)

@torch.no_grad()
def fitting_vectors(field,lex,chunks,rng,limit):
    x,y,b=windows(lex,chunks)
    ix=rng.choice(len(y),size=min(limit,len(y)),replace=False)
    x=torch.from_numpy(x[ix]).long();y=y[ix];b=b[ix]
    h=torch.cat([F.normalize(representation(field,v),dim=-1) for v in x.split(256)])
    return h,y,b

def pairs_by_word(y,books):
    groups=defaultdict(list)
    for i,(w,b) in enumerate(zip(y,books)):
        if w:groups[int(w)].append(i)
    return {k:np.asarray(v,dtype=np.int64) for k,v in groups.items() if len(set(books[v]))>=2}

def train_projection(h,y,books,steps,rng):
    groups=pairs_by_word(y,books)
    ids=np.array(sorted(groups))
    weight=np.sqrt(np.array([len(groups[int(k)]) for k in ids],dtype=np.float64))
    weight/=weight.sum()
    assert len(ids)>=64
    proj=Projection();opt=torch.optim.AdamW(proj.parameters(),lr=.001,weight_decay=.01)
    with torch.no_grad():torch.testing.assert_close(proj(h[:64]),h[:64],rtol=1e-5,atol=2e-6)
    trace=[]
    for i in range(steps):
        labels=rng.choice(ids,size=64,replace=False,p=weight)
        left=[];right=[]
        for k in labels:
            candidates=groups[int(k)]
            a=int(rng.choice(candidates))
            b=int(rng.choice(candidates[books[candidates]!=books[a]]))
            left.append(a);right.append(b)
        a,b=h[left],h[right]
        p,q=proj(a),proj(b)
        sim=p@q.T/.12;target=torch.arange(len(labels))
        contrast=.5*(F.cross_entropy(sim,target)+F.cross_entropy(sim.T,target))
        retain=(1-(a*p).sum(-1)).mean()+(1-(b*q).sum(-1)).mean()
        loss=contrast+.2*retain
        opt.zero_grad();assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(proj.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i==0 or (i+1)%256==0 or i+1==steps:
            item=dict(step=i+1,contrast=float(contrast.detach()),retain=float(retain.detach()))
            trace.append(item);print('RAW141_TRACE '+json.dumps(item),flush=True)
    proj.eval().requires_grad_(False)
    assert all(int(opt.state[p]['step'])==steps for p in proj.parameters())
    return proj,opt,trace

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=2048);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(14101);rng=np.random.default_rng(14102)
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
    more,em=expanded(a.books,tm,32000000)
    fitting=[];index=[];fm=[];im=[]
    for c,r in zip(more,em):
        if int(r['sha256'][:8],16)%4==0:index.append(c);im.append(r)
        else:fitting.append(c);fm.append(r)
    assert len(fitting)>200 and len(index)>50
    assert not {r['sha256'] for r in fm}&{r['sha256'] for r in im+dm}
    assert not {r['sha256'] for r in im}&{r['sha256'] for r in dm}
    h,y,b=fitting_vectors(field,lex,fitting,rng,131072)
    print('RAW141_DATA '+json.dumps(dict(fit_books=len(fm),index_books=len(im),
        metric_windows=len(y),positive_word_types=len(pairs_by_word(y,b)))),flush=True)
    proj,opt,trace=train_projection(h,y,b,a.steps,rng)
    del h,y,b
    ix,iy,ib=windows(lex,index)
    original=Memory(field,ix,iy,65536);del ix,iy,ib
    learned=ProjectedMemory(original,proj)
    assert np.array_equal(original.labels,learned.labels)
    cp=word_panel(lex,cal)
    dp=word_panel(lex,[(r['context'],r['target'],r['book'],'dev') for r in rows])
    fp=word_panel(lex,fresh_rows(a.books,rows,dm))
    choices={};grids={};panels={}
    for name,m in [('untrained',original),('learned',learned)]:
        choice,grid=fit(field,m,cp);choices[name]=choice;grids[name]=grid
        panels[name]={}
        for label,p in [('cal',cp),('dev',dp),('fresh',fp)]:
            result=evaluate_panel(field,m,p,choice);panels[name][label]=result
            print('RAW141_WORD '+json.dumps(dict(geometry=name,panel=label,**result)),flush=True)
    plain=NeuralWords(lex,field)
    choice=choices['learned']
    ret=RetrievalWords(lex,field,learned,choice['weight'],choice['temp'])
    base=NeuralMix(net,expert,gate,words,wc['weight131'],plain,wc['weight134'])
    inherited=Model(base,plain,.1)
    alpha,tgrid=calibrate(base,ret,cal)
    model=Model(base,ret,alpha)
    exact_event_checks(base,Model(base,ret,.5),ret,rows)
    with torch.no_grad():
        for r in rows[:5]:
            p=r['context'];t=r['target'][:24];x,y,n=batch([(p,t,'','')])
            model.transport.alpha=0.;assert torch.equal(model(x,n),base(x,n));model.transport.alpha=alpha
            law=model(x,n).double().softmax(-1);st,an,q=model.prefill(p)
            for j,v in enumerate(t):
                np.testing.assert_allclose(q,law[0,len(p)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert abs(q.sum()-1)<1e-6 and np.isfinite(q).all()
                st,q=model.advance(st,an,v)
        x,y,n=batch([(b'User: Color?\nAssistant: ',b'Blue.','a','chat')])
        assert torch.equal(model(x,n),base(x,n))
    results={};cert={}
    for label,m,l in [('bayes138',inherited,plain),('metric141',model,ret)]:
        print('RAW141_MODEL '+label,flush=True);results[label]=run(m,rows)
        records=[]
        for r in rows:
            p=r['context'];seed=set(word_search(m,p))|set(words.candidates(p,32))|set(l.candidates(p,32))
            f=bounded_search(m,p,budget=1024,seed=sorted(seed));rank=f['words']
            records.append(dict(book=r['book'],target=r['word'].decode(),rank=[w.decode() for w in rank],
                certified=f['certified'],top1=bool(rank and rank[0]==r['word']),top5=r['word'] in rank))
        stats={k:sum(r[k] for r in records) for k in ('certified','top1','top5')};stats['n']=len(records)
        cert[label]=dict(summary=stats,records=records)
        print('RAW141_CERT '+json.dumps(dict(label=label,**stats)),flush=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(parent_sha256=sha,projection141=proj.state_dict(),optimizer141=opt.state_dict(),
        steps=a.steps,choice=choice,alpha=alpha),a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,choices=choices,grids=grids,trace=trace,panels=panels,
        alpha=alpha,transport_grid=tgrid,results=results,certified=cert,fit_manifest=fm,index_manifest=im,
        dev_manifest=dm,causal_parity=True,exact_rollback=True,chat_exact=True,promotion=False),
        indent=2,allow_nan=False))
    print('RAW141_FINAL '+json.dumps(dict(choice=choice,alpha=alpha,steps=a.steps,causal_parity=True)),flush=True)
if __name__=='__main__':main()
