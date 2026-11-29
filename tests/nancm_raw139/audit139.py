"""Raw139: contextual retrieval in the recovered signed word representation.

The index consists of real TRAIN windows from Raw135's expanded corpus.
No DEV labels enter the index, calibration, or inference. A shuffled-label
control tests whether the retrieved address carries information beyond
the overall word frequency. No inherited optimizer state is modified.
"""
import argparse,json,math
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import batch
from field127 import Chat127
from audit128 import fixtures,run,word_search
from audit129 import corpus,Suffix
from audit130 import Gate
from audit132 import ContextWords
from audit133 import Lexicon,NeuralWords,NeuralMix
from audit134 import Field134,word_panel
from audit135 import expanded,fresh_rows
from audit137 import bounded_search
from audit138 import Model,calibrate,exact_event_checks
from train115 import digest

@torch.no_grad()
def representation(field,x):
    # Reconstruct the *actual* shared vocabulary-readout state, including
    # the signed attention residual. Verify this identity before indexing.
    states,_=field.gru(field.embed(x))
    h=states[:,-1]
    w=field.exchange.weight
    w=w/w.abs().sum(-1,keepdim=True).clamp_min(1.)
    p,n=(h+.5*F.linear(h.tanh(),w)).chunk(2,-1)
    signed=field.norm(torch.cat((p.tanh()*torch.sigmoid(p-n),n.tanh()*torch.sigmoid(n-p)),-1))
    q=field.query134(h);k=field.key134(states)
    score=torch.einsum('bd,btd->bt',q,k)/math.sqrt(96.)+field.position134
    memory=torch.einsum('bt,btd->bd',score.softmax(-1),field.value134(states))
    w=field.cross134.weight
    w=w/w.abs().sum(-1,keepdim=True).clamp_min(1.)
    p,n=(memory+.5*F.linear(memory.tanh(),w)).chunk(2,-1)
    s=field.norm134(torch.cat((p.tanh()*torch.sigmoid(p-n),n.tanh()*torch.sigmoid(n-p)),-1))
    g=field.gate134(torch.cat((h,memory),-1)).sigmoid()
    residual=field.out134(s*g).tanh()
    return signed+field.scale134*residual

class Memory:
    def __init__(self,field,xx,yy,limit):
        self.field=field
        rng=np.random.default_rng(13901)
        ix=rng.choice(len(yy),size=min(limit,len(yy)),replace=False)
        x=torch.from_numpy(xx[ix]).long()
        h=representation(field,x[:16])
        torch.testing.assert_close(F.linear(h,field.read.weight,field.read.bias),
            field(x[:16]),rtol=1e-4,atol=2e-5)
        self.keys=torch.cat([F.normalize(representation(field,b),dim=-1) for b in x.split(256)]).contiguous()
        self.labels=yy[ix].astype(np.int64)
        self.shuffled=self.labels[rng.permutation(len(self.labels))]
        self.size=field.read.out_features
        self.k=min(64,len(self.labels))
        assert len(self.keys)==len(self.labels) and torch.isfinite(self.keys).all()
        print('RAW139_INDEX '+json.dumps(dict(windows=len(self.labels),dimensions=self.keys.shape[1],
            neighbors=self.k,representation_parity=True)),flush=True)
    @torch.no_grad()
    def neighbors(self,x):
        ss=[];ii=[]
        for b in x.split(64):
            h=F.normalize(representation(self.field,b),dim=-1)
            s,i=(h@self.keys.T).topk(self.k,dim=-1)
            ss.append(s.numpy());ii.append(i.numpy())
        return np.concatenate(ss),np.concatenate(ii)
    def masses(self,s,i,temp,shuffled=False):
        z=np.exp((s-s[:,:1])/temp);z=z/z.sum(-1,keepdims=True)
        labels=(self.shuffled if shuffled else self.labels)[i]
        out=np.zeros((len(s),self.size),dtype=np.float64)
        np.add.at(out,(np.arange(len(s))[:,None],labels),z)
        return out
    @lru_cache(maxsize=4096)
    def one(self,h,temp,shuffled=False):
        x=torch.tensor([h],dtype=torch.long)
        s,i=self.neighbors(x)
        return self.masses(s,i,temp,shuffled)[0]

class RetrievalWords(NeuralWords):
    def __init__(self,lex,field,memory,weight,temp):
        super().__init__(lex,field);self.memory=memory;self.mix=weight;self.temp=temp
    @lru_cache(maxsize=2048)
    @torch.no_grad()
    def distribution(self,context):
        q=super().distribution(context)
        if self.mix==0.:return q
        if not context:context=(0,)*12
        p=self.memory.one(context,self.temp)
        return (1-self.mix)*q+self.mix*p

@torch.no_grad()
def arrays(field,memory,panel):
    x,y,books=panel
    p=torch.cat([field(b).double().softmax(-1) for b in x.split(128)]).numpy()
    s,i=memory.neighbors(x)
    return p,s,i,y.numpy(),len(set(books))

def metrics(p,y,books):
    target=p[np.arange(len(y)),y]
    top=np.argsort(-p[:,1:],axis=-1,kind='stable')[:,:5]+1
    known=y!=0
    return dict(n=len(y),books=books,known=int(known.sum()),
        top1=int(((top[:,0]==y)&known).sum()),top5=int(((top==y[:,None]).any(-1)&known).sum()),
        ce=float(-np.log(target.clip(1e-300)).mean()),
        known_ce=float(-np.log(target[known].clip(1e-300)).mean()))

def fit(field,memory,panel):
    p,s,i,y,books=arrays(field,memory,panel)
    grid=[]
    for temp in (.03,.07,.15):
        q=memory.masses(s,i,temp)
        for w in (0.,.05,.1,.2,.35,.5):
            z=(1-w)*p+w*q
            ce=float(-np.log(z[np.arange(len(y)),y].clip(1e-300)).mean())
            grid.append(dict(temp=temp,weight=w,ce=ce))
    best=min(grid,key=lambda r:(r['ce'],r['weight'],r['temp']))
    print('RAW139_CAL '+json.dumps(dict(selected=best,grid=grid)),flush=True)
    return best,grid

def evaluate_panel(field,memory,panel,choice):
    p,s,i,y,books=arrays(field,memory,panel)
    w=choice['weight'];temp=choice['temp']
    q=memory.masses(s,i,temp)
    wrong=memory.masses(s,i,temp,True)
    return dict(baseline=metrics(p,y,books),
        retrieval=metrics((1-w)*p+w*q,y,books),
        shuffled_control=metrics((1-w)*p+w*wrong,y,books),
        mean_similarity=float(s.mean()))

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--index-size',type=int,default=65536)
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
    more,em=expanded(a.books,tm,32000000)
    assert not {r['sha256'] for r in em}&{r['sha256'] for r in dm}
    xx,yy=lex.training(more)
    memory=Memory(field,xx,yy,a.index_size)
    del xx,yy,more
    cp=word_panel(lex,cal)
    choice,grid=fit(field,memory,cp)
    dp=word_panel(lex,[(r['context'],r['target'],r['book'],'dev') for r in rows])
    fp=word_panel(lex,fresh_rows(a.books,rows,dm))
    panels={}
    for name,panel in [('cal',cp),('dev',dp),('fresh',fp)]:
        panels[name]=evaluate_panel(field,memory,panel,choice)
        print('RAW139_WORD '+json.dumps(dict(panel=name,**panels[name])),flush=True)
    learn=NeuralWords(lex,field)
    ret=RetrievalWords(lex,field,memory,choice['weight'],choice['temp'])
    base=NeuralMix(net,expert,gate,words,wc['weight131'],learn,wc['weight134'])
    inherited=Model(base,learn,.1)
    alpha,transport_grid=calibrate(base,ret,cal)
    model=Model(base,ret,alpha)
    exact_event_checks(base,Model(base,ret,.5),ret,rows)
    with torch.no_grad():
        for r in rows[:5]:
            p=r['context'];t=r['target'][:32];x,y,n=batch([(p,t,'','')])
            model.transport.alpha=0.;assert torch.equal(model(x,n),base(x,n));model.transport.alpha=alpha
            law=model(x,n).double().softmax(-1);st,an,q=model.prefill(p)
            for j,b in enumerate(t):
                np.testing.assert_allclose(q,law[0,len(p)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-6
                st,q=model.advance(st,an,b)
        chat=[(b'User: Name the color.\nAssistant: ',b'Blue.','a','chat')]
        x,y,n=batch(chat);assert torch.equal(model(x,n),base(x,n))
    results={};cert={}
    for label,m,l in [('bayes138',inherited,learn),('retrieval139',model,ret)]:
        print('RAW139_MODEL '+label,flush=True);results[label]=run(m,rows)
        records=[]
        for r in rows:
            h=r['context'];seed=set(word_search(m,h))|set(words.candidates(h,32))|set(l.candidates(h,32))
            f=bounded_search(m,h,budget=1024,seed=sorted(seed));rank=f['words']
            records.append(dict(book=r['book'],target=r['word'].decode(),rank=[w.decode() for w in rank],
                certified=f['certified'],top1=bool(rank and rank[0]==r['word']),top5=r['word'] in rank,calls=f['calls']))
        stats={k:sum(r[k] for r in records) for k in ('certified','top1','top5','calls')};stats['n']=len(records)
        print('RAW139_CERT '+json.dumps(dict(label=label,**stats)),flush=True)
        cert[label]=dict(summary=stats,records=records)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,choice=choice,grid=grid,alpha=alpha,transport_grid=transport_grid,
        word=panels,results=results,certified=cert,index_size=len(memory.labels),train_manifest=tm,expanded_manifest=em,
        dev_manifest=dm,causal_parity=True,exact_rollback=True,chat_exact=True,promotion=False),indent=2,allow_nan=False))
    print('RAW139_FINAL '+json.dumps(dict(choice=choice,alpha=alpha,causal_parity=True,chat_exact=True)),flush=True)
if __name__=='__main__':main()
