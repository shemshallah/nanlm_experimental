"""Raw194: signed position-bound lexical composition and directed adjacent interactions. Matched ordered versus sorted word history, exact complete-event learning, native escape protected. Frozen inherited model; train-only corpus, no association lookup."""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from audit128 import fixtures,DELIMS
from audit129 import corpus
from audit133 import Lexicon
from audit135 import expanded
from audit146 import fixtures as wiki_fixtures,TEST_SHA
from audit153 import fresh
from audit156 import audit
from audit157 import parity
from audit165 import evaluate as external_evaluate,summary as external_summary,paired as external_paired,generation
from audit167 import calibration_words,word_ce
from audit175 import Trie,Transport
from audit176 import H,T,book_panel,external_panel,targets,swap_indices
from audit178 import CachedTransport
from audit181 import cal_report,dev_report,compact
from audit187 import training_sequences
from audit189 import cal_spelling
from train115 import digest

from torch import nn
from audit131 import WORD
from audit156 import D,sample
from audit191 import broad,metrics,paired
from audit193 import features


SLOTS=16
WIDTH=64

class Composition(nn.Module):
    def __init__(self,n,ordered):
        super().__init__()
        self.ordered=ordered
        self.embed194=nn.Embedding(n+1,WIDTH,padding_idx=0)
        self.roles194=nn.Parameter(torch.randn(SLOTS,WIDTH)*.15)
        self.relations194=nn.Parameter(torch.randn(SLOTS-1,WIDTH)*.15)
        self.left194=nn.Linear(WIDTH,WIDTH,bias=False)
        self.right194=nn.Linear(WIDTH,WIDTH,bias=False)
        self.mix194=nn.Sequential(nn.Linear(D+2*WIDTH,128),nn.LayerNorm(128),nn.GELU())
        self.out194=nn.Linear(128,n)
        nn.init.zeros_(self.out194.weight);nn.init.zeros_(self.out194.bias)
    def forward(self,z,h):
        # Identical parameterization and lexical multiset for both arms;
        # sorting erases chronological order without erasing identities.
        if not self.ordered:h=h.sort(-1).values
        v=self.embed194(h)
        valid=h.ne(0)
        role=(v*self.roles194).sum(1)/valid.sum(1,keepdim=True).clamp_min(1).sqrt()
        left=self.left194(v[:,:-1]).tanh()
        right=self.right194(v[:,1:]).tanh()
        pair=(valid[:,:-1]&valid[:,1:])
        rel=(left*right*self.relations194*pair[...,None]).sum(1)/pair.sum(1,keepdim=True).clamp_min(1).sqrt()
        return self.out194(self.mix194(torch.cat((z,role,rel),-1)))

class OrderedTransport(CachedTransport):
    def __init__(self,n,trie,ordered):
        super().__init__(n,trie)
        self.residual193=Composition(n,ordered)
        self.scale191=1.
        self.remote193=True
        self.zero193=False
        self.mode191='correct'
        self.register_buffer('terminal191',torch.where(trie.hi[:,52]>trie.lo[:,52],trie.lo[:,52]+1,0),persistent=False)
    def semantic_field(self,ids,event,z,state):
        B,T=ids.shape
        if state is None:ring=torch.zeros(B,SLOTS,dtype=torch.long,device=ids.device)
        else:ring=state[18]
        count=event.long().cumsum(1)
        ix=torch.arange(T,device=ids.device)[None].expand(B,T)
        order=torch.where(event,ix,T).sort(1).values
        safe=order.clamp_max(T-1)
        new=ids.gather(1,safe).masked_fill(order==T,0)
        pool=torch.cat((ring,new),1)
        slots=torch.arange(SLOTS,device=ids.device)[None,None]
        at=count[...,None]+slots
        history=pool.gather(1,at.reshape(B,-1)).reshape(B,T,SLOTS)
        # Wrong-order intervention preserves the observed multiset.
        read=history.flip(-1) if self.mode191=='wrong' else history
        return read,(history[:,-1],)
    def core(self,x,state=None,remote=True):
        z,st,r,lp,base=super(Transport,self).core(x,None if state is None else state[:13],remote)
        B,T=x.shape
        if state is None:
            c0=z.new_zeros(B,self.trie175.n+1,dtype=torch.float64)
            escape0=z.new_zeros(B,dtype=torch.float64)
            e0=z.new_zeros(B,dtype=torch.float64)
            prev=z.new_full((B,256),-math.log(256),dtype=torch.float64)
            node=torch.zeros(B,dtype=torch.long,device=x.device)
        else:c0,escape0,e0,prev,node=state[13:18]
        nodes=self.trie175.walk(x,node)
        oldnode=torch.cat((node[:,None],nodes[:,:-1]),1)
        prior=torch.cat((torch.full_like(x[:,:1],256) if state is None else state[0],x[:,:-1]),1)
        event=self.letters[prior]&~self.letters[x]
        ids=self.terminal191[oldnode]
        held,semstate=self.semantic_field(ids,event,z,state)
        boundary=~self.letters[x]
        ix=torch.arange(1,T+1,device=x.device)[None].expand(B,T)
        last=torch.where(boundary,ix,0).cummax(1).values
        # One distribution per observed delimiter, not per byte.
        bz=z[boundary]
        p=self.wordhead(bz).double().softmax(-1)
        if self.scale191 and len(bz):
            # Preserve the unknown-class mass and reallocate only known words.
            correction=self.residual193(bz,held[boundary] if self.remote193 and not self.zero193 else torch.zeros_like(held[boundary])).double()
            known=(p[:,1:].log()+self.scale191*correction).softmax(-1)*(1-p[:,:1])
            p=torch.cat((p[:,:1],known),1)
        q=p[:,1:]*self.gate175(bz).double().sigmoid()
        if self.mode175=='shuffled':q=q.roll(137,-1)
        if len(q):
            cumulative=torch.cat((c0,F.pad(q.cumsum(-1),(1,0))),0)
            escape=torch.cat((escape0,(1-q.sum(-1)).clamp_min(1e-15).log()),0)
        else:
            cumulative=c0
            escape=escape0
        lut=torch.zeros_like(x)
        lut[boundary]=torch.arange(B,B+len(q),device=x.device)
        row=torch.cat((torch.arange(B,device=x.device)[:,None],lut),1).gather(1,last)
        # Sorted prefix ranges give exact next-letter and termination mass.
        lo=self.trie175.lo[nodes];hi=self.trie175.hi[nodes]
        mass=(cumulative[row[...,None],hi]-cumulative[row[...,None],lo]).clamp_min(0.)
        prefix=mass.sum(-1)
        native=base.double().log_softmax(-1)
        past=torch.cat((prev[:,None],native[:,:-1]),1)
        observed=past.gather(-1,x[...,None]).squeeze(-1).masked_fill(boundary,0.)
        sums=F.pad(observed.cumsum(1),(1,0))
        evidence=sums[:,1:]-sums.gather(1,last)+torch.where(last==0,e0[:,None],0.)
        # Escape includes class zero and the (1-alpha) native mass.
        logb=escape[row]+evidence
        weight=torch.sigmoid(prefix.clamp_min(1e-300).log()-logb)
        weight=torch.where(prefix>0,weight,0.)
        cond=mass/prefix.clamp_min(1e-300)[...,None]
        wordlaw=torch.zeros_like(native)
        wordlaw[...,self.letters175]=cond[...,:52]
        wordlaw[...,self.other175]=cond[...,52:]*native[...,self.other175].softmax(-1)
        law=((1-weight[...,None])*native.exp()+weight[...,None]*wordlaw).clamp_min(1e-300).log().to(base.dtype)
        if self.mode175=='disabled':law=base
        # No whole-vocabulary copy during letter-only incremental calls.
        cnext=cumulative[row[:,-1]] if len(q) else c0
        enext=escape[row[:,-1]] if len(q) else escape0
        return z,(*st,cnext,enext,evidence[:,-1],native[:,-1],nodes[:,-1],*semstate),r,lp,law

def loss_and_rank(adapter,remote,data):
    z,h,base,known,escape,gold,absent=data
    correction=adapter(z,h if remote else torch.zeros_like(h))
    lp=(base+correction).log_softmax(-1)
    event=-torch.logaddexp(known+lp.gather(1,gold[:,None])[:,0],escape)
    # Same exact complete-event objective for both arms. Modest
    # correction regularization limits overconfident residuals.
    weight=1.+.5*absent.to(event.dtype)
    loss=(weight*event).sum()/weight.sum()+.001*correction.square().mean()
    with torch.no_grad():
        rank=lp.topk(5).indices
        rec=dict(event_ce=float(event.mean()),head1=float((rank[:,0]==gold).float().mean()),
            head5=float((rank==gold[:,None]).any(-1).float().mean()),
            absent_ce=float(event[absent].mean()) if absent.any() else None,
            correction_rms=float(correction.square().mean().sqrt()))
    return loss,rec

def train(parent,models,source,lex,nsteps):
    rng=np.random.default_rng(19401);gen=torch.Generator().manual_seed(19402)
    opts=[torch.optim.AdamW(m.residual193.parameters(),lr=.001) for m in models]
    trace=[];seen=absent_seen=bytes_seen=0;err=0.;t=time.perf_counter()
    for step in range(nsteps):
        x,y,_=sample(source,lex,rng,6,512)
        data=features(parent,models[1],x,y,lex)
        err=max(err,data[-1]);data=data[:-1]
        n=len(data[-2]);ix=torch.randperm(n,generator=gen)[:256]
        data=tuple(v[ix] for v in data)
        seen+=len(ix);absent_seen+=int(data[-1].sum());bytes_seen+=y.numel()
        stat={}
        for name,m,o in zip(('unordered','ordered'),models,opts):
            m.residual193.train()
            loss,rec=loss_and_rank(m.residual193,m.remote193,data)
            o.zero_grad();assert torch.isfinite(loss);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.residual193.parameters(),1.,error_if_nonfinite=True)
            o.step();stat[name]=rec
        if step==0 or (step+1)%128==0 or step+1==nsteps:
            rec=dict(step=step+1,events_each=seen,absent_events_each=absent_seen,source_bytes=bytes_seen,
                max_event_decomposition_error=err,combined_events_per_second=2*seen/(time.perf_counter()-t),**stat)
            trace.append(rec);print('RAW194_TRACE '+json.dumps(rec),flush=True)
    for m in models:m.eval().requires_grad_(False)
    return trace,opts,seen,absent_seen,bytes_seen

@torch.no_grad()
def initial_test(m,parent,lex,initial=True):
    x=torch.tensor([list((b'The river rose. Xylophonic zzzword. '+bytes([255,0,128]))*4)]*2)
    m.scale191=0.;assert torch.equal(m(x),parent(x))
    m.scale191=1.
    if initial:torch.testing.assert_close(m(x),parent(x),rtol=2e-5,atol=5e-6)
    parity(m)
    full=m(x);st=None;parts=[]
    for v in x.split(7,1):
        _,st,_,_,law=m.core(v,st);parts.append(law)
    torch.testing.assert_close(full,torch.cat(parts,1),rtol=3e-4,atol=7e-5)
    torch.testing.assert_close(full.double().exp().sum(-1),torch.ones_like(full[...,0],dtype=torch.float64),rtol=1e-5,atol=2e-6)
    ids=torch.arange(1,21)[None].expand(2,-1)
    event=torch.ones_like(ids,dtype=torch.bool);event[1,::2]=False
    hist,st=m.semantic_field(ids,event,torch.zeros(2,20,D),None)
    assert torch.equal(st[0][0],torch.arange(5,21))
    assert torch.equal(st[0][1,-10:],torch.arange(2,21,2))
    assert not st[0][1,:6].any()
    assert hist[0,0,-1]==1 and not hist[0,0,:-1].any()
    m.mode191='wrong'
    rev,_=m.semantic_field(ids,event,torch.zeros(2,20,D),None)
    assert torch.equal(rev,hist.flip(-1))
    m.mode191='correct'
    print('RAW194_PARITY '+json.dumps(dict(ordered=m.residual193.ordered,initial=initial,disabled_exact=True,causal=True,normalized=True,chunk=True,ring_rotation=True,order_intervention=True)),flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=2048)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(19400)
    sha=digest(a.parent)
    ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw189Diagnostic' and ck['native189']['selected']=='raw180_word_cycle'
    assert digest(a.wiki)==TEST_SHA
    chunks,cal,tm=corpus(a.books,6000000);rows,dm=fixtures(a.books)
    more,em=expanded(a.books,tm,96000000)
    assert not {r['sha256'] for r in tm+em}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==ck['native158']['words'] and lex.inputs==ck['native158']['inputs']
    source=[v for v in more if len(v)>513];assert source
    trie=Trie(lex.words);state=ck['native189']['variants']['spelling']['state']
    parent=CachedTransport(len(lex.words),trie);parent.load_state_dict(state);parent.eval().requires_grad_(False)
    models=[]
    for ordered in (False,True):
        m=OrderedTransport(len(lex.words),trie,ordered)
        missing=m.load_state_dict(state,strict=False)
        assert not missing.unexpected_keys and all(k.startswith('residual193.') for k in missing.missing_keys)
        m.eval().requires_grad_(False);m.residual193.requires_grad_(True)
        models.append(m)
    models[1].residual193.load_state_dict(models[0].residual193.state_dict())
    for m in models:initial_test(m,parent,lex)
    trace,opts,seen,absent_seen,bytes_seen=train(parent,models,source,lex,a.steps)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(architecture='Raw194OrderedComposition',parent_sha256=sha,
        words=lex.words,variants={n:dict(residual=m.residual193.state_dict(),optimizer=o.state_dict(),ordered=m.residual193.ordered)
          for n,m,o in zip(('unordered','ordered'),models,opts)},events_each=seen,absent_events_each=absent_seen)
    torch.save(payload,a.out.with_name('raw194-preaudit.pt'))
    # Byte/chunk/normalization parity on trained adapters, not just zero init.
    for m in models:
        initial_test(m,parent,lex,False)
        for k,v in state.items():assert torch.equal(m.state_dict()[k],v)
    cr=calibration_words(cal);base=cal_report(parent,cal,cr);base['spelling']=cal_spelling(parent,cal,lex)
    print('RAW194_BASE_CAL '+json.dumps(compact(base)),flush=True)
    sweep={};eligible=[]
    for name,m in zip(('unordered','ordered'),models):
        sweep[name]={}
        for s in (.25,.5,1.):
            m.scale191=s;v=cal_report(m,cal,cr);v['spelling']=cal_spelling(m,cal,lex)
            sweep[name][str(s)]=v
            print('RAW194_CAL '+json.dumps(dict(model=name,scale=s,**compact(v))),flush=True)
            if (v['metrics']['bpb']<=base['metrics']['bpb']-.003 and v['event_ce']<=base['event_ce']-.02
                and v['cert']['top1']>=base['cert']['top1'] and
                v['generation']['repetition']<=base['generation']['repetition']+.015):
                eligible.append((v['event_ce'],name,s))
    selected=min(eligible)[1:] if eligible else None
    print('RAW194_SELECT '+json.dumps(dict(selected=selected,eligible=eligible)),flush=True)
    # Fixed-strength comparisons isolate the incremental distant signal.
    variants=[('raw189',parent,None,'correct',False),
              ('unordered',models[0],1.,'correct',False),
              ('ordered',models[1],1.,'correct',False),
              ('zero_words',models[1],1.,'correct',True),
              ('reversed_order',models[1],1.,'wrong',False)]
    if selected and selected[1]!=1.:
        variants.append(('calibrated',models[('unordered','ordered').index(selected[0])],selected[1],'correct',False))
    fr=fresh(a.books,dm,rows);wiki=wiki_fixtures(a.wiki);report={}
    for n,m,s,mode,zero in variants:
        if s is not None:m.scale191=s;m.mode191=mode;m.zero193=zero;parity(m)
        dev=dev_report(m,rows,fr);rec=external_evaluate(m,wiki,256,2048);ext=external_summary(rec)
        gen=generation(m,wiki)
        report[n]=dict(dev=dev,wiki=ext,wiki_records=rec,wiki_generation=gen,scale=s,mode=mode,zero=zero)
        print('RAW194_RESULT '+json.dumps(dict(model=n,scale=s,dev=compact(dev),wiki=ext,wiki_repetition=gen['mean_repetition'])),flush=True)
        for v in dev['generation']['records'][:3]:print('RAW194_SAMPLE '+json.dumps(dict(model=n,**v)),flush=True)
        if n!='raw189':
            ci=external_paired(report['raw189']['wiki_records'],rec)
            print('RAW194_EXTERNAL_CI '+json.dumps(dict(model=n,**ci)),flush=True)
    broad_report={}
    for domain,rr in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        ev=targets(rr,lex);panel={}
        for n,m,s,mode,zero in variants:
            if s is not None:m.scale191=s;m.mode191=mode;m.zero193=zero
            rec=broad(m,rr,ev,'correct');panel[n]=dict(summary=metrics(rec),records=rec)
            if n!='raw189':
                panel[n]['ci']=paired(panel['raw189']['records'],rec)
                assert abs(panel[n]['summary']['oov']['ce']-panel['raw189']['summary']['oov']['ce'])<2e-5
            print('RAW194_BROAD '+json.dumps(dict(domain=domain,model=n,summary=panel[n]['summary'],ci=panel[n].get('ci'))),flush=True)
        print('RAW194_CONTEXT_GAIN '+json.dumps(dict(domain=domain,
            ordered_minus_unordered=paired(panel['unordered']['records'],panel['ordered']['records']),
            reversed_minus_correct=paired(panel['ordered']['records'],panel['reversed_order']['records']),
            zero_words_minus_correct=paired(panel['ordered']['records'],panel['zero_words']['records']))),flush=True)
        broad_report[domain]=panel
    assert digest(a.parent)==sha
    payload.update(selected=selected,promotion=False)
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,wiki_sha256=TEST_SHA,trace=trace,
        calibration=base,sweep=sweep,selected=selected,report=report,broad=broad_report,events_each=seen,
        absent_events_each=absent_seen,source_bytes=bytes_seen,train_manifest=tm,expanded_manifest=em,dev_manifest=dm,
        native_weights_frozen=True,promotion=False),indent=2,allow_nan=False))
    print('RAW194_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,events_each=seen,
        absent_events_each=absent_seen,source_bytes=bytes_seen,parameters_each=sum(p.numel() for p in models[0].residual193.parameters()),
        native_weights_frozen=True,promotion=False)),flush=True)
if __name__=='__main__':main()
