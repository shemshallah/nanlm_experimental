"""Raw203: two causal recurrent fields with reciprocal internal exchange before shared native spelling and lexical readout. Matched isolated clocks, inherited native checkpoint frozen, exact integrated likelihood and word supervision."""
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
from audit189 import cal_spelling,spelling_events,native_spelling
from train115 import digest

from torch import nn
from audit131 import WORD
from audit156 import D,sample,Clock
from audit191 import broad,metrics,paired
from audit193 import features



from audit166 import steps
WIDTH203=64

class CoupledField(nn.Module):
    """Two parallel causal clocks followed by reciprocal exchange.
    Exchange is evaluated on already observed history, never target bytes.
    Four recurrent states persist across arbitrary chunk boundaries."""
    def __init__(self):
        super().__init__()
        C=WIDTH203
        self.spell_seed=nn.Linear(D,C)
        self.concept_seed=nn.Linear(2*D,C)
        self.spell_first=Clock(C,[2.,8.,32.,128.])
        self.concept_first=Clock(C,[1.,4.,16.,64.])
        self.spell_exchange=nn.Linear(2*C,C)
        self.concept_exchange=nn.Linear(2*C,C)
        self.spell_second=Clock(C,[2.,8.,32.,128.])
        self.concept_second=Clock(C,[1.,4.,16.,64.])
        self.read=nn.Linear(2*C,D,bias=False)
        nn.init.zeros_(self.read.weight)
    def forward(self,z,r,event,state=None,exchange=True):
        if state is None:state=tuple(z.new_zeros(len(z),WIDTH203) for _ in range(4))
        hs,hc,ht,hu=state
        s0=self.spell_seed(z).tanh()
        c0=self.concept_seed(torch.cat((z,r),-1)).tanh()
        s,hs=self.spell_first(s0,torch.ones_like(event),hs)
        c,hc=self.concept_first(c0,event,hc)
        # Control keeps the identical projections and recurrent states,
        # but each branch sees its own seed rather than the other field.
        si=self.spell_exchange(torch.cat((s,c if exchange else s0),-1)).tanh()
        ci=self.concept_exchange(torch.cat((c,s if exchange else c0),-1)).tanh()
        t,ht=self.spell_second(si,torch.ones_like(event),ht)
        u,hu=self.concept_second(ci,event,hu)
        delta=.5*self.read(torch.cat((t,u),-1)).tanh()
        return delta,(hs,hc,ht,hu)

class CoupledTransport(CachedTransport):
    def __init__(self,n,trie,exchange):
        super().__init__(n,trie)
        self.field203=CoupledField()
        self.exchange203=exchange
        self.scale203=1.
    def core(self,x,state=None,remote=True):
        z,st,r,lp,base=super(Transport,self).core(x,None if state is None else state[:13],remote)
        prior=torch.cat((torch.full_like(x[:,:1],256) if state is None else state[0],x[:,:-1]),1)
        event=(self.letters[prior]&~self.letters[x])[...,None].to(z.dtype)
        delta,extra=self.field203(z,r,event,None if state is None else state[18:],self.exchange203)
        if self.scale203:
            z=z+self.scale203*delta
            base=self.byte(z)
        B,T=x.shape
        if state is None:
            c0=z.new_zeros(B,self.trie175.n+1,dtype=torch.float64)
            escape0=z.new_zeros(B,dtype=torch.float64)
            e0=z.new_zeros(B,dtype=torch.float64)
            prev=z.new_full((B,256),-math.log(256),dtype=torch.float64)
            node=torch.zeros(B,dtype=torch.long,device=x.device)
        else:c0,escape0,e0,prev,node=state[13:18]
        boundary=~self.letters[x]
        ix=torch.arange(1,T+1,device=x.device)[None].expand(B,T)
        last=torch.where(boundary,ix,0).cummax(1).values
        # One distribution per observed delimiter, not per byte.
        bz=z[boundary]
        q=self.wordhead(bz).double().softmax(-1)[:,1:]*self.gate175(bz).double().sigmoid()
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
        nodes=self.trie175.walk(x,node)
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
        return z,(*st,cnext,enext,evidence[:,-1],native[:,-1],nodes[:,-1],*extra),r,lp,law

@torch.no_grad()
def preflight203(m,parent,initial=False):
    x=torch.tensor([list((b'The river rose. Xylophonic zzzword. '+bytes([255,0,128]))*4)]*2)
    m.scale203=0.
    assert torch.equal(m(x),parent(x))
    m.scale203=1.
    if initial:assert torch.equal(m(x),parent(x))
    parity(m)
    full=m(x);parts=[];st=None
    for part in x.split(7,1):
        _,st,_,_,law=m.core(part,st);parts.append(law)
    assert len(st)==22
    torch.testing.assert_close(full,torch.cat(parts,1),rtol=3e-4,atol=7e-5)
    torch.testing.assert_close(full.double().exp().sum(-1),torch.ones_like(full[...,0],dtype=torch.float64),rtol=1e-5,atol=2e-6)
    assert all(torch.isfinite(h).all() for h in st[18:])
    assert all(h.abs().max()>0 for h in st[18:])
    print('RAW203_PARITY '+json.dumps(dict(exchange=m.exchange203,initial=initial,disabled_exact=True,causal=True,chunk=True,normalized=True,extra_states=4)),flush=True)

def event_loss(law,x,y):
    # Equal weight per complete word, including termination, after
    # the first 128 observed bytes. All target labels are training only.
    lp=law.log_softmax(-1)
    obs=lp.gather(-1,y[...,None]).squeeze(-1)
    cum=F.pad(obs.cumsum(1),(1,0))
    b=[];s=[];e=[]
    for i in range(len(x)):
        raw=bytes(x[i].tolist()+[int(y[i,-1])])
        for m in WORD.finditer(raw):
            a,v=m.span()
            if a>=128 and v<len(raw):
                b.append(i);s.append(a-1);e.append(v-1)
    assert b
    b,s,e=map(torch.tensor,(b,s,e))
    nll=-(cum[b,e]-cum[b,s]+torch.logsumexp(lp[b,e][:,torch.as_tensor(DELIMS)],-1))
    return nll.mean(),len(b)

def train(parent,models,source,lex,nsteps,progress,identity):
    rng=np.random.default_rng(20301)
    opts=[torch.optim.AdamW(m.field203.parameters(),lr=.0005) for m in models]
    trace=[];seen=events=unknown=0;t=time.perf_counter()
    for step in range(nsteps):
        x,y,w=sample(source,lex,rng,6,512)
        w[:,:127]=-100
        active=w>=0;spell=[v for v in spelling_events(x,y,lex) if v[1]>=127]
        stat={}
        for name,m,o in zip(('isolated','coupled'),models,opts):
            z,_,_,_,law=m.core(x)
            bc=F.cross_entropy(law[:,127:].transpose(1,2),y[:,127:])
            wc=F.cross_entropy(m.wordhead(z[active]),w[active])
            native,oc=native_spelling(m.byte(z),y,spell)
            ev,n=event_loss(law,x,y)
            loss=bc+.25*wc+.10*ev+.2*native+.25*oc
            o.zero_grad();assert torch.isfinite(loss);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.field203.parameters(),1.,error_if_nonfinite=True);o.step()
            with torch.no_grad():
                word=m.wordhead(z[active]);target=w[active]
                rank=word[:,1:].topk(5).indices+1
                stat[name]=dict(bpb=float(bc)/math.log(2),word_ce=float(wc),event_ce=float(ev),native_ce=float(native),oov_spelling=float(oc),
                    word1=float((rank[:,0]==target).float().mean()),word5=float((rank==target[:,None]).any(1).float().mean()))
        seen+=y.numel();events+=n;unknown+=len(spell)
        if step==0 or (step+1)%128==0 or step+1==nsteps:
            rec=dict(step=step+1,source_bytes=seen,events_each=events,unknown_events_each=unknown,
                combined_bytes_per_second=2*seen/(time.perf_counter()-t),**stat)
            trace.append(rec);print('RAW203_TRACE '+json.dumps(rec),flush=True)
            snapshot=dict(architecture='Raw203CoupledField',identity=identity,completed_steps=step+1,
                source_bytes=seen,events_each=events,unknown_events_each=unknown,trace=trace,numpy_rng=rng.bit_generator.state,
                variants={name:dict(field=m.field203.state_dict(),optimizer=o.state_dict(),exchange=m.exchange203)
                    for name,m,o in zip(('isolated','coupled'),models,opts)})
            assert all(steps([o])==[step+1] for o in opts)
            tmp=progress.with_suffix('.tmp');torch.save(snapshot,tmp);tmp.replace(progress)
    for m in models:m.eval().requires_grad_(False)
    return trace,seen,events,unknown


def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=512)
    ap.add_argument('--phase',choices=['train','audit'],required=True)
    ap.add_argument('--progress',type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(20300)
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
    for exchange in (False,True):
        m=CoupledTransport(len(lex.words),trie,exchange)
        missing=m.load_state_dict(state,strict=False)
        assert not missing.unexpected_keys and all(k.startswith('field203.') for k in missing.missing_keys)
        m.eval().requires_grad_(False);m.field203.requires_grad_(True)
        models.append(m)
    models[1].field203.load_state_dict(models[0].field203.state_dict())
    identity=dict(parent_sha256=sha,words=lex.words,train_manifest=em,seed=20300,operator='Raw203CoupledField')
    a.out.parent.mkdir(parents=True,exist_ok=True);a.progress.parent.mkdir(parents=True,exist_ok=True)
    if a.phase=='train':
        for m in models:preflight203(m,parent,True)
        trace,bytes_seen,seen,unknown=train(parent,models,source,lex,a.steps,a.progress,identity)
        for m in models:
            preflight203(m,parent)
            for k,v in state.items():assert torch.equal(m.state_dict()[k],v)
        assert digest(a.parent)==sha
        print('RAW203_TRAIN_COMPLETE '+json.dumps(dict(steps_each=a.steps,events_each=seen,unknown_events_each=unknown,source_bytes=bytes_seen,checkpoint_sha256=digest(a.progress))),flush=True)
        return
    payload=torch.load(a.progress,map_location='cpu',weights_only=True)
    assert payload['architecture']=='Raw203CoupledField' and payload['identity']==identity and payload['completed_steps']==a.steps
    trace=payload['trace'];seen=payload['events_each'];unknown=payload['unknown_events_each'];bytes_seen=payload['source_bytes']
    for n,m in zip(('isolated','coupled'),models):
        m.field203.load_state_dict(payload['variants'][n]['field'])
        m.eval().requires_grad_(False)
    # Byte/chunk/normalization parity on trained adapters, not just zero init.
    for m in models:
        preflight203(m,parent)
        for k,v in state.items():assert torch.equal(m.state_dict()[k],v)
    cr=calibration_words(cal);base=cal_report(parent,cal,cr);base['spelling']=cal_spelling(parent,cal,lex)
    print('RAW203_BASE_CAL '+json.dumps(compact(base)),flush=True)
    sweep={};eligible=[]
    for name,m in zip(('isolated','coupled'),models):
        sweep[name]={}
        for s in (.25,.5,1.):
            m.scale203=s;v=cal_report(m,cal,cr);v['spelling']=cal_spelling(m,cal,lex)
            sweep[name][str(s)]=v
            print('RAW203_CAL '+json.dumps(dict(model=name,scale=s,**compact(v))),flush=True)
            if (v['metrics']['bpb']<=base['metrics']['bpb']-.003 and v['event_ce']<=base['event_ce']-.02
                and v['cert']['top1']>=base['cert']['top1'] and
                v['generation']['repetition']<=base['generation']['repetition']+.015 and
                v['spelling']['unknown']['integrated_ce']<=base['spelling']['unknown']['integrated_ce']+.01):
                eligible.append((v['event_ce'],name,s))
    selected=min(eligible)[1:] if eligible else None
    print('RAW203_SELECT '+json.dumps(dict(selected=selected,eligible=eligible)),flush=True)
    # Fixed-strength comparisons isolate the incremental distant signal.
    variants=[('raw189',parent,None,False),
              ('isolated',models[0],1.,False),
              ('coupled',models[1],1.,True),
              ('exchange_cut',models[1],1.,False)]
    if selected and selected[1]!=1.:
        variants.append(('calibrated',models[('isolated','coupled').index(selected[0])],selected[1],selected[0]=='coupled'))
    fr=fresh(a.books,dm,rows);wiki=wiki_fixtures(a.wiki);report={}
    for n,m,s,exchange in variants:
        if s is not None:m.scale203=s;m.exchange203=exchange;parity(m)
        dev=dev_report(m,rows,fr);rec=external_evaluate(m,wiki,256,2048);ext=external_summary(rec)
        gen=generation(m,wiki)
        report[n]=dict(dev=dev,wiki=ext,wiki_records=rec,wiki_generation=gen,scale=s,exchange=exchange)
        print('RAW203_RESULT '+json.dumps(dict(model=n,scale=s,dev=compact(dev),wiki=ext,wiki_repetition=gen['mean_repetition'])),flush=True)
        for v in dev['generation']['records'][:3]:print('RAW203_SAMPLE '+json.dumps(dict(model=n,**v)),flush=True)
        if n!='raw189':
            ci=external_paired(report['raw189']['wiki_records'],rec)
            print('RAW203_EXTERNAL_CI '+json.dumps(dict(model=n,**ci)),flush=True)
    broad_report={}
    for domain,rr in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        ev=targets(rr,lex);panel={}
        for n,m,s,exchange in variants:
            if s is not None:m.scale203=s;m.exchange203=exchange
            rec=broad(m,rr,ev,'correct');panel[n]=dict(summary=metrics(rec),records=rec)
            if n!='raw189':
                panel[n]['ci']=paired(panel['raw189']['records'],rec)
            print('RAW203_BROAD '+json.dumps(dict(domain=domain,model=n,summary=panel[n]['summary'],ci=panel[n].get('ci'))),flush=True)
        print('RAW203_CONTEXT_GAIN '+json.dumps(dict(domain=domain,
            coupled_minus_isolated=paired(panel['isolated']['records'],panel['coupled']['records']),
            exchange_cut_minus_correct=paired(panel['coupled']['records'],panel['exchange_cut']['records']))),flush=True)
        broad_report[domain]=panel
    assert digest(a.parent)==sha
    payload.update(selected=selected,promotion=False)
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,wiki_sha256=TEST_SHA,trace=trace,
        calibration=base,sweep=sweep,selected=selected,report=report,broad=broad_report,events_each=seen,
        unknown_events_each=unknown,source_bytes=bytes_seen,train_manifest=tm,expanded_manifest=em,dev_manifest=dm,
        native_weights_frozen=True,promotion=False),indent=2,allow_nan=False))
    print('RAW203_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,events_each=seen,
        unknown_events_each=unknown,source_bytes=bytes_seen,parameters_each=sum(p.numel() for p in models[0].field203.parameters()),
        native_weights_frozen=True,promotion=False)),flush=True)
if __name__=='__main__':main()
