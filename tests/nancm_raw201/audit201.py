"""Raw201: frozen Raw199 local/full bounded probability mixtures. Matched confidence routers trained on exact complete-word native likelihood; no expert or native weight updates."""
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

from relation195 import RelativeField
from audit194 import OrderedTransport

from audit195 import RelativeTransport,initial_test
from audit198 import heldout_pairs,pair_report
from audit166 import steps
from audit199 import ConditionalTransport



class MixtureTransport(ConditionalTransport):
    def __init__(self,n,trie,full):
        super().__init__(n,trie,True)
        self.full201=full
        self.router201=nn.Sequential(nn.Linear(8,16),nn.GELU(),nn.Linear(16,1))
        nn.init.zeros_(self.router201[-1].weight)
        nn.init.constant_(self.router201[-1].bias,-3.)
    def mixture201(self,native,h):
        local,full=self.residual193.decompose(h)
        expert=(full if self.full201 else local).double().softmax(-1)
        a=native.clamp_min(1e-300)
        b=expert.clamp_min(1e-300)
        # Confidence and agreement are available before observing the target.
        f=torch.stack((-(a*a.log()).sum(-1)/10,
            -(b*b.log()).sum(-1)/10,a.max(-1).values,b.max(-1).values,
            (a-b).abs().sum(-1)/2,(a*b).sum(-1),
            h.ne(0).double().mean(-1),h[:,-2:].ne(0).double().mean(-1)),1)
        gate=.5*self.router201(f.float()).double().sigmoid()
        gate=gate*self.scale191*h[:,-2:].ne(0).any(-1,keepdim=True)
        return (1-gate)*native+gate*expert,gate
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
            if self.remote193 and not self.zero193:
                h=held[boundary]
                native=p[:,1:]/(1-p[:,:1]).clamp_min(1e-300)
                mix,_=self.mixture201(native,h)
                p=torch.cat((p[:,:1],mix*(1-p[:,:1])),1)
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

@torch.no_grad()
def preflight201(m,parent,lex):
    x=torch.tensor([list((b'The river rose. Xylophonic zzzword. '+bytes([255,0,128]))*4)]*2)
    m.scale191=0.;assert torch.equal(m(x),parent(x))
    m.scale191=1.;m.zero193=True
    assert torch.equal(m(x),parent(x))
    m.zero193=False;parity(m)
    full=m(x);st=None;parts=[]
    for v in x.split(7,1):
        _,st,_,_,law=m.core(v,st);parts.append(law)
    torch.testing.assert_close(full,torch.cat(parts,1),rtol=3e-4,atol=7e-5)
    torch.testing.assert_close(full.double().exp().sum(-1),torch.ones_like(full[...,0],dtype=torch.float64),rtol=1e-5,atol=2e-6)
    p=torch.randn(4,len(lex.words),dtype=torch.float64).softmax(-1)
    h=torch.randint(1,len(lex.words)+1,(4,16));h[0]=0
    mix,g=m.mixture201(p,h)
    assert torch.equal(mix[0],p[0]) and (g>=0).all() and (g<=.5).all()
    torch.testing.assert_close(mix.sum(-1),torch.ones(4,dtype=torch.float64),atol=1e-12,rtol=0.)
    print('RAW201_PARITY '+json.dumps(dict(full=m.full201,disabled_exact=True,zero_exact=True,chunk=True,causal=True,normalized=True,bounded=True)),flush=True)

def train(parent,models,source,lex,nsteps,progress,identity):
    rng=np.random.default_rng(20101);gen=torch.Generator().manual_seed(20102)
    opts=[torch.optim.AdamW(m.router201.parameters(),lr=.003) for m in models]
    trace=[];seen=absent_seen=bytes_seen=0;err=0.;t=time.perf_counter()
    for step in range(nsteps):
        x,y,_=sample(source,lex,rng,6,512)
        data=features(parent,models[1],x,y,lex)
        err=max(err,data[-1]);data=data[:-1]
        ix=torch.randperm(len(data[-2]),generator=gen)[:256]
        z,h,base,known,escape,gold,absent=(v[ix] for v in data)
        seen+=len(ix);absent_seen+=int(absent.sum());bytes_seen+=y.numel()
        native=base.double().softmax(-1)
        baseline=-torch.logaddexp(known.double()+native.gather(1,gold[:,None])[:,0].log(),escape.double())
        stat={}
        for name,m,o in zip(('local','full'),models,opts):
            mix,gate=m.mixture201(native,h)
            nll=-torch.logaddexp(known.double()+mix.gather(1,gold[:,None])[:,0].log(),escape.double())
            weight=1.+.5*absent.double()
            loss=(weight*nll).sum()/weight.sum()
            o.zero_grad();assert torch.isfinite(loss);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.router201.parameters(),1.,error_if_nonfinite=True);o.step()
            with torch.no_grad():
                rank=mix.topk(5).indices
                stat[name]=dict(event_ce=float(nll.mean()),native_ce=float(baseline.mean()),
                    gain=float((baseline-nll).mean()),absent_gain=float((baseline-nll)[absent].mean()) if absent.any() else None,
                    gate_mean=float(gate.mean()),gate_max=float(gate.max()),
                    head1=float((rank[:,0]==gold).float().mean()),head5=float((rank==gold[:,None]).any(-1).float().mean()))
        if step==0 or (step+1)%128==0 or step+1==nsteps:
            rec=dict(step=step+1,events_each=seen,absent_events_each=absent_seen,source_bytes=bytes_seen,
                max_event_decomposition_error=err,combined_events_per_second=2*seen/(time.perf_counter()-t),**stat)
            trace.append(rec);print('RAW201_TRACE '+json.dumps(rec),flush=True)
            snapshot=dict(architecture='Raw201BoundedMixture',identity=identity,completed_steps=step+1,
                events_each=seen,absent_events_each=absent_seen,source_bytes=bytes_seen,trace=trace,
                numpy_rng=rng.bit_generator.state,sample_rng=gen.get_state(),
                variants={name:dict(router=m.router201.state_dict(),optimizer=o.state_dict())
                    for name,m,o in zip(('local','full'),models,opts)})
            assert all(steps([o])==[step+1] for o in opts)
            tmp=progress.with_suffix('.tmp');torch.save(snapshot,tmp);tmp.replace(progress)
    for m in models:m.eval().requires_grad_(False)
    return trace,opts,seen,absent_seen,bytes_seen


def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','prior','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=512)
    ap.add_argument('--phase',choices=['train','audit'],required=True)
    ap.add_argument('--progress',type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(20100)
    sha=digest(a.parent);psha=digest(a.prior)
    prior=torch.load(a.prior,map_location='cpu',weights_only=True)
    assert prior['architecture']=='Raw199ConditionalInformation' and prior['completed_steps']==2048 and prior['identity']['parent_sha256']==sha
    ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw189Diagnostic' and ck['native189']['selected']=='raw180_word_cycle'
    assert digest(a.wiki)==TEST_SHA
    chunks,cal,tm=corpus(a.books,6000000);rows,dm=fixtures(a.books)
    more,em=expanded(a.books,tm,96000000)
    assert not {r['sha256'] for r in tm+em}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==ck['native158']['words'] and lex.inputs==ck['native158']['inputs']
    assert prior['identity']['words']==lex.words and prior['identity']['train_manifest']==em
    source=[v for v in more if len(v)>513];assert source
    trie=Trie(lex.words);state=ck['native189']['variants']['spelling']['state']
    parent=CachedTransport(len(lex.words),trie);parent.load_state_dict(state);parent.eval().requires_grad_(False)
    models=[]
    for full in (False,True):
        m=MixtureTransport(len(lex.words),trie,full)
        missing=m.load_state_dict(state,strict=False)
        assert not missing.unexpected_keys and all(k.startswith(('residual193.','router201.')) for k in missing.missing_keys)
        m.residual193.load_state_dict(prior['variants']['ordered']['residual'])
        m.eval().requires_grad_(False);m.router201.requires_grad_(True)
        models.append(m)
    models[1].router201.load_state_dict(models[0].router201.state_dict())
    identity=dict(parent_sha256=sha,prior_sha256=psha,words=lex.words,train_manifest=em,seed=20100,operator='Raw201BoundedMixture')
    a.out.parent.mkdir(parents=True,exist_ok=True);a.progress.parent.mkdir(parents=True,exist_ok=True)
    if a.phase=='train':
        for m in models:preflight201(m,parent,lex)
        trace,opts,seen,absent_seen,bytes_seen=train(parent,models,source,lex,a.steps,a.progress,identity)
        for m in models:
            preflight201(m,parent,lex)
            for k,v in state.items():assert torch.equal(m.state_dict()[k],v)
            for k,v in prior['variants']['ordered']['residual'].items():assert torch.equal(m.residual193.state_dict()[k],v)
        assert digest(a.parent)==sha and digest(a.prior)==psha
        print('RAW201_TRAIN_COMPLETE '+json.dumps(dict(steps_each=a.steps,events_each=seen,absent_events_each=absent_seen,source_bytes=bytes_seen,checkpoint_sha256=digest(a.progress))),flush=True)
        return
    payload=torch.load(a.progress,map_location='cpu',weights_only=True)
    assert payload['architecture']=='Raw201BoundedMixture' and payload['identity']==identity and payload['completed_steps']==a.steps
    trace=payload['trace'];seen=payload['events_each'];absent_seen=payload['absent_events_each'];bytes_seen=payload['source_bytes']
    for n,m in zip(('local','full'),models):
        m.router201.load_state_dict(payload['variants'][n]['router'])
        m.eval().requires_grad_(False)
    # Byte/chunk/normalization parity on trained adapters, not just zero init.
    for m in models:
        preflight201(m,parent,lex)
        for k,v in state.items():assert torch.equal(m.state_dict()[k],v)
        for k,v in prior['variants']['ordered']['residual'].items():assert torch.equal(m.residual193.state_dict()[k],v)
    cr=calibration_words(cal);base=cal_report(parent,cal,cr);base['spelling']=cal_spelling(parent,cal,lex)
    print('RAW201_BASE_CAL '+json.dumps(compact(base)),flush=True)
    sweep={};eligible=[]
    for name,m in zip(('local','full'),models):
        sweep[name]={}
        for s in (.25,.5,1.):
            m.scale191=s;v=cal_report(m,cal,cr);v['spelling']=cal_spelling(m,cal,lex)
            sweep[name][str(s)]=v
            print('RAW201_CAL '+json.dumps(dict(model=name,scale=s,**compact(v))),flush=True)
            if (v['metrics']['bpb']<=base['metrics']['bpb']-.003 and v['event_ce']<=base['event_ce']-.02
                and v['cert']['top1']>=base['cert']['top1'] and
                v['generation']['repetition']<=base['generation']['repetition']+.015):
                eligible.append((v['event_ce'],name,s))
    selected=min(eligible)[1:] if eligible else None
    print('RAW201_SELECT '+json.dumps(dict(selected=selected,eligible=eligible)),flush=True)
    # Fixed-strength comparisons isolate the incremental distant signal.
    variants=[('raw189',parent,None,'correct',False),
              ('local',models[0],1.,'correct',False),
              ('full',models[1],1.,'correct',False),
              ('zero_words',models[1],1.,'correct',True),
              ('reversed_order',models[1],1.,'wrong',False)]
    if selected and selected[1]!=1.:
        variants.append(('calibrated',models[('local','full').index(selected[0])],selected[1],'correct',False))
    fr=fresh(a.books,dm,rows);wiki=wiki_fixtures(a.wiki);report={}
    for n,m,s,mode,zero in variants:
        if s is not None:m.scale191=s;m.mode191=mode;m.zero193=zero;parity(m)
        dev=dev_report(m,rows,fr);rec=external_evaluate(m,wiki,256,2048);ext=external_summary(rec)
        gen=generation(m,wiki)
        report[n]=dict(dev=dev,wiki=ext,wiki_records=rec,wiki_generation=gen,scale=s,mode=mode,zero=zero)
        print('RAW201_RESULT '+json.dumps(dict(model=n,scale=s,dev=compact(dev),wiki=ext,wiki_repetition=gen['mean_repetition'])),flush=True)
        for v in dev['generation']['records'][:3]:print('RAW201_SAMPLE '+json.dumps(dict(model=n,**v)),flush=True)
        if n!='raw189':
            ci=external_paired(report['raw189']['wiki_records'],rec)
            print('RAW201_EXTERNAL_CI '+json.dumps(dict(model=n,**ci)),flush=True)
    broad_report={}
    for domain,rr in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        ev=targets(rr,lex);panel={}
        for n,m,s,mode,zero in variants:
            if s is not None:m.scale191=s;m.mode191=mode;m.zero193=zero
            rec=broad(m,rr,ev,'correct');panel[n]=dict(summary=metrics(rec),records=rec)
            if n!='raw189':
                panel[n]['ci']=paired(panel['raw189']['records'],rec)
                assert abs(panel[n]['summary']['oov']['ce']-panel['raw189']['summary']['oov']['ce'])<2e-5
            print('RAW201_BROAD '+json.dumps(dict(domain=domain,model=n,summary=panel[n]['summary'],ci=panel[n].get('ci'))),flush=True)
        print('RAW201_CONTEXT_GAIN '+json.dumps(dict(domain=domain,
            full_minus_local=paired(panel['local']['records'],panel['full']['records']),
            reversed_minus_correct=paired(panel['full']['records'],panel['reversed_order']['records']),
            zero_words_minus_correct=paired(panel['full']['records'],panel['zero_words']['records']))),flush=True)
        broad_report[domain]=panel
    assert digest(a.parent)==sha and digest(a.prior)==psha
    payload.update(selected=selected,promotion=False)
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,wiki_sha256=TEST_SHA,trace=trace,
        calibration=base,sweep=sweep,selected=selected,report=report,broad=broad_report,events_each=seen,
        absent_events_each=absent_seen,source_bytes=bytes_seen,train_manifest=tm,expanded_manifest=em,dev_manifest=dm,
        native_weights_frozen=True,promotion=False),indent=2,allow_nan=False))
    print('RAW201_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,events_each=seen,
        absent_events_each=absent_seen,source_bytes=bytes_seen,parameters_each=sum(p.numel() for p in models[0].router201.parameters()),
        native_weights_frozen=True,promotion=False)),flush=True)
if __name__=='__main__':main()
