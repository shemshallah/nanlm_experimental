"""Raw199: dense train-corpus conditional information ratio. A nested two-word predictor and full 16-word predictor share embeddings; only their log odds difference enters frozen Raw189 native transport. Matched chronological and sorted-remote histories."""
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


class ConditionalField(RelativeField):
    def __init__(self,n,sequence_order):
        super().__init__(n,ordered=True)
        self.sequence_order=sequence_order
        self.local199=nn.Sequential(nn.Linear(128,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,n))
    def remote(self,h):
        # Preserve exactly the same last two words and earlier multiset.
        if not self.sequence_order:
            h=torch.cat((h[:,:-2].sort(-1).values,h[:,-2:]),1)
        return super().forward(h)
    def decompose(self,h):
        local=self.local199(self.embed(h[:,-2:]).reshape(len(h),128))
        remote=self.remote(h)
        return local,local+remote
    def forward(self,z,h):
        # log P_full(w) - log P_local(w) differs from this residual
        # by a vocabulary-wide constant, which cancels in normalization.
        return self.remote(h)

class ConditionalTransport(RelativeTransport):
    def __init__(self,n,trie,sequence_order):
        super().__init__(n,trie,True)
        self.residual193=ConditionalField(n,sequence_order)
    def semantic_field(self,ids,event,z,state):
        read,st=super().semantic_field(ids,event,z,state)
        if self.mode191=='wrong':
            # Reverse remote history but preserve both local suffix words.
            orig=torch.cat((read[...,:-1].flip(-1),read[...,-1:]),-1)
            read=torch.cat((orig[...,:-2].flip(-1),orig[...,-2:]),-1)
        return read,st

def draw(seq,eligible,ends,rng,batch=256):
    draws=rng.integers(int(ends[-1]),size=batch)
    book=np.searchsorted(ends,draws,side='right')
    offsets=np.r_[0,ends[:-1]]
    h=np.empty((batch,16),dtype=np.int64);y=np.empty(batch,dtype=np.int64)
    for b in np.unique(book):
        mask=book==b
        at=eligible[b][draws[mask]-offsets[b]]
        h[mask]=seq[b][at[:,None]+np.arange(-16,0)[None,:]]
        y[mask]=seq[b][at]-1
    assert (y>=0).all()
    return torch.from_numpy(h),torch.from_numpy(y)

@torch.no_grad()
def decomposition_test(model,n):
    h=torch.randint(1,n+1,(6,16));h[0]=0;h[1,:-2]=0
    z=torch.zeros(len(h),D)
    l,f=model.decompose(h);d=model(z,h)
    torch.testing.assert_close((l+d).log_softmax(-1),f.log_softmax(-1),atol=1e-6,rtol=1e-6)
    assert torch.equal(d[:2],torch.zeros_like(d[:2]))
    ratio=f.double().log_softmax(-1)-l.double().log_softmax(-1)
    q=torch.randn_like(ratio)
    torch.testing.assert_close((q+ratio).softmax(-1),(q+d.double()).softmax(-1),rtol=3e-6,atol=1e-8)
    print('RAW199_DECOMPOSITION '+json.dumps(dict(exact_ratio_up_to_constant=True,local_only_zero=True,empty_zero=True)),flush=True)

def train(parent,models,source,lex,nsteps,progress,identity,resume=None):
    assert resume is None
    seq=training_sequences(source,lex)
    eligible=[np.flatnonzero(v[16:]>0)+16 for v in seq]
    ends=np.cumsum([len(v) for v in eligible],dtype=np.int64)
    assert ends[-1]>100000
    print('RAW199_CORPUS '+json.dumps(dict(train_sequences=len(seq),train_word_events=sum(map(len,seq)),known_eligible=int(ends[-1]))),flush=True)
    rng=np.random.default_rng(19901)
    opts=[torch.optim.AdamW(m.residual193.parameters(),lr=.001) for m in models]
    trace=[];seen=absent_seen=0;t=time.perf_counter()
    for step in range(nsteps):
        h,y=draw(seq,eligible,ends,rng)
        absent=~(h==y[:,None]+1).any(1)
        seen+=len(y);absent_seen+=int(absent.sum())
        stat={}
        for name,m,o in zip(('unordered','ordered'),models,opts):
            a=m.residual193;a.train()
            l,f=a.decompose(h)
            ce_l=F.cross_entropy(l,y,reduction='none')
            ce_f=F.cross_entropy(f,y,reduction='none')
            weight=1.+.5*absent.float()
            # Every sampled target supervises both nested distributions.
            # Local model receives its own CE, preventing a free lexical bias.
            loss=(weight*(ce_l+ce_f)).sum()/weight.sum()/2
            o.zero_grad();assert torch.isfinite(loss);loss.backward()
            torch.nn.utils.clip_grad_norm_(a.parameters(),1.,error_if_nonfinite=True);o.step()
            with torch.no_grad():
                rank=f.topk(5).indices;gain=ce_l-ce_f
                stat[name]=dict(local_ce=float(ce_l.mean()),full_ce=float(ce_f.mean()),
                    conditional_gain=float(gain.mean()),absent_gain=float(gain[absent].mean()) if absent.any() else None,
                    local_top1=float((l.argmax(-1)==y).float().mean()),full_top1=float((rank[:,0]==y).float().mean()),
                    full_top5=float((rank==y[:,None]).any(1).float().mean()),ratio_rms=float((f-l).square().mean().sqrt()))
        if step==0 or (step+1)%128==0 or step+1==nsteps:
            rec=dict(step=step+1,events_each=seen,absent_events_each=absent_seen,
                combined_events_per_second=2*seen/(time.perf_counter()-t),**stat)
            trace.append(rec);print('RAW199_TRACE '+json.dumps(rec),flush=True)
            snapshot=dict(architecture='Raw199ConditionalInformation',identity=identity,completed_steps=step+1,
                events_each=seen,absent_events_each=absent_seen,source_bytes=None,trace=trace,numpy_rng=rng.bit_generator.state,
                variants={n:dict(residual=m.residual193.state_dict(),optimizer=o.state_dict(),sequence_order=m.residual193.sequence_order)
                    for n,m,o in zip(('unordered','ordered'),models,opts)})
            # Some biases in remote branch have gradients even at zero init;
            # verify actual optimizer counters for both arms.
            assert all(steps([o])==[step+1] for o in opts)
            tmp=progress.with_suffix('.tmp');torch.save(snapshot,tmp);tmp.replace(progress)
    for m in models:m.eval().requires_grad_(False)
    return trace,opts,seen,absent_seen,None

@torch.no_grad()
def test199(m,parent,lex,initial):
    # Inherited initial_test checks reversal of just one suffix word,
    # so verify the actual two-word intervention here instead.
    x=torch.tensor([list((b'The river rose. Xylophonic zzzword. '+bytes([255,0,128]))*4)]*2)
    m.scale191=0.;assert torch.equal(m(x),parent(x))
    m.scale191=1.
    if initial:torch.testing.assert_close(m(x),parent(x),rtol=2e-5,atol=5e-6)
    m.zero193=True
    torch.testing.assert_close(m(x),parent(x),rtol=2e-5,atol=5e-6)
    m.zero193=False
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
    m.mode191='wrong'
    rev,_=m.semantic_field(ids,event,torch.zeros(2,20,D),None)
    assert torch.equal(rev,torch.cat((hist[...,:-2].flip(-1),hist[...,-2:]),-1))
    m.mode191='correct'
    decomposition_test(m.residual193,len(lex.words))
    print('RAW199_PARITY '+json.dumps(dict(ordered=m.residual193.sequence_order,initial=initial,disabled_exact=True,causal=True,normalized=True,chunk=True,ring_rotation=True,order_intervention=True)),flush=True)


def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=2048)
    ap.add_argument('--phase',choices=['train','audit'],required=True)
    ap.add_argument('--progress',type=Path,required=True)
    ap.add_argument('--resume',type=Path)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(19900)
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
        m=ConditionalTransport(len(lex.words),trie,ordered)
        missing=m.load_state_dict(state,strict=False)
        assert not missing.unexpected_keys and all(k.startswith('residual193.') for k in missing.missing_keys)
        m.eval().requires_grad_(False);m.residual193.requires_grad_(True)
        models.append(m)
    models[1].residual193.load_state_dict(models[0].residual193.state_dict())
    identity=dict(parent_sha256=sha,words=lex.words,train_manifest=em,seed=19900,operator='Raw199ConditionalInformation')
    a.out.parent.mkdir(parents=True,exist_ok=True);a.progress.parent.mkdir(parents=True,exist_ok=True)
    if a.phase=='train':
        for m in models:test199(m,parent,lex,True)
        resume=torch.load(a.resume,map_location='cpu',weights_only=True) if a.resume else None
        trace,opts,seen,absent_seen,bytes_seen=train(parent,models,source,lex,a.steps,a.progress,identity,resume)
        for m in models:
            test199(m,parent,lex,False)
            for k,v in state.items():assert torch.equal(m.state_dict()[k],v)
        assert digest(a.parent)==sha
        print('RAW199_TRAIN_COMPLETE '+json.dumps(dict(steps_each=a.steps,events_each=seen,absent_events_each=absent_seen,source_bytes=bytes_seen,checkpoint_sha256=digest(a.progress))),flush=True)
        return
    assert a.resume is None
    payload=torch.load(a.progress,map_location='cpu',weights_only=True)
    assert payload['architecture']=='Raw199ConditionalInformation' and payload['identity']==identity and payload['completed_steps']==a.steps
    trace=payload['trace'];seen=payload['events_each'];absent_seen=payload['absent_events_each'];bytes_seen=payload['source_bytes']
    for n,m in zip(('unordered','ordered'),models):
        m.residual193.load_state_dict(payload['variants'][n]['residual'])
        m.eval().requires_grad_(False)
    # Byte/chunk/normalization parity on trained adapters, not just zero init.
    for m in models:
        test199(m,parent,lex,False)
        for k,v in state.items():assert torch.equal(m.state_dict()[k],v)
    cr=calibration_words(cal);base=cal_report(parent,cal,cr);base['spelling']=cal_spelling(parent,cal,lex)
    print('RAW199_BASE_CAL '+json.dumps(compact(base)),flush=True)
    sweep={};eligible=[]
    for name,m in zip(('unordered','ordered'),models):
        sweep[name]={}
        for s in (.25,.5,1.):
            m.scale191=s;v=cal_report(m,cal,cr);v['spelling']=cal_spelling(m,cal,lex)
            sweep[name][str(s)]=v
            print('RAW199_CAL '+json.dumps(dict(model=name,scale=s,**compact(v))),flush=True)
            if (v['metrics']['bpb']<=base['metrics']['bpb']-.003 and v['event_ce']<=base['event_ce']-.02
                and v['cert']['top1']>=base['cert']['top1'] and
                v['generation']['repetition']<=base['generation']['repetition']+.015):
                eligible.append((v['event_ce'],name,s))
    selected=min(eligible)[1:] if eligible else None
    print('RAW199_SELECT '+json.dumps(dict(selected=selected,eligible=eligible)),flush=True)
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
        print('RAW199_RESULT '+json.dumps(dict(model=n,scale=s,dev=compact(dev),wiki=ext,wiki_repetition=gen['mean_repetition'])),flush=True)
        for v in dev['generation']['records'][:3]:print('RAW199_SAMPLE '+json.dumps(dict(model=n,**v)),flush=True)
        if n!='raw189':
            ci=external_paired(report['raw189']['wiki_records'],rec)
            print('RAW199_EXTERNAL_CI '+json.dumps(dict(model=n,**ci)),flush=True)
    broad_report={}
    for domain,rr in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        ev=targets(rr,lex);panel={}
        models[1].mode191='correct'
        pair_panel=heldout_pairs(models[1],rr,ev)
        discrimination={name:pair_report(m.residual193,pair_panel) for name,m in zip(('unordered','ordered'),models)}
        print('RAW199_REAL_PAIR_AUDIT '+json.dumps(dict(domain=domain,**discrimination)),flush=True)
        for n,m,s,mode,zero in variants:
            if s is not None:m.scale191=s;m.mode191=mode;m.zero193=zero
            rec=broad(m,rr,ev,'correct');panel[n]=dict(summary=metrics(rec),records=rec)
            if n!='raw189':
                panel[n]['ci']=paired(panel['raw189']['records'],rec)
                assert abs(panel[n]['summary']['oov']['ce']-panel['raw189']['summary']['oov']['ce'])<2e-5
            print('RAW199_BROAD '+json.dumps(dict(domain=domain,model=n,summary=panel[n]['summary'],ci=panel[n].get('ci'))),flush=True)
        print('RAW199_CONTEXT_GAIN '+json.dumps(dict(domain=domain,
            ordered_minus_unordered=paired(panel['unordered']['records'],panel['ordered']['records']),
            reversed_minus_correct=paired(panel['ordered']['records'],panel['reversed_order']['records']),
            zero_words_minus_correct=paired(panel['ordered']['records'],panel['zero_words']['records']))),flush=True)
        broad_report[domain]=dict(models=panel,real_pair_audit=discrimination)
    assert digest(a.parent)==sha
    payload.update(selected=selected,promotion=False)
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,wiki_sha256=TEST_SHA,trace=trace,
        calibration=base,sweep=sweep,selected=selected,report=report,broad=broad_report,events_each=seen,
        absent_events_each=absent_seen,source_bytes=bytes_seen,train_manifest=tm,expanded_manifest=em,dev_manifest=dm,
        native_weights_frozen=True,promotion=False),indent=2,allow_nan=False))
    print('RAW199_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,events_each=seen,
        absent_events_each=absent_seen,source_bytes=bytes_seen,parameters_each=sum(p.numel() for p in models[0].residual193.parameters()),
        native_weights_frozen=True,promotion=False)),flush=True)
if __name__=='__main__':main()
