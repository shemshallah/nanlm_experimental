"""Raw196: recoverable split-stage replay of Raw195. No change to its operator or learning objective. Atomic snapshots include training RNG and optimizer histories; audit runs independently from the uploaded checkpoint."""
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

from audit195 import RelativeTransport,initial_test,loss_and_rank
from audit166 import steps

def train(parent,models,source,lex,nsteps,progress,identity,resume=None):
    rng=np.random.default_rng(19501);gen=torch.Generator().manual_seed(19502)
    opts=[torch.optim.AdamW(m.residual193.parameters(),lr=.001) for m in models]
    trace=[];seen=absent_seen=bytes_seen=0;err=0.;t=time.perf_counter()
    start=0
    if resume is not None:
        assert resume['identity']==identity
        start=resume['completed_steps'];assert start<nsteps
        trace=resume['trace'];seen=resume['events_each'];absent_seen=resume['absent_events_each'];bytes_seen=resume['source_bytes'];err=resume['max_event_decomposition_error']
        rng.bit_generator.state=resume['numpy_rng'];gen.set_state(resume['sample_rng'])
        for name,m,o in zip(('unordered','ordered'),models,opts):
            m.residual193.load_state_dict(resume['variants'][name]['residual'])
            o.load_state_dict(resume['variants'][name]['optimizer'])
        assert all(steps([o])==[start] for o in opts)
    for step in range(start,nsteps):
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
        if step==start or (step+1)%128==0 or step+1==nsteps:
            rec=dict(step=step+1,events_each=seen,absent_events_each=absent_seen,source_bytes=bytes_seen,
                max_event_decomposition_error=err,combined_events_per_second=2*(seen-(resume['events_each'] if resume else 0))/(time.perf_counter()-t),**stat)
            trace.append(rec);print('RAW196_TRACE '+json.dumps(rec),flush=True)
            snapshot=dict(architecture='Raw196RecoverableRelative',identity=identity,completed_steps=step+1,
                events_each=seen,absent_events_each=absent_seen,source_bytes=bytes_seen,
                max_event_decomposition_error=err,trace=trace,numpy_rng=rng.bit_generator.state,sample_rng=gen.get_state(),
                variants={n:dict(residual=m.residual193.state_dict(),optimizer=o.state_dict(),ordered=m.residual193.ordered)
                  for n,m,o in zip(('unordered','ordered'),models,opts)})
            assert all(steps([o])==[step+1] for o in opts)
            tmp=progress.with_suffix('.tmp');torch.save(snapshot,tmp);tmp.replace(progress)
            print('RAW196_SNAPSHOT '+json.dumps(dict(step=step+1,path=str(progress),bytes=progress.stat().st_size)),flush=True)
    for m in models:m.eval().requires_grad_(False)
    return trace,opts,seen,absent_seen,bytes_seen

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=512)
    ap.add_argument('--phase',choices=['train','audit'],required=True)
    ap.add_argument('--progress',type=Path,required=True)
    ap.add_argument('--resume',type=Path)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(19500)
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
        m=RelativeTransport(len(lex.words),trie,ordered)
        missing=m.load_state_dict(state,strict=False)
        assert not missing.unexpected_keys and all(k.startswith('residual193.') for k in missing.missing_keys)
        m.eval().requires_grad_(False);m.residual193.requires_grad_(True)
        models.append(m)
    models[1].residual193.load_state_dict(models[0].residual193.state_dict())
    identity=dict(parent_sha256=sha,words=lex.words,train_manifest=em,seed=19500,operator='Raw195RelativeField')
    a.out.parent.mkdir(parents=True,exist_ok=True);a.progress.parent.mkdir(parents=True,exist_ok=True)
    if a.phase=='train':
        for m in models:initial_test(m,parent,lex)
        resume=torch.load(a.resume,map_location='cpu',weights_only=True) if a.resume else None
        trace,opts,seen,absent_seen,bytes_seen=train(parent,models,source,lex,a.steps,a.progress,identity,resume)
        for m in models:
            initial_test(m,parent,lex,False)
            for k,v in state.items():assert torch.equal(m.state_dict()[k],v)
        assert digest(a.parent)==sha
        print('RAW196_TRAIN_COMPLETE '+json.dumps(dict(steps_each=a.steps,events_each=seen,absent_events_each=absent_seen,source_bytes=bytes_seen,checkpoint_sha256=digest(a.progress))),flush=True)
        return
    assert a.resume is None
    payload=torch.load(a.progress,map_location='cpu',weights_only=True)
    assert payload['architecture']=='Raw196RecoverableRelative' and payload['identity']==identity and payload['completed_steps']==a.steps
    trace=payload['trace'];seen=payload['events_each'];absent_seen=payload['absent_events_each'];bytes_seen=payload['source_bytes']
    for n,m in zip(('unordered','ordered'),models):
        m.residual193.load_state_dict(payload['variants'][n]['residual'])
        m.eval().requires_grad_(False)
    # Byte/chunk/normalization parity on trained adapters, not just zero init.
    for m in models:
        initial_test(m,parent,lex,False)
        for k,v in state.items():assert torch.equal(m.state_dict()[k],v)
    cr=calibration_words(cal);base=cal_report(parent,cal,cr);base['spelling']=cal_spelling(parent,cal,lex)
    print('RAW196_BASE_CAL '+json.dumps(compact(base)),flush=True)
    sweep={};eligible=[]
    for name,m in zip(('unordered','ordered'),models):
        sweep[name]={}
        for s in (.25,.5,1.):
            m.scale191=s;v=cal_report(m,cal,cr);v['spelling']=cal_spelling(m,cal,lex)
            sweep[name][str(s)]=v
            print('RAW196_CAL '+json.dumps(dict(model=name,scale=s,**compact(v))),flush=True)
            if (v['metrics']['bpb']<=base['metrics']['bpb']-.003 and v['event_ce']<=base['event_ce']-.02
                and v['cert']['top1']>=base['cert']['top1'] and
                v['generation']['repetition']<=base['generation']['repetition']+.015):
                eligible.append((v['event_ce'],name,s))
    selected=min(eligible)[1:] if eligible else None
    print('RAW196_SELECT '+json.dumps(dict(selected=selected,eligible=eligible)),flush=True)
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
        print('RAW196_RESULT '+json.dumps(dict(model=n,scale=s,dev=compact(dev),wiki=ext,wiki_repetition=gen['mean_repetition'])),flush=True)
        for v in dev['generation']['records'][:3]:print('RAW196_SAMPLE '+json.dumps(dict(model=n,**v)),flush=True)
        if n!='raw189':
            ci=external_paired(report['raw189']['wiki_records'],rec)
            print('RAW196_EXTERNAL_CI '+json.dumps(dict(model=n,**ci)),flush=True)
    broad_report={}
    for domain,rr in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        ev=targets(rr,lex);panel={}
        for n,m,s,mode,zero in variants:
            if s is not None:m.scale191=s;m.mode191=mode;m.zero193=zero
            rec=broad(m,rr,ev,'correct');panel[n]=dict(summary=metrics(rec),records=rec)
            if n!='raw189':
                panel[n]['ci']=paired(panel['raw189']['records'],rec)
                assert abs(panel[n]['summary']['oov']['ce']-panel['raw189']['summary']['oov']['ce'])<2e-5
            print('RAW196_BROAD '+json.dumps(dict(domain=domain,model=n,summary=panel[n]['summary'],ci=panel[n].get('ci'))),flush=True)
        print('RAW196_CONTEXT_GAIN '+json.dumps(dict(domain=domain,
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
    print('RAW196_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,events_each=seen,
        absent_events_each=absent_seen,source_bytes=bytes_seen,parameters_each=sum(p.numel() for p in models[0].residual193.parameters()),
        native_weights_frozen=True,promotion=False)),flush=True)
if __name__=='__main__':main()
