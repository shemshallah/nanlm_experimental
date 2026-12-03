"""Raw198: matched continuation of Raw197 ordinary field on naturally occurring same-suffix, different-target pairs. Pairwise difference-of-differences cancels lexical and common-suffix bias. Both arms share data and inherited optimizer state; only candidate adds pair discrimination loss."""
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
from audit166 import steps
from audit197 import SignedTransport,reverse_history



def pairs(h,gold,absent,groups=None):
    # Distinct real histories; same last TWO known words; both labels
    # absent from own context and neither label in the other 16-word history.
    # Greedy disjoint matching, no target-derived inference feature.
    hh=h.tolist();yy=gold.tolist();aa=absent.tolist()
    bins={};left=[];right=[]
    for i,(v,g,a) in enumerate(zip(hh,yy,aa)):
        if not a or min(v[-2:])<=0 or sum(w>0 for w in v[:-2])<3:continue
        key=tuple(v[-2:]);bucket=bins.setdefault(key,[])
        for k,j in enumerate(bucket):
            if yy[j]==g or hh[j]==v or yy[j]+1 in v or g+1 in hh[j]:continue
            if groups is not None and groups[i]==groups[j]:continue
            left.append(j);right.append(i);bucket.pop(k);break
        else:bucket.append(i)
    return torch.tensor(left,dtype=torch.long),torch.tensor(right,dtype=torch.long)

def interaction(c,gold,i,j):
    # Difference of differences: ANY additive context-independent
    # lexical bias, or correction depending only on the common suffix,
    # cancels exactly. Positive margin favors the two true assignments.
    return (c[i,gold[i]]-c[i,gold[j]])-(c[j,gold[i]]-c[j,gold[j]])

def pair_test():
    h=torch.tensor([[0]*11+[1,2,3,4,5],[0]*11+[3,2,1,4,5],
                    [0]*11+[1,2,3,4,6],[0]*11+[2,3,1,4,5]])
    y=torch.tensor([6,7,8,6]);a=torch.ones(4,dtype=torch.bool)
    i,j=pairs(h,y,a)
    assert i.tolist()==[0] and j.tolist()==[1]
    c=torch.zeros(4,10);c[0,6]=2.;c[1,7]=3.
    m=interaction(c,y,i,j);assert m.item()==5.
    bias=torch.arange(10.)*7
    assert torch.equal(m,interaction(c+bias,y,i,j))
    assert torch.equal(m,interaction(c,y,j,i))
    wrong=y.clone();wrong[i]=y[j];wrong[j]=y[i]
    assert torch.equal(-m,interaction(c,wrong,i,j))
    print('RAW198_PAIR_TEST '+json.dumps(dict(shared_suffix=True,disjoint_targets=True,bias_cancellation=True,assignment_swap=True)),flush=True)

def loss_and_rank(adapter,data,i,j,extra):
    z,h,base,known,escape,gold,absent=data
    correction=adapter(z,h)
    wrong=adapter(z,reverse_history(h))
    def event_loss(c):
        lp=(base+c).log_softmax(-1)
        nll=-torch.logaddexp(known+lp.gather(1,gold[:,None])[:,0],escape)
        return nll,lp
    event,lp=event_loss(correction);negative,_=event_loss(wrong)
    valid=absent & (h!=reverse_history(h)).any(-1)
    weight=1.+.5*absent.to(event.dtype)
    contrast=(F.softplus(event-negative)*valid).sum()/valid.sum().clamp_min(1)
    margin=interaction(correction,gold,i,j)
    pair_loss=F.softplus(-margin).mean() if len(i) else correction.sum()*0.
    loss=(weight*event).sum()/weight.sum()+.1*contrast+.001*correction.square().mean()
    if extra:loss=loss+.5*pair_loss
    with torch.no_grad():
        rank=lp.topk(5).indices
        rec=dict(event_ce=float(event.mean()),head1=float((rank[:,0]==gold).float().mean()),
            head5=float((rank==gold[:,None]).any(-1).float().mean()),
            absent_ce=float(event[absent].mean()) if absent.any() else None,
            pair_n=len(i),pair_ce=float(pair_loss),pair_margin=float(margin.mean()) if len(i) else None,
            pair_accuracy=float(((margin>0).float()+.5*(margin==0).float()).mean()) if len(i) else None,
            correction_rms=float(correction.square().mean().sqrt()))
    return loss,rec

def train(parent,models,source,lex,nsteps,progress,identity,prior):
    import copy
    rng=np.random.default_rng();rng.bit_generator.state=copy.deepcopy(prior['numpy_rng'])
    gen=torch.Generator();gen.set_state(prior['sample_rng'])
    opts=[torch.optim.AdamW(m.residual193.parameters(),lr=.001) for m in models]
    start=prior['completed_steps']
    for m,o in zip(models,opts):
        m.residual193.load_state_dict(prior['variants']['ordinary']['residual'])
        o.load_state_dict(copy.deepcopy(prior['variants']['ordinary']['optimizer']))
    assert all(steps([o])==[start] for o in opts)
    trace=[];seen=absent_seen=bytes_seen=pair_seen=pair_updates=0;err=0.;t=time.perf_counter()
    for step in range(nsteps):
        x,y,_=sample(source,lex,rng,6,512)
        data=features(parent,models[1],x,y,lex);err=max(err,data[-1]);data=data[:-1]
        n=len(data[-2]);i,j=pairs(data[1],data[-2],data[-1])
        # Prioritize matched events identically in both arms, and fill
        # the remaining batch with randomly drawn nonmatched events.
        take=torch.randperm(len(i),generator=gen)[:96]
        i=i[take];j=j[take]
        chosen=torch.cat((i,j))
        mask=torch.ones(n,dtype=torch.bool);mask[chosen]=False
        rest=mask.nonzero().flatten();rest=rest[torch.randperm(len(rest),generator=gen)]
        ix=torch.cat((chosen,rest[:max(0,256-len(chosen))]))
        data=tuple(v[ix] for v in data)
        i,j=torch.arange(len(i)),torch.arange(len(i),len(chosen))
        seen+=len(ix);absent_seen+=int(data[-1].sum());bytes_seen+=y.numel()
        pair_seen+=len(i);pair_updates+=int(bool(len(i)))
        stat={}
        for k,(name,m,o) in enumerate(zip(('control','paired'),models,opts)):
            m.residual193.train()
            loss,rec=loss_and_rank(m.residual193,data,i,j,k==1)
            o.zero_grad();assert torch.isfinite(loss);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.residual193.parameters(),1.,error_if_nonfinite=True)
            o.step();stat[name]=rec
        if step==0 or (step+1)%128==0 or step+1==nsteps:
            rec=dict(step=step+1,optimizer_step=start+step+1,events_each=seen,absent_events_each=absent_seen,
                pairs_each=pair_seen,pair_updates=pair_updates,source_bytes=bytes_seen,max_event_decomposition_error=err,
                combined_events_per_second=2*seen/(time.perf_counter()-t),**stat)
            trace.append(rec);print('RAW198_TRACE '+json.dumps(rec),flush=True)
            snapshot=dict(architecture='Raw198RealPairRelative',identity=identity,completed_steps=step+1,
                optimizer_step=start+step+1,events_each=seen,absent_events_each=absent_seen,source_bytes=bytes_seen,
                pairs_each=pair_seen,pair_updates=pair_updates,max_event_decomposition_error=err,trace=trace,
                numpy_rng=rng.bit_generator.state,sample_rng=gen.get_state(),
                variants={name:dict(residual=m.residual193.state_dict(),optimizer=o.state_dict())
                    for name,m,o in zip(('control','paired'),models,opts)})
            assert all(steps([o])==[start+step+1] for o in opts)
            tmp=progress.with_suffix('.tmp');torch.save(snapshot,tmp);tmp.replace(progress)
    assert pair_seen>100 and pair_updates>nsteps//4,(pair_seen,pair_updates)
    for m in models:m.eval().requires_grad_(False)
    return trace,opts,seen,absent_seen,bytes_seen

@torch.no_grad()
def heldout_pairs(field,rows,ev):
    hh=[];yy=[];gg=[]
    for at in range(0,len(rows),4):
        rr=rows[at:at+4];ee=ev[at:at+4]
        x=torch.tensor([list(r['raw'][:-1]) for r in rr])
        node=torch.zeros(len(x),dtype=torch.long)
        nodes=field.trie175.walk(x,node)
        old=torch.cat((node[:,None],nodes[:,:-1]),1)
        prev=torch.cat((torch.full_like(x[:,:1],256),x[:,:-1]),1)
        event=field.letters[prev]&~field.letters[x]
        ids=field.terminal191[old]
        held,_=field.semantic_field(ids,event,torch.zeros(len(x),x.shape[1],D),None)
        for b,(r,events) in enumerate(zip(rr,ee)):
            for e in events:
                if e['ident'] and e['occurrence']=='absent':
                    hh.append(held[b,e['start']-1].clone());yy.append(e['ident']-1);gg.append(r['group'])
    h=torch.stack(hh);gold=torch.tensor(yy);i,j=pairs(h,gold,torch.ones(len(h),dtype=torch.bool),gg)
    # Pack the two sides and score in bounded batches.
    return h[torch.cat((i,j))],gold[torch.cat((i,j))],len(i)

@torch.no_grad()
def pair_report(adapter,panel):
    h,gold,n=panel
    if not n:return dict(n=0)
    margins=[]
    for k in range(0,n,128):
        i=torch.arange(k,min(k+128,n));j=i+n
        a=adapter(torch.zeros(len(i),D),h[i]);b=adapter(torch.zeros(len(j),D),h[j])
        r=torch.arange(len(i));margins.append((a[r,gold[i]]-a[r,gold[j]])-(b[r,gold[i]]-b[r,gold[j]]))
    m=torch.cat(margins)
    return dict(n=n,accuracy=float(((m>0).float()+.5*(m==0).float()).mean()),margin=float(m.mean()),
        assignment_ce=float(F.softplus(-m).mean()))

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','prior','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1024)
    ap.add_argument('--phase',choices=['train','audit'],required=True)
    ap.add_argument('--progress',type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(19500)
    sha=digest(a.parent);prior_sha=digest(a.prior)
    prior=torch.load(a.prior,map_location='cpu',weights_only=True)
    assert prior['architecture']=='Raw197SignedRelative' and prior['completed_steps']==1024 and prior['identity']['parent_sha256']==sha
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
    for _ in range(3):
        m=SignedTransport(len(lex.words),trie,False)
        missing=m.load_state_dict(state,strict=False)
        assert not missing.unexpected_keys and all(k.startswith('residual193.') for k in missing.missing_keys)
        m.eval().requires_grad_(False);m.residual193.requires_grad_(True)
        models.append(m)
    reference=models.pop();reference.residual193.load_state_dict(prior['variants']['ordinary']['residual']);reference.eval().requires_grad_(False)
    for m in models:m.residual193.load_state_dict(prior['variants']['ordinary']['residual'])
    identity=dict(parent_sha256=sha,prior_sha256=prior_sha,words=lex.words,train_manifest=em,operator='Raw198RealPairRelativeField')
    a.out.parent.mkdir(parents=True,exist_ok=True);a.progress.parent.mkdir(parents=True,exist_ok=True)
    if a.phase=='train':
        pair_test()
        for m in models:initial_test(m,parent,lex,False)
        trace,opts,seen,absent_seen,bytes_seen=train(parent,models,source,lex,a.steps,a.progress,identity,prior)
        for m in models:
            initial_test(m,parent,lex,False)
            for k,v in state.items():assert torch.equal(m.state_dict()[k],v)
        assert digest(a.parent)==sha and digest(a.prior)==prior_sha
        print('RAW198_TRAIN_COMPLETE '+json.dumps(dict(steps_each=a.steps,events_each=seen,absent_events_each=absent_seen,source_bytes=bytes_seen,checkpoint_sha256=digest(a.progress))),flush=True)
        return
    payload=torch.load(a.progress,map_location='cpu',weights_only=True)
    assert payload['architecture']=='Raw198RealPairRelative' and payload['identity']==identity and payload['completed_steps']==a.steps
    trace=payload['trace'];seen=payload['events_each'];absent_seen=payload['absent_events_each'];bytes_seen=payload['source_bytes']
    for n,m in zip(('control','paired'),models):
        m.residual193.load_state_dict(payload['variants'][n]['residual'])
        m.eval().requires_grad_(False)
    # Byte/chunk/normalization parity on trained adapters, not just zero init.
    for m in models:
        initial_test(m,parent,lex,False)
        for k,v in state.items():assert torch.equal(m.state_dict()[k],v)
    cr=calibration_words(cal);base=cal_report(parent,cal,cr);base['spelling']=cal_spelling(parent,cal,lex)
    print('RAW198_BASE_CAL '+json.dumps(compact(base)),flush=True)
    sweep={};eligible=[]
    for name,m in zip(('control','paired'),models):
        sweep[name]={}
        for s in (.25,.5,1.):
            m.scale191=s;v=cal_report(m,cal,cr);v['spelling']=cal_spelling(m,cal,lex)
            sweep[name][str(s)]=v
            print('RAW198_CAL '+json.dumps(dict(model=name,scale=s,**compact(v))),flush=True)
            if (v['metrics']['bpb']<=base['metrics']['bpb']-.003 and v['event_ce']<=base['event_ce']-.02
                and v['cert']['top1']>=base['cert']['top1'] and
                v['generation']['repetition']<=base['generation']['repetition']+.015):
                eligible.append((v['event_ce'],name,s))
    selected=min(eligible)[1:] if eligible else None
    print('RAW198_SELECT '+json.dumps(dict(selected=selected,eligible=eligible)),flush=True)
    # Fixed-strength comparisons isolate the incremental distant signal.
    variants=[('raw189',parent,None,'correct',False),
              ('raw197_ordinary',reference,1.,'correct',False),
              ('control',models[0],1.,'correct',False),
              ('paired',models[1],1.,'correct',False),
              ('zero_words',models[1],1.,'correct',True),
              ('reversed_order',models[1],1.,'wrong',False)]
    if selected and selected[1]!=1.:
        variants.append(('calibrated',models[('control','paired').index(selected[0])],selected[1],'correct',False))
    fr=fresh(a.books,dm,rows);wiki=wiki_fixtures(a.wiki);report={}
    for n,m,s,mode,zero in variants:
        if s is not None:m.scale191=s;m.mode191=mode;m.zero193=zero;parity(m)
        dev=dev_report(m,rows,fr);rec=external_evaluate(m,wiki,256,2048);ext=external_summary(rec)
        gen=generation(m,wiki)
        report[n]=dict(dev=dev,wiki=ext,wiki_records=rec,wiki_generation=gen,scale=s,mode=mode,zero=zero)
        print('RAW198_RESULT '+json.dumps(dict(model=n,scale=s,dev=compact(dev),wiki=ext,wiki_repetition=gen['mean_repetition'])),flush=True)
        for v in dev['generation']['records'][:3]:print('RAW198_SAMPLE '+json.dumps(dict(model=n,**v)),flush=True)
        if n!='raw189':
            ci=external_paired(report['raw189']['wiki_records'],rec)
            print('RAW198_EXTERNAL_CI '+json.dumps(dict(model=n,**ci)),flush=True)
    broad_report={}
    for domain,rr in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        ev=targets(rr,lex);panel={}
        models[1].mode191='correct'
        pair_panel=heldout_pairs(models[1],rr,ev)
        discrimination={name:pair_report(m.residual193,pair_panel) for name,m in [('raw197_ordinary',reference),('control',models[0]),('paired',models[1])]}
        print('RAW198_REAL_PAIR_AUDIT '+json.dumps(dict(domain=domain,**discrimination)),flush=True)
        for n,m,s,mode,zero in variants:
            if s is not None:m.scale191=s;m.mode191=mode;m.zero193=zero
            rec=broad(m,rr,ev,'correct');panel[n]=dict(summary=metrics(rec),records=rec)
            if n!='raw189':
                panel[n]['ci']=paired(panel['raw189']['records'],rec)
                assert abs(panel[n]['summary']['oov']['ce']-panel['raw189']['summary']['oov']['ce'])<2e-5
            print('RAW198_BROAD '+json.dumps(dict(domain=domain,model=n,summary=panel[n]['summary'],ci=panel[n].get('ci'))),flush=True)
        print('RAW198_CONTEXT_GAIN '+json.dumps(dict(domain=domain,
            paired_minus_control=paired(panel['control']['records'],panel['paired']['records']),
            reversed_minus_correct=paired(panel['paired']['records'],panel['reversed_order']['records']),
            zero_words_minus_correct=paired(panel['paired']['records'],panel['zero_words']['records']))),flush=True)
        broad_report[domain]=dict(models=panel,real_pair_audit=discrimination)
    assert digest(a.parent)==sha and digest(a.prior)==prior_sha
    payload.update(selected=selected,promotion=False)
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,wiki_sha256=TEST_SHA,trace=trace,
        calibration=base,sweep=sweep,selected=selected,report=report,broad=broad_report,events_each=seen,
        absent_events_each=absent_seen,source_bytes=bytes_seen,train_manifest=tm,expanded_manifest=em,dev_manifest=dm,
        native_weights_frozen=True,promotion=False),indent=2,allow_nan=False))
    print('RAW198_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,events_each=seen,
        absent_events_each=absent_seen,source_bytes=bytes_seen,parameters_each=sum(p.numel() for p in models[0].residual193.parameters()),
        native_weights_frozen=True,promotion=False)),flush=True)
if __name__=='__main__':main()
