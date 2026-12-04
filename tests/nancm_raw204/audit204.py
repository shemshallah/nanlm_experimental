"""Raw204: matched joint continuation with coupled field before memory addressing and stored-value formation versus readout-only placement. Recover every Raw189 native optimizer counter and preserve full checkpoints."""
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

import copy
from audit162 import SupervisedRing
from audit161 import K,V,N
from audit171 import objective
from audit170 import future_labels
from audit166 import negative_mask,unlikelihood,pointers
from audit203 import CoupledField
from audit180 import cycle_events,word_cycle_loss
from audit171 import rollout

class MemoryTransport(CachedTransport):
    def __init__(self,n,trie,memory):
        super().__init__(n,trie)
        self.field203=CoupledField()
        self.memory204=memory
        self.scale203=1.
    def ring204(self,x,state=None,remote=True):
        B,T=x.shape
        old=None if state is None else state[:8]
        if state is None:
            prev=torch.full((B,1),256,dtype=torch.long,device=x.device)
            hold=self.emb.weight.new_zeros(B,K)
            hv=torch.zeros(B,dtype=torch.bool,device=x.device)
            bk=self.emb.weight.new_zeros(B,N,K)
            bv=self.emb.weight.new_zeros(B,N,V)
            bm=torch.zeros(B,N,dtype=torch.bool,device=x.device)
        else:
            prev=state[0];hold,hv,bk,bv,bm=state[8:13]
        z,old=super(SupervisedRing,self).encode(x,old,remote)
        non=~self.letters[x]
        prior=torch.cat((prev,x[:,:-1]),1)
        event=self.letters[prior]&non
        delta,extra=self.field203(z,z,event[...,None].to(z.dtype),None if state is None else state[18:],True)
        mem=z+self.scale203*delta if self.memory204 and self.scale203 else z
        ix=torch.arange(1,T+1,device=x.device)[None].expand(B,T)
        address=F.normalize(self.key161(mem),dim=-1,eps=1e-6)
        boundary=torch.where(non,ix,0).cummax(1).values
        before=torch.cat((torch.zeros_like(boundary[:,:1]),boundary[:,:-1]),1)
        allkeys=torch.cat((hold[:,None],address),1)
        q=allkeys.gather(1,boundary[...,None].expand(B,T,K))
        written=allkeys.gather(1,before[...,None].expand(B,T,K))
        qvalid=(boundary>0)|hv[:,None]
        wvalid=(before>0)|hv[:,None]
        # Compact event writes without target bytes or a Python time loop.
        ordered=torch.where(event,ix-1,T).sort(1).values
        safe=ordered.clamp_max(T-1)
        nk=written.gather(1,safe[...,None].expand(B,T,K))
        values_full=self.value161(mem).tanh()
        if self.capture162:self.writes162=values_full
        nv=values_full.gather(1,safe[...,None].expand(B,T,V))
        nm=(ordered<T)&wvalid.gather(1,safe)
        keys=torch.cat((bk,nk),1);values=torch.cat((bv,nv),1);valid=torch.cat((bm,nm),1)
        count=event.long().cumsum(1)
        slots=count[...,None]+torch.arange(N,device=x.device)[None,None]
        batch=torch.arange(B,device=x.device)[:,None,None]
        ak=keys[batch,slots];av=values[batch,slots];am=valid[batch,slots]
        if self.mode161=='wrong':q=q.roll(1,0)
        logits=torch.einsum('btk,btnk->btn',q,ak)*self.temp161.exp().clamp(1.,50.)
        logits=logits.masked_fill(~(am&qvalid[...,None]),-1e9)
        logp=torch.cat((logits,self.null161.expand(B,T,1)),2).log_softmax(-1)
        weight=logp[...,:N].exp()
        if self.mode161=='zero':weight=torch.zeros_like(weight)
        if self.oracle162 is not None:
            positive=self.oracle162
            assert positive.shape==weight.shape
            assert not (positive & ~am).any(), 'oracle label points at invalid memory slot'
            weight=torch.where(positive.any(-1,keepdim=True),positive.to(weight.dtype)/positive.sum(-1,keepdim=True).clamp_min(1),weight)
        read=torch.einsum('btn,btnv->btv',weight,av)
        r=self.signed161(self.read161(read))
        g=self.gate161(torch.cat((z,r),-1)).sigmoid()
        out=z+self.out161(g*r) if self.enabled161 else z
        last=slots[:,-1];bi=torch.arange(B,device=x.device)[:,None]
        st=(*old,allkeys.gather(1,boundary[:,-1:,None].expand(B,1,K))[:,0],
            qvalid[:,-1],keys[bi,last],values[bi,last],valid[bi,last])
        if self.scale203:out=out+self.scale203*delta
        return out,st,r,logp,extra
    def core(self,x,state=None,remote=True):
        z,st,r,lp,extra=self.ring204(x,state,remote)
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

def optimizers(m,prior):
    tags=('157','158','161','170','175')
    native=[(n,p) for n,p in m.named_parameters() if not n.startswith('field203.')]
    groups=[[p for n,p in native if not any(t in n for t in tags)]]
    groups.extend([[p for n,p in native if t in n] for t in tags])
    assert sum(map(len,groups))==len(native)
    opt=torch.optim.AdamW(groups[0],lr=.0002)
    for g in groups[1:3]:opt.add_param_group(dict(params=g,lr=.0002))
    opts=[opt,torch.optim.AdamW(groups[3],lr=.0004),torch.optim.AdamW(groups[4],lr=.0005),
          torch.optim.AdamW(groups[5],lr=.001)]
    assert len(opts)==len(prior['optimizers'])
    for o,s in zip(opts,prior['optimizers']):o.load_state_dict(copy.deepcopy(s))
    assert steps(opts)==prior['optimizer_steps']
    opts.append(torch.optim.AdamW(m.field203.parameters(),lr=.0005))
    return opts

@torch.no_grad()
def preflight204(m,trie,lex,initial=False):
    x=torch.tensor([list((b'The river rose. Xylophonic zzzword. '+bytes([255,0,128]))*4)]*2)
    base=CachedTransport(len(lex.words),trie)
    base.load_state_dict({k:v for k,v in m.state_dict().items() if not k.startswith('field203.')})
    base.eval().requires_grad_(False)
    m.scale203=0.
    torch.testing.assert_close(m(x),base(x),rtol=2e-5,atol=5e-6)
    m.scale203=1.
    if initial:torch.testing.assert_close(m(x),base(x),rtol=2e-5,atol=5e-6)
    parity(m)
    full=m(x);parts=[];st=None
    for part in x.split(7,1):
        _,st,_,_,law=m.core(part,st);parts.append(law)
    assert len(st)==22
    torch.testing.assert_close(full,torch.cat(parts,1),rtol=3e-4,atol=7e-5)
    torch.testing.assert_close(full.double().exp().sum(-1),torch.ones_like(full[...,0],dtype=torch.float64),rtol=1e-5,atol=2e-6)
    assert all(torch.isfinite(h).all() for h in st[18:])
    print('RAW204_PARITY '+json.dumps(dict(memory=m.memory204,initial=initial,disabled_parity=True,causal=True,chunk=True,normalized=True)),flush=True)

def train(parent,models,source,lex,nsteps,progress,identity,prior):
    rng=np.random.default_rng(20401);opts=[optimizers(m,prior) for m in models]
    assert not pointers(opts[0])&pointers(opts[1])
    trace=[];seen=events=unknown=teacher_neg=word_neg=0;t=time.perf_counter()
    for step in range(nsteps):
        x,y,w=sample(source,lex,rng,6,512)
        spell=spelling_events(x,y,lex)
        gold=future_labels(x,y,lex);mask=gold>=0
        neg=negative_mask(x,y)
        replay=None;cycles=[]
        if step%8==0:
            prompt=x[:4,:128]
            replay=torch.cat((prompt,rollout(parent,prompt,96)),1)
            cycles=cycle_events(replay,128)
        stat={}
        for name,m,os in zip(('readout','memory'),models,opts):
            loss,z,law,rec=objective(m,x,y,w,lex)
            bc,oc=native_spelling(m.byte(z),y,spell)
            future=F.cross_entropy(m.wordhead(m.future170(z[mask])),gold[mask])
            ul,n=unlikelihood(law,neg)
            loss=loss+.2*bc+.25*oc+.12*future+.15*ul
            if cycles:loss=loss+.6*word_cycle_loss(m(replay),cycles)
            for o in os:o.zero_grad()
            assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            for o in os:o.step()
            rec.update(native_ce=float(bc.detach()),oov_spelling=float(oc.detach()),future_ce=float(future.detach()),teacher_cycle=float(ul.detach()))
            stat[name]=rec
        seen+=y.numel();events+=int((w>=0).sum());unknown+=len(spell);teacher_neg+=n;word_neg+=len(cycles)
        if step==0 or (step+1)%64==0 or step+1==nsteps:
            expected=[v+step+1 for v in prior['optimizer_steps']]+[step+1]
            assert all(steps(os)==expected for os in opts)
            rec=dict(step=step+1,source_bytes=seen,events_each=events,unknown_events_each=unknown,teacher_neg=teacher_neg,word_neg=word_neg,
                optimizer_steps=expected,combined_bytes_per_second=2*seen/(time.perf_counter()-t),**stat)
            trace.append(rec);print('RAW204_TRACE '+json.dumps(rec),flush=True)
            snapshot=dict(architecture='Raw204MemoryFormation',identity=identity,completed_steps=step+1,
                source_bytes=seen,events_each=events,unknown_events_each=unknown,trace=trace,numpy_rng=rng.bit_generator.state,
                variants={name:dict(state=m.state_dict(),optimizers=[o.state_dict() for o in os],optimizer_steps=steps(os),memory=m.memory204)
                    for name,m,os in zip(('readout','memory'),models,opts)})
            tmp=progress.with_suffix('.tmp');torch.save(snapshot,tmp);tmp.replace(progress)
    for m in models:m.eval().requires_grad_(False)
    return trace,seen,events,unknown


def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=256)
    ap.add_argument('--phase',choices=['train','audit'],required=True)
    ap.add_argument('--progress',type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(20400)
    sha=digest(a.parent)
    ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw189Diagnostic' and ck['native189']['selected']=='raw180_word_cycle'
    assert digest(a.wiki)==TEST_SHA
    chunks,cal,tm=corpus(a.books,6000000);rows,dm=fixtures(a.books)
    more,em=expanded(a.books,tm,96000000)
    assert not {r['sha256'] for r in tm+em}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==ck['native158']['words'] and lex.inputs==ck['native158']['inputs']
    source=[v for v in more if len(v)>513];assert source
    trie=Trie(lex.words);prior=ck['native189']['variants']['spelling'];state=prior['state']
    parent=CachedTransport(len(lex.words),trie);parent.load_state_dict(state);parent.eval().requires_grad_(False)
    models=[]
    for memory in (False,True):
        m=MemoryTransport(len(lex.words),trie,memory)
        missing=m.load_state_dict(state,strict=False)
        assert not missing.unexpected_keys and all(k.startswith('field203.') for k in missing.missing_keys)
        m.eval().requires_grad_(True)
        models.append(m)
    models[1].field203.load_state_dict(models[0].field203.state_dict())
    identity=dict(parent_sha256=sha,words=lex.words,train_manifest=em,seed=20400,operator='Raw204MemoryFormation')
    a.out.parent.mkdir(parents=True,exist_ok=True);a.progress.parent.mkdir(parents=True,exist_ok=True)
    if a.phase=='train':
        for m in models:preflight204(m,trie,lex,True)
        trace,bytes_seen,seen,unknown=train(parent,models,source,lex,a.steps,a.progress,identity,prior)
        for m in models:
            preflight204(m,trie,lex)
        assert digest(a.parent)==sha
        print('RAW204_TRAIN_COMPLETE '+json.dumps(dict(steps_each=a.steps,events_each=seen,unknown_events_each=unknown,source_bytes=bytes_seen,checkpoint_sha256=digest(a.progress))),flush=True)
        return
    payload=torch.load(a.progress,map_location='cpu',weights_only=True)
    assert payload['architecture']=='Raw204MemoryFormation' and payload['identity']==identity and payload['completed_steps']==a.steps
    trace=payload['trace'];seen=payload['events_each'];unknown=payload['unknown_events_each'];bytes_seen=payload['source_bytes']
    for n,m in zip(('readout','memory'),models):
        m.load_state_dict(payload['variants'][n]['state'])
        m.eval().requires_grad_(False)
    # Byte/chunk/normalization parity on trained adapters, not just zero init.
    for m in models:
        preflight204(m,trie,lex)
    cr=calibration_words(cal);base=cal_report(parent,cal,cr);base['spelling']=cal_spelling(parent,cal,lex)
    print('RAW204_BASE_CAL '+json.dumps(compact(base)),flush=True)
    sweep={};eligible=[]
    for name,m in zip(('readout','memory'),models):
        sweep[name]={}
        for s in (1.,):
            m.scale203=s;v=cal_report(m,cal,cr);v['spelling']=cal_spelling(m,cal,lex)
            sweep[name][str(s)]=v
            print('RAW204_CAL '+json.dumps(dict(model=name,scale=s,**compact(v))),flush=True)
            if (v['metrics']['bpb']<=base['metrics']['bpb']-.003 and v['event_ce']<=base['event_ce']-.02
                and v['cert']['top1']>=base['cert']['top1'] and
                v['generation']['repetition']<=base['generation']['repetition']+.015 and
                v['spelling']['unknown']['integrated_ce']<=base['spelling']['unknown']['integrated_ce']+.01):
                eligible.append((v['event_ce'],name,s))
    selected=min(eligible)[1:] if eligible else None
    print('RAW204_SELECT '+json.dumps(dict(selected=selected,eligible=eligible)),flush=True)
    # Fixed-strength comparisons isolate the incremental distant signal.
    variants=[('raw189',parent,None,False),
              ('readout',models[0],1.,False),
              ('memory',models[1],1.,True),
              ('memory_cut',models[1],1.,False)]
    if selected and selected[1]!=1.:
        variants.append(('calibrated',models[('readout','memory').index(selected[0])],selected[1],selected[0]=='memory'))
    fr=fresh(a.books,dm,rows);wiki=wiki_fixtures(a.wiki);report={}
    for n,m,s,exchange in variants:
        if s is not None:m.scale203=s;m.memory204=exchange;parity(m)
        dev=dev_report(m,rows,fr);rec=external_evaluate(m,wiki,256,2048);ext=external_summary(rec)
        gen=generation(m,wiki)
        report[n]=dict(dev=dev,wiki=ext,wiki_records=rec,wiki_generation=gen,scale=s,exchange=exchange)
        print('RAW204_RESULT '+json.dumps(dict(model=n,scale=s,dev=compact(dev),wiki=ext,wiki_repetition=gen['mean_repetition'])),flush=True)
        for v in dev['generation']['records'][:3]:print('RAW204_SAMPLE '+json.dumps(dict(model=n,**v)),flush=True)
        if n!='raw189':
            ci=external_paired(report['raw189']['wiki_records'],rec)
            print('RAW204_EXTERNAL_CI '+json.dumps(dict(model=n,**ci)),flush=True)
    broad_report={}
    for domain,rr in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        ev=targets(rr,lex);panel={}
        for n,m,s,exchange in variants:
            if s is not None:m.scale203=s;m.memory204=exchange
            rec=broad(m,rr,ev,'correct');panel[n]=dict(summary=metrics(rec),records=rec)
            if n!='raw189':
                panel[n]['ci']=paired(panel['raw189']['records'],rec)
            print('RAW204_BROAD '+json.dumps(dict(domain=domain,model=n,summary=panel[n]['summary'],ci=panel[n].get('ci'))),flush=True)
        print('RAW204_CONTEXT_GAIN '+json.dumps(dict(domain=domain,
            memory_minus_readout=paired(panel['readout']['records'],panel['memory']['records']),
            memory_cut_minus_correct=paired(panel['memory']['records'],panel['memory_cut']['records']))),flush=True)
        broad_report[domain]=panel
    assert digest(a.parent)==sha
    payload.update(selected=selected,promotion=False)
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,wiki_sha256=TEST_SHA,trace=trace,
        calibration=base,sweep=sweep,selected=selected,report=report,broad=broad_report,events_each=seen,
        unknown_events_each=unknown,source_bytes=bytes_seen,train_manifest=tm,expanded_manifest=em,dev_manifest=dm,
        native_weights_frozen=False,promotion=False),indent=2,allow_nan=False))
    print('RAW204_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,events_each=seen,
        unknown_events_each=unknown,source_bytes=bytes_seen,parameters_each=sum(p.numel() for p in models[0].field203.parameters()),
        native_weights_frozen=False,promotion=False)),flush=True)
if __name__=='__main__':main()
