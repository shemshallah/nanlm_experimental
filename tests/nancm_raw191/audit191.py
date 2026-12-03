"""Raw191: frozen native model plus corpus-derived distant lexical association.
Learn a compact directional association field from TRAIN books only, using
lag 3..16 word events. No target or two most recent word identities enter
the context field. Multiplicative correction preserves unknown-class mass,
gate and native escape. Select scale only on calibration. Fixed-scale and
wrong-address controls remain diagnostic, never promotion.
"""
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

RANK=48
DECAY=.92
def associations(seq,n):
    # Context anchors are frequent enough for a reliable estimate, excluding
    # the 64 most frequent known forms. No manually supplied lexical classes.
    t=time.perf_counter()
    count=sum((np.bincount(v,minlength=n+1) for v in seq),np.zeros(n+1,dtype=np.int64))
    ordered=np.argsort(-count[1:],kind='stable')+1
    anchors=ordered[64:64+2048]
    aid=np.zeros(n+1,dtype=np.int32);aid[anchors]=np.arange(1,len(anchors)+1)
    counts=np.zeros((len(anchors)+1,n+1),dtype=np.float32)
    events=0
    for ids in seq:
        aa=aid[ids]
        for lag in range(3,17):
            a=aa[:-lag];w=ids[lag:]
            use=(a>0)&(w>0)
            np.add.at(counts,(a[use],w[use]),1.)
            events+=int(use.sum())
    # Relative odds versus the corpus unigram distribution. A 128-event
    # Dirichlet prior prevents rare counts from producing extreme lifts.
    prior=(count[1:]+1.).astype(np.float64);prior/=prior.sum()
    C=torch.from_numpy(counts[1:,1:])
    p=torch.tensor(prior,dtype=torch.float32)
    odds=(C+128*p[None])/(C.sum(-1,keepdim=True)+128)/p[None]
    M=odds.log().clamp(-3.,3.)
    U,S,V=torch.svd_lowrank(M,q=RANK,niter=2)
    root=S.clamp_min(0).sqrt()
    vin=torch.zeros(n+1,RANK);vin[torch.from_numpy(anchors.copy())]=U*root
    vout=(V*root).T.contiguous()
    assert torch.isfinite(vin).all() and torch.isfinite(vout).all()
    print('RAW191_ASSOCIATIONS '+json.dumps(dict(anchors=len(anchors),rank=RANK,
        train_words=int(count.sum()),directional_pairs=events,
        total_seconds=time.perf_counter()-t,spectral_energy=float(S.square().sum()/M.square().sum()))),flush=True)
    return vin,vout,count

class SemanticTransport(CachedTransport):
    def __init__(self,n,trie,vin,vout):
        super().__init__(n,trie)
        self.scale191=1.
        self.mode191='correct'
        self.register_buffer('assoc_in191',vin.clone(),persistent=True)
        self.register_buffer('assoc_out191',vout.clone(),persistent=True)
        self.register_buffer('terminal191',torch.where(trie.hi[:,52]>trie.lo[:,52],trie.lo[:,52]+1,0),persistent=False)
        # Fixed permutation among actual nonzero anchors, preserving density.
        ix=(vin.abs().sum(-1)>0).nonzero().flatten()
        perm=torch.arange(n+1);perm[ix]=ix.roll(137)
        self.register_buffer('perm191',perm,persistent=False)
    def semantic_field(self,ids,event,z,state):
        B,T=ids.shape
        if state is None:
            h=z.new_zeros(B,RANK);mass=z.new_zeros(B,1)
            queue=torch.zeros(B,2,dtype=torch.long,device=z.device)
        else:h,mass,queue=state[18:]
        count=event.long().cumsum(1)
        width=int(count[:,-1].max())
        mean=lambda h,m:h/m.clamp_min(1.)
        if not width:return mean(h,mass)[:,None].expand(B,T,RANK),(h,mass,queue)
        loc=torch.where(event,torch.arange(T,device=z.device)[None],T).sort(1).values[:,:width].clamp_max(T-1)
        obs=ids.gather(1,loc)
        # Compact event clock: after each completed word, only the word
        # three positions behind the next target enters the association sum.
        held=[mean(h,mass)]
        for k in range(width):
            active=(count[:,-1]>k)
            a=queue[:,0]
            if self.mode191=='wrong':a=self.perm191[a]
            v=self.assoc_in191[a]
            valid=(v.abs().sum(-1,keepdim=True)>0).to(z.dtype)
            h=torch.where(active[:,None],DECAY*h+v,h)
            mass=torch.where(active[:,None],DECAY*mass+valid,mass)
            queue=torch.where(active[:,None],torch.stack((queue[:,1],obs[:,k]),1),queue)
            held.append(mean(h,mass))
        history=torch.stack(held,1).gather(1,count[...,None].expand(B,T,RANK))
        return history,(h,mass,queue)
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
            correction=(held[boundary]@self.assoc_out191).double()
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

@torch.no_grad()
def preflight(m,parent,lex):
    x=torch.tensor([list((b'The river rose. Xylophonic zzzword. '+bytes([255,0,128]))*4)]*2)
    m.scale191=0.;assert torch.equal(m(x),parent(x))
    m.scale191=1.;parity(m)
    full=m(x);st=None;parts=[]
    for part in x.split(7,1):
        _,st,_,_,law=m.core(part,st);parts.append(law)
    torch.testing.assert_close(full,torch.cat(parts,1),rtol=3e-4,atol=7e-5)
    torch.testing.assert_close(full.double().exp().sum(-1),torch.ones_like(full[...,0],dtype=torch.float64),rtol=1e-5,atol=2e-6)
    # Explicit lag test, independent of corpus order or text spelling.
    a=(m.assoc_in191.abs().sum(-1)>0).nonzero().flatten()[0]
    ids=torch.tensor([[int(a),1,2,3]])
    z=torch.zeros(1,4,128)
    held,st=m.semantic_field(ids,torch.ones_like(ids,dtype=torch.bool),z,None)
    assert torch.equal(held[:,:2],torch.zeros_like(held[:,:2]))
    assert torch.equal(held[0,2],m.assoc_in191[a])
    print('RAW191_PARITY '+json.dumps(dict(disabled_exact=True,causal=True,chunk=True,normalized=True,lag3_exact=True)),flush=True)

@torch.no_grad()
def broad(net,rows,ev,mode):
    offset=H-256 if mode=='local256' else 0
    perm=swap_indices(rows);out=[]
    for i in range(0,len(rows),4):
        rr=rows[i:i+4];ee=ev[i:i+4]
        raw=[r['raw'] for r in rr]
        if mode=='wrong_remote':raw=[rows[perm[i+j]]['raw'][:H-256]+v[H-256:] for j,v in enumerate(raw)]
        assert all(v[H-256:]==r['raw'][H-256:] for v,r in zip(raw,rr))
        x=torch.tensor([list(v[offset:-1]) for v in raw])
        law=net(x).double().log_softmax(-1)
        gold=torch.tensor([list(r['raw'][H:]) for r in rr])
        nll=-law[:,H-offset-1:].gather(-1,gold[...,None]).squeeze(-1)
        for j,(r,events) in enumerate(zip(rr,ee)):
            wr=[]
            for e in events:
                s=e['start']-offset-1;w=e['word'];n=len(w)
                p=law[j,s:s+n].gather(-1,torch.tensor(list(w))[:,None]).sum()
                p+=torch.logsumexp(law[j,s+n,torch.as_tensor(DELIMS)],0)
                wr.append(dict(known=bool(e['ident']),occurrence=e['occurrence'],length=e['length'],nll=-float(p)))
            out.append(dict(group=r['group'],offset=r['offset'],bits=float(nll[j].sum())/math.log(2),bytes=T,events=wr))
    return out

def metrics(rec):
    ev=[e for r in rec for e in r['events']]
    sub=lambda s:dict(n=len(s),ce=float(np.mean([e['nll'] for e in s]))) if s else dict(n=0)
    return dict(bpb=sum(r['bits'] for r in rec)/sum(r['bytes'] for r in rec),words=sub(ev),
        known_absent=sub([e for e in ev if e['known'] and e['occurrence']=='absent']),
        oov=sub([e for e in ev if not e['known']]),recent=sub([e for e in ev if e['occurrence']=='recent']))

def paired(a,b):
    g={}
    for x,y in zip(a,b):
        assert (x['group'],x['offset'])==(y['group'],y['offset'])
        assert len(x['events'])==len(y['events'])
        v=g.setdefault(x['group'],np.zeros(8))
        v[:2]+=[y['bits']-x['bits'],x['bytes']]
        for e,f in zip(x['events'],y['events']):
            assert (e['known'],e['occurrence'],e['length'])==(f['known'],f['occurrence'],f['length'])
            d=f['nll']-e['nll'];v[2:4]+=[d,1]
            if e['known'] and e['occurrence']=='absent':v[4:6]+=[d,1]
            if not e['known']:v[6:8]+=[d,1]
    z=np.array(list(g.values()));rng=np.random.default_rng(19103)
    d=z[rng.integers(len(z),size=(3000,len(z)))].sum(1)
    return {k:np.quantile(d[:,i]/d[:,i+1].clip(min=1),[.025,.975]).tolist() for k,i in
        [('delta_bpb',0),('delta_word_ce',2),('delta_known_absent_ce',4),('delta_oov_ce',6)]}

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(19100)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw189Diagnostic' and ck['native189']['selected']=='raw180_word_cycle'
    assert digest(a.wiki)==TEST_SHA
    chunks,cal,tm=corpus(a.books,6000000);rows,dm=fixtures(a.books)
    more,em=expanded(a.books,tm,96000000)
    assert not {r['sha256'] for r in tm+em}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==ck['native158']['words'] and lex.inputs==ck['native158']['inputs']
    seq=training_sequences(more,lex)
    vin,vout,count=associations(seq,len(lex.words))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(architecture='Raw191Associations',words=lex.words,vin=vin,vout=vout,
        counts=torch.from_numpy(count),parent_sha256=sha,train_manifest=em),a.out.with_name('raw191-associations.pt'))
    trie=Trie(lex.words);state=ck['native189']['variants']['spelling']['state']
    parent=CachedTransport(len(lex.words),trie);parent.load_state_dict(state);parent.eval().requires_grad_(False)
    m=SemanticTransport(len(lex.words),trie,vin,vout)
    missing=m.load_state_dict(state,strict=False)
    assert not missing.unexpected_keys and set(missing.missing_keys)=={'assoc_in191','assoc_out191'}
    m.eval().requires_grad_(False);preflight(m,parent,lex)
    cr=calibration_words(cal);base=cal_report(parent,cal,cr);base['spelling']=cal_spelling(parent,cal,lex)
    print('RAW191_BASE_CAL '+json.dumps(compact(base)),flush=True)
    sweep={};eligible=[]
    for s in (.25,.5,1.,2.,4.):
        m.scale191=s;v=cal_report(m,cal,cr);v['spelling']=cal_spelling(m,cal,lex);sweep[str(s)]=v
        print('RAW191_CAL '+json.dumps(dict(scale=s,**compact(v))),flush=True)
        if (v['metrics']['bpb']<=base['metrics']['bpb']-.003 and
            v['event_ce']<=base['event_ce']-.02 and v['cert']['top1']>=base['cert']['top1'] and
            v['generation']['repetition']<=base['generation']['repetition']+.015 and
            v['spelling']['unknown']['integrated_ce']<=base['spelling']['unknown']['integrated_ce']+.01):
            eligible.append((v['event_ce'],s))
    selected=min(eligible)[1] if eligible else None
    print('RAW191_SELECT '+json.dumps(dict(selected=selected,eligible=eligible)),flush=True)
    variants=[('raw189',parent,None,'correct'),('semantic_fixed',m,1.,'correct'),('wrong_address',m,1.,'wrong')]
    if selected is not None and selected!=1.:variants.append(('calibrated',m,selected,'correct'))
    fr=fresh(a.books,dm,rows);wiki=wiki_fixtures(a.wiki)
    report={}
    for name,net,s,mode in variants:
        if s is not None:net.scale191=s;net.mode191=mode;parity(net)
        dev=dev_report(net,rows,fr);rec=external_evaluate(net,wiki,256,2048);ext=external_summary(rec)
        gen=generation(net,wiki)
        report[name]=dict(dev=dev,wiki=ext,wiki_records=rec,wiki_generation=gen,scale=s,mode=mode)
        print('RAW191_RESULT '+json.dumps(dict(model=name,scale=s,dev=compact(dev),wiki=ext,wiki_repetition=gen['mean_repetition'])),flush=True)
        for v in dev['generation']['records'][:3]:print('RAW191_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
        if name!='raw189':
            ci=external_paired(report['raw189']['wiki_records'],rec)
            print('RAW191_EXTERNAL_CI '+json.dumps(dict(model=name,**ci)),flush=True)
    broad_report={}
    for domain,rr in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        ev=targets(rr,lex);panel={}
        for name,net,s,mode in variants:
            if s is not None:net.scale191=s;net.mode191=mode
            rec=broad(net,rr,ev,'correct')
            panel[name]=dict(summary=metrics(rec),records=rec)
            if name!='raw189':panel[name]['ci']=paired(panel['raw189']['records'],rec)
            print('RAW191_BROAD '+json.dumps(dict(domain=domain,model=name,summary=panel[name]['summary'],ci=panel[name].get('ci'))),flush=True)
        m.scale191=1.;m.mode191='correct'
        for mode in ('local256','wrong_remote'):
            rec=broad(m,rr,ev,mode)
            panel[mode]=dict(summary=metrics(rec),records=rec,ci=paired(panel['semantic_fixed']['records'],rec))
            print('RAW191_CONTEXT '+json.dumps(dict(domain=domain,mode=mode,summary=panel[mode]['summary'],ci=panel[mode]['ci'])),flush=True)
        broad_report[domain]=panel
    assert digest(a.parent)==sha
    a.out.write_text(json.dumps(dict(parent_sha256=sha,wiki_sha256=TEST_SHA,calibration=base,
        sweep=sweep,selected=selected,report=report,broad=broad_report,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,native_weights_frozen=True,promotion=False),indent=2,allow_nan=False))
    print('RAW191_FINAL '+json.dumps(dict(selected=selected,rank=RANK,native_weights_frozen=True,promotion=False)),flush=True)
if __name__=='__main__':main()
