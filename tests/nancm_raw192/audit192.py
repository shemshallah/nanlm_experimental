"""Raw192: exact partition-preserving contextual redistribution. Frozen Raw189 and Raw191 geometry; recent complete word identities alone are eligible. No new learned parameters, no probability removed from absent words or native escape."""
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

from audit191 import SemanticTransport,RANK,DECAY,broad,metrics,paired

WINDOW=256
SLOTS=128

def partition(p,correction,recent,scale):
    # Only redistribute mass within the eligible subset. All other
    # complete-word masses, including unknown and native escape, stay fixed.
    a=p[:,1:]
    mass=(a*recent).sum(-1,keepdim=True)
    w=a*(scale*correction).clamp(-20.,20.).exp()
    norm=(w*recent).sum(-1,keepdim=True)
    ratio=torch.where(norm>0,mass/norm.clamp_min(1e-300),torch.ones_like(norm))
    b=torch.where(recent,w*ratio,a)
    return torch.cat((p[:,:1],b),1)

class PartitionTransport(SemanticTransport):
    def __init__(self,n,trie,vin,vout,words):
        super().__init__(n,trie,vin,vout)
        self.trie175_words192=words
        self.register_buffer('length192',torch.tensor([0]+[len(w) for w in words],dtype=torch.long),persistent=False)
    def recent192(self,ids,event,boundary,state):
        B,T=ids.shape;dev=ids.device
        if state is None:
            ring=torch.zeros((B,SLOTS),dtype=torch.long,device=dev)
            ends=torch.full_like(ring,-WINDOW-1)
            pos=torch.zeros(B,dtype=torch.long,device=dev)
        else:ring,ends,pos=state[21:]
        count=event.long().cumsum(1)
        ix=torch.arange(T,device=dev)[None].expand(B,T)
        order=torch.where(event,ix,T).sort(1).values
        safe=order.clamp_max(T-1)
        new=ids.gather(1,safe).masked_fill(order==T,0)
        when=(pos[:,None]+safe).masked_fill(order==T,-WINDOW-1)
        pool=torch.cat((ring,new),1);times=torch.cat((ends,when),1)
        batch=torch.arange(B,device=dev)[:,None]
        slots=torch.arange(SLOTS,device=dev)[None]
        # Exactly the last 128 completed events can cover 256 bytes:
        # each ASCII word needs at least one letter and one delimiter.
        at=count[:,-1,None]+slots
        last=pool[batch,at];lastend=times[batch,at]
        b,t=boundary.nonzero(as_tuple=True)
        at=count[b,t,None]+slots
        ri=pool[b[:,None],at];re=times[b[:,None],at]
        # Include only words fully contained in the observed byte window.
        ok=(ri>0)&(re-self.length192[ri]>=pos[b,None]+t[:,None]-WINDOW+1)
        chosen=torch.where(ok,ri,0)
        mask=torch.zeros((len(b),self.trie175.n+1),dtype=torch.bool,device=dev)
        mask.scatter_(1,chosen,True)
        return mask[:,1:],(last,lastend,pos+T)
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
        held,semstate=self.semantic_field(ids,event,z,None if state is None else state[:21])
        boundary=~self.letters[x]
        ix=torch.arange(1,T+1,device=x.device)[None].expand(B,T)
        last=torch.where(boundary,ix,0).cummax(1).values
        # One distribution per observed delimiter, not per byte.
        recent,recstate=self.recent192(ids,event,boundary,state)
        bz=z[boundary]
        p=self.wordhead(bz).double().softmax(-1)
        if self.scale191 and len(bz):
            correction=(held[boundary]@self.assoc_out191).double()
            p=partition(p,correction,recent,self.scale191)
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
        return z,(*st,cnext,enext,evidence[:,-1],native[:,-1],nodes[:,-1],*semstate,*recstate),r,lp,law

@torch.no_grad()
def preflight192(m,parent):
    # Direct probability invariance, including empty and singleton support.
    p=torch.tensor([[.2,.1,.3,.4],[.1,.2,.3,.4],[.1,.2,.3,.4]],dtype=torch.float64)
    mask=torch.tensor([[True,False,True],[False,False,False],[False,True,False]])
    corr=torch.tensor([[1.,4.,-2.],[1.,2.,3.],[1.,2.,3.]],dtype=torch.float64)
    q=partition(p,corr,mask,1.)
    assert torch.equal(q[:,0],p[:,0]) and torch.equal(q[:,1:][~mask],p[:,1:][~mask])
    torch.testing.assert_close(q.sum(-1),p.sum(-1),rtol=0.,atol=1e-14)
    assert q[0,1]>p[0,1] and q[0,3]<p[0,3]
    torch.testing.assert_close(q[1:],p[1:],rtol=0.,atol=1e-14)
    x=torch.tensor([list((b'The river rose. Xylophonic zzzword. '+bytes([255,0,128]))*9)]*2)
    m.scale191=0.;assert torch.equal(m(x),parent(x))
    m.scale191=1.;parity(m)
    full=m(x);st=None;parts=[]
    for b in x.split(7,1):
        _,st,_,_,law=m.core(b,st);parts.append(law)
    torch.testing.assert_close(full,torch.cat(parts,1),rtol=3e-4,atol=7e-5)
    torch.testing.assert_close(full.double().exp().sum(-1),torch.ones_like(full[...,0],dtype=torch.float64),rtol=1e-5,atol=2e-6)
    # Exercise cold starts, fully expired history, mixed row events, and
    # a ring rotation at the maximum possible completed-word event density.
    word=next(w for w in m.trie175_words192 if len(w)==1)
    v=torch.tensor([list((word+b' ')*140),list(b' '*280)])
    a=m(v);st=None;out=[]
    for b in v.split(11,1):
        _,st,_,_,law=m.core(b,st);out.append(law)
    torch.testing.assert_close(a,torch.cat(out,1),rtol=3e-4,atol=7e-5)
    assert st[-1].tolist()==[280,280] and (st[-3][0]>0).all() and not st[-3][1].any()
    print('RAW192_PARITY '+json.dumps(dict(disabled_exact=True,causal=True,chunk=True,normalized=True,absent_mass_exact=True,unknown_mass_exact=True,ring_rotation=True)),flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','associations','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(19200)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw189Diagnostic' and ck['native189']['selected']=='raw180_word_cycle'
    assert digest(a.wiki)==TEST_SHA
    chunks,cal,tm=corpus(a.books,6000000);rows,dm=fixtures(a.books)
    assoc_sha=digest(a.associations)
    assoc=torch.load(a.associations,map_location='cpu',weights_only=True)
    assert assoc['architecture']=='Raw191Associations' and assoc['parent_sha256']==sha
    em=assoc['train_manifest']
    assert not {r['sha256'] for r in tm+em}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==ck['native158']['words'] and lex.inputs==ck['native158']['inputs'] and assoc['words']==lex.words
    vin,vout=assoc['vin'],assoc['vout']
    a.out.parent.mkdir(parents=True,exist_ok=True)
    trie=Trie(lex.words);state=ck['native189']['variants']['spelling']['state']
    parent=CachedTransport(len(lex.words),trie);parent.load_state_dict(state);parent.eval().requires_grad_(False)
    m=PartitionTransport(len(lex.words),trie,vin,vout,lex.words)
    missing=m.load_state_dict(state,strict=False)
    assert not missing.unexpected_keys and set(missing.missing_keys)=={'assoc_in191','assoc_out191'}
    m.eval().requires_grad_(False);preflight192(m,parent)
    cr=calibration_words(cal);base=cal_report(parent,cal,cr);base['spelling']=cal_spelling(parent,cal,lex)
    print('RAW192_BASE_CAL '+json.dumps(compact(base)),flush=True)
    sweep={};eligible=[]
    for s in (.25,.5,1.,2.,4.):
        m.scale191=s;v=cal_report(m,cal,cr);v['spelling']=cal_spelling(m,cal,lex);sweep[str(s)]=v
        print('RAW192_CAL '+json.dumps(dict(scale=s,**compact(v))),flush=True)
        if (v['metrics']['bpb']<=base['metrics']['bpb']-.003 and
            v['event_ce']<=base['event_ce']-.02 and v['cert']['top1']>=base['cert']['top1'] and
            v['generation']['repetition']<=base['generation']['repetition']+.015 and
            v['spelling']['unknown']['integrated_ce']<=base['spelling']['unknown']['integrated_ce']+.01):
            eligible.append((v['event_ce'],s))
    selected=min(eligible)[1] if eligible else None
    print('RAW192_SELECT '+json.dumps(dict(selected=selected,eligible=eligible)),flush=True)
    variants=[('raw189',parent,None,'correct'),('partition_fixed',m,1.,'correct'),('wrong_address',m,1.,'wrong')]
    if selected is not None and selected!=1.:variants.append(('calibrated',m,selected,'correct'))
    fr=fresh(a.books,dm,rows);wiki=wiki_fixtures(a.wiki)
    report={}
    for name,net,s,mode in variants:
        if s is not None:net.scale191=s;net.mode191=mode;parity(net)
        dev=dev_report(net,rows,fr);rec=external_evaluate(net,wiki,256,2048);ext=external_summary(rec)
        gen=generation(net,wiki)
        report[name]=dict(dev=dev,wiki=ext,wiki_records=rec,wiki_generation=gen,scale=s,mode=mode)
        print('RAW192_RESULT '+json.dumps(dict(model=name,scale=s,dev=compact(dev),wiki=ext,wiki_repetition=gen['mean_repetition'])),flush=True)
        for v in dev['generation']['records'][:3]:print('RAW192_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
        if name!='raw189':
            ci=external_paired(report['raw189']['wiki_records'],rec)
            print('RAW192_EXTERNAL_CI '+json.dumps(dict(model=name,**ci)),flush=True)
    broad_report={}
    for domain,rr in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        ev=targets(rr,lex);panel={}
        for name,net,s,mode in variants:
            if s is not None:net.scale191=s;net.mode191=mode
            rec=broad(net,rr,ev,'correct')
            panel[name]=dict(summary=metrics(rec),records=rec)
            if name!='raw189':
                panel[name]['ci']=paired(panel['raw189']['records'],rec)
                for key in ('oov','known_absent'):
                    assert abs(panel[name]['summary'][key]['ce']-panel['raw189']['summary'][key]['ce'])<2e-5,(domain,name,key)
            print('RAW192_BROAD '+json.dumps(dict(domain=domain,model=name,summary=panel[name]['summary'],ci=panel[name].get('ci'))),flush=True)
        m.scale191=1.;m.mode191='correct'
        for mode in ('local256','wrong_remote'):
            rec=broad(m,rr,ev,mode)
            panel[mode]=dict(summary=metrics(rec),records=rec,ci=paired(panel['partition_fixed']['records'],rec))
            print('RAW192_CONTEXT '+json.dumps(dict(domain=domain,mode=mode,summary=panel[mode]['summary'],ci=panel[mode]['ci'])),flush=True)
        broad_report[domain]=panel
    assert digest(a.parent)==sha and digest(a.associations)==assoc_sha
    a.out.write_text(json.dumps(dict(parent_sha256=sha,associations_sha256=assoc_sha,wiki_sha256=TEST_SHA,calibration=base,
        sweep=sweep,selected=selected,report=report,broad=broad_report,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,native_weights_frozen=True,promotion=False),indent=2,allow_nan=False))
    print('RAW192_FINAL '+json.dumps(dict(selected=selected,rank=RANK,native_weights_frozen=True,promotion=False)),flush=True)
if __name__=='__main__':main()
