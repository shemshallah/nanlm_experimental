"""Raw187: directly supervised independent lexical transition field.
Matched local two-word vs recurrent expert, same corpus events, parameter
count and initial weights. Frozen Raw180 byte and memory fields. Mix
normalized word priors at observed delimiters; preserve exact native escape.
Calibration-only mixture selection, fixed .5 diagnostic independent of DEV.
"""
import argparse,copy,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from audit128 import fixtures
from audit129 import corpus
from audit131 import WORD
from audit133 import Lexicon
from audit135 import expanded
from audit146 import fixtures as wiki_fixtures,TEST_SHA
from audit153 import fresh
from audit156 import audit
from audit157 import parity
from audit165 import evaluate,summary,paired,generation
from audit167 import calibration_words,word_ce
from audit171 import gen_panel
from audit175 import Transport,Trie
from audit178 import CachedTransport
from audit181 import cal_report,dev_report,compact
from train115 import digest
from train126 import score

H=96
class Expert(nn.Module):
    def __init__(self,n,local):
        super().__init__()
        self.local=local
        self.embed=nn.Embedding(n+1,H)
        self.input=nn.Linear(2*H,H)
        self.gru=nn.GRU(H,H,batch_first=True)
        self.norm=nn.LayerNorm(H)
        self.head=nn.Linear(H,n+1)
    def hidden(self,ids,h=None,prev=None):
        B,T=ids.shape
        if prev is None:prev=torch.zeros(B,dtype=torch.long,device=ids.device)
        if h is None:h=self.embed.weight.new_zeros(B,H)
        prior=torch.cat((prev[:,None],ids[:,:-1]),1)
        x=self.input(torch.cat((self.embed(prior),self.embed(ids)),-1)).tanh()
        if self.local:
            # Exact same architecture and parameters; erase longer history.
            o,_=self.gru(x.reshape(B*T,1,H))
            o=o.reshape(B,T,H)
        else:o,_=self.gru(x,h[None])
        return o
    def read(self,h):return self.head(self.norm(h))
    def forward(self,x):return self.read(self.hidden(x))

class ExpertTransport(CachedTransport):
    def __init__(self,n,trie,expert):
        super().__init__(n,trie)
        self.expert187=expert
        self.scale187=.5
        self.mode187='correct'
        self.register_buffer('terminal187',torch.where(trie.hi[:,52]>trie.lo[:,52],trie.lo[:,52]+1,0),persistent=False)
    def event_field(self,ids,event,z,state):
        B,T=ids.shape
        if state is None:
            h=z.new_zeros(B,H)
            lastid=torch.zeros(B,dtype=torch.long,device=z.device)
            oldvalid=torch.zeros(B,dtype=torch.bool,device=z.device)
        else:h,lastid,oldvalid=state[18:]
        count=event.long().cumsum(1)
        width=int(count[:,-1].max())
        valid=(count>0)|oldvalid[:,None]
        if not width:return h[:,None].expand(B,T,H),valid,h,lastid
        loc=torch.where(event,torch.arange(T,device=z.device)[None],T).sort(1).values[:,:width].clamp_max(T-1)
        obs=ids.gather(1,loc)
        out=self.expert187.hidden(obs,h,lastid)
        held=torch.cat((h[:,None],out),1).gather(1,count[...,None].expand(B,T,H))
        last=torch.cat((lastid[:,None],obs),1).gather(1,count[:,-1:])[:,0]
        return held,valid,held[:,-1],last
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
        ids=self.terminal187[oldnode]
        held,valid,hidden,lastid=self.event_field(ids,event,z,state)
        boundary=~self.letters[x]
        ix=torch.arange(1,T+1,device=x.device)[None].expand(B,T)
        last=torch.where(boundary,ix,0).cummax(1).values
        # One distribution per observed delimiter, not per byte.
        bz=z[boundary]
        p=self.wordhead(bz).double().softmax(-1)
        if self.scale187 and len(bz):
            e=self.expert187.read(held[boundary]).double().softmax(-1)
            if self.mode187=='shuffled':e=torch.cat((e[:,:1],e[:,1:].roll(137,-1)),1)
            a=self.scale187*valid[boundary][:,None].double()
            p=(1-a)*p+a*e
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
        return z,(*st,cnext,enext,evidence[:,-1],native[:,-1],nodes[:,-1],hidden,lastid,valid[:,-1]),r,lp,law

def training_sequences(chunks,lex):
    seq=[]
    for raw in chunks:
        ids=np.fromiter((lex.ids.get(m.group(),0) for m in WORD.finditer(raw)),dtype=np.int32)
        if len(ids)>50:seq.append(ids[1:-1])
    assert seq
    return seq

def sample_words(seq,rng):
    x=[]
    for _ in range(8):
        ids=seq[int(rng.integers(len(seq)))]
        at=int(rng.integers(len(ids)-48))
        x.append(ids[at:at+49])
    x=torch.tensor(np.stack(x),dtype=torch.long)
    return x[:,:-1],x[:,1:]

def train(experts,seq,steps):
    opts=[torch.optim.AdamW(m.parameters(),lr=.0015) for m in experts]
    rng=np.random.default_rng(18701);trace=[];seen=0;t=time.perf_counter()
    for i in range(steps):
        x,y=sample_words(seq,rng);seen+=y[:,4:].numel()
        rec={}
        for name,m,o in zip(('local','recurrent'),experts,opts):
            p=m(x)[:,4:];g=y[:,4:]
            loss=F.cross_entropy(p.reshape(-1,p.shape[-1]),g.reshape(-1))
            o.zero_grad();assert torch.isfinite(loss);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);o.step()
            with torch.no_grad():
                r=p[...,1:].topk(5).indices+1
                rec[name]=dict(ce=float(loss),top1=float((r[...,0]==g).float().mean()),top5=float((r==g[...,None]).any(-1).float().mean()))
        if i==0 or (i+1)%128==0 or i+1==steps:
            r=dict(step=i+1,word_events_each=seen,combined_events_per_second=2*seen/(time.perf_counter()-t),**rec)
            trace.append(r);print('RAW187_TRACE '+json.dumps(r),flush=True)
    for m in experts:m.eval().requires_grad_(False)
    return trace,opts,seen

@torch.no_grad()
def expert_test(model,parent,seq):
    model.scale187=0.
    assert torch.equal(model(seq),parent(seq))
    model.scale187=.5;parity(model)
    law=model(seq)
    torch.testing.assert_close(law.double().exp().sum(-1),torch.ones_like(law[...,0],dtype=torch.float64),rtol=1e-5,atol=2e-6)
    st=None;parts=[]
    for b in seq.split(7,1):
        _,st,_,_,p=model.core(b,st);parts.append(p)
    torch.testing.assert_close(law,torch.cat(parts,1),rtol=3e-4,atol=7e-5)
    assert st[18].abs().max()>0 and st[20].all()
    print('RAW187_PARITY '+json.dumps(dict(local=model.expert187.local,disabled_exact=True,normalized=True,chunk=True,causal=True)),flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=768);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(18700)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw180Diagnostic' and ck['native180']['selected']=='word_cycle'
    assert digest(a.wiki)==TEST_SHA
    chunks,cal,tm=corpus(a.books,6000000);rows,dm=fixtures(a.books)
    more,em=expanded(a.books,tm,96000000)
    assert not {r['sha256'] for r in tm+em}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==ck['native158']['words'] and lex.inputs==ck['native158']['inputs']
    seq=training_sequences(more,lex)
    local=Expert(len(lex.words),True);recurrent=copy.deepcopy(local);recurrent.local=False
    assert sum(p.numel() for p in local.parameters())==sum(p.numel() for p in recurrent.parameters())
    trace,opts,seen=train((local,recurrent),seq,a.steps)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    # Recoverable standalone expert training states before evaluation.
    torch.save(dict(architecture='Raw187ExpertPreAudit',parent_sha256=sha,words=lex.words,
        variants={n:dict(state=m.state_dict(),optimizer=o.state_dict()) for n,m,o in zip(('local','recurrent'),(local,recurrent),opts)},
        word_events_each=seen),a.out.with_name('raw187-preaudit.pt'))
    trie=Trie(lex.words);state=ck['native180']['variants']['word_cycle']['state']
    parent=CachedTransport(len(lex.words),trie);parent.load_state_dict(state);parent.eval().requires_grad_(False)
    models={}
    probe=torch.tensor([list((b'The river rose. Xylophonic zzzword. '+bytes([255,0,128]))*4)]*2)
    for n,e in (('local',local),('recurrent',recurrent)):
        m=ExpertTransport(len(lex.words),trie,e)
        missing=m.load_state_dict(state,strict=False)
        assert not missing.unexpected_keys and all(k.startswith('expert187.') for k in missing.missing_keys)
        m.eval().requires_grad_(False);expert_test(m,parent,probe);models[n]=m
    cr=calibration_words(cal);base=cal_report(parent,cal,cr)
    sweep={};eligible=[]
    print('RAW187_BASE_CAL '+json.dumps(compact(base)),flush=True)
    for n,m in models.items():
        sweep[n]={}
        for s in (.25,.5,.75,1.):
            m.scale187=s;v=cal_report(m,cal,cr);sweep[n][str(s)]=v
            print('RAW187_CAL '+json.dumps(dict(model=n,scale=s,**compact(v))),flush=True)
            if (v['metrics']['bpb']<=base['metrics']['bpb']-.005 and v['event_ce']<=base['event_ce']-.02
                and v['cert']['top1']>=base['cert']['top1'] and v['generation']['repetition']<=base['generation']['repetition']+.015):
                eligible.append((v['event_ce'],n,s))
    selected=min(eligible)[1:] if eligible else None
    print('RAW187_SELECT '+json.dumps(dict(selected=selected,eligible=eligible)),flush=True)
    # Fixed half-mixture diagnostic, independent of calibration results.
    variants=[('raw180',parent,None),('local_half',models['local'],.5),('recurrent_half',models['recurrent'],.5)]
    if selected and selected[1]!=.5:variants.append(('selected',models[selected[0]],selected[1]))
    fr=fresh(a.books,dm,rows);wiki=wiki_fixtures(a.wiki);report={}
    for n,m,s in variants:
        if s is not None:m.scale187=s;parity(m)
        dev=dev_report(m,rows,fr);rec=evaluate(m,wiki,256,2048);ext=summary(rec)
        g=generation(m,wiki)
        report[n]=dict(dev=dev,wiki=ext,wiki_records=rec,wiki_generation=g,scale=s)
        print('RAW187_RESULT '+json.dumps(dict(model=n,scale=s,dev=compact(dev),wiki=ext,wiki_repetition=g['mean_repetition'])),flush=True)
        for v in dev['generation']['records'][:3]:print('RAW187_SAMPLE '+json.dumps(dict(model=n,**v)),flush=True)
        if n!='raw180':
            ci=paired(report['raw180']['wiki_records'],rec);report[n]['wiki_ci']=ci
            print('RAW187_EXTERNAL_CI '+json.dumps(dict(model=n,**ci)),flush=True)
    # Causal identity intervention on fixed half mixture; no post-hoc tuning.
    m=models['recurrent'];m.scale187=.5
    rr=[(r['context'],r['target'],r['book'],'fresh') for r in fr]
    ab={}
    for mode in ('correct','shuffled'):
        m.mode187=mode;ab[mode]=dict(metrics=score(m,rr)['overall'],cert=audit(m,fr),event_ce=word_ce(m,fr))
    m.mode187='correct';m.scale187=0.
    ab['disabled']=dict(metrics=score(m,rr)['overall'],cert=audit(m,fr),event_ce=word_ce(m,fr))
    print('RAW187_ABLATION '+json.dumps(ab),flush=True)
    assert digest(a.parent)==sha
    payload=dict(ck,architecture='Raw187Diagnostic',promotion=False,parent_sha256=sha,
        native187=dict(selected=selected,word_events_each=seen,variants={n:dict(state=e.state_dict(),optimizer=o.state_dict())
          for n,e,o in zip(('local','recurrent'),(local,recurrent),opts)}))
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,wiki_sha256=TEST_SHA,trace=trace,calibration=base,
        sweep=sweep,selected=selected,report=report,ablation=ab,word_events_each=seen,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,promotion=False),indent=2,allow_nan=False))
    print('RAW187_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,word_events_each=seen,
        parameters_each=sum(p.numel() for p in local.parameters()),native_weights_frozen=True,promotion=False)),flush=True)
if __name__=='__main__':main()
