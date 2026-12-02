"""Raw185: recurrent field of observed completed lexical identities, shared learned word-head geometry, zero-initialized residual. Matched continuation from Raw180, no decoding restrictions."""
import argparse,bisect,copy,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from audit128 import fixtures,run,DELIMS
from audit129 import corpus
from audit133 import Lexicon
from audit135 import expanded
from audit153 import fresh
from audit156 import D,sample,word_panel,audit
from audit157 import parity
from audit162 import oracle_panel
from audit166 import steps,pointers,self_test,negative_mask,unlikelihood
from audit167 import calibration_words,word_ce
from audit170 import future_labels,future_eval
from audit171 import Segment,objective,event_check,rollout,gen_panel
from train126 import score
from train115 import digest

from collections import Counter
from audit131 import WORD
from audit175 import Trie,Transport,transport_ablation

from audit180 import cycle_events,word_cycle_loss,cycle_test,recover as recover180
from audit175 import LETTERS
from audit161 import N

class LexicalField(Transport):
    def __init__(self,nwords,trie):
        super().__init__(nwords,trie)
        # Node terminal ids are generated from the training vocabulary only.
        term=torch.where(trie.hi[:,52]>trie.lo[:,52],trie.lo[:,52]+1,0)
        self.register_buffer('terminal185',term,persistent=False)
        self.mode185='correct'
        self.lexical185_input=nn.Linear(D,64)
        self.lexical185_gru=nn.GRU(64,64,batch_first=True)
        self.lexical185_out=nn.Linear(64,D,bias=False)
        self.lexical185_gate=nn.Linear(2*D,D)
        nn.init.zeros_(self.lexical185_out.weight)
    def lexical_state(self,ident,event,z,state):
        B,T=ident.shape
        h=z.new_zeros(B,64) if state is None else state[17]
        count=event.long().cumsum(1)
        width=int(count[:,-1].max())
        if not width:return h[:,None].expand(B,T,64),h
        loc=torch.where(event,torch.arange(T,device=z.device)[None],T).sort(1).values[:,:width].clamp_max(T-1)
        ids=ident.gather(1,loc)
        # Tie observed lexical identities to the existing learned word-head
        # geometry. Recognition and prediction share the same word basis.
        inp=self.lexical185_input(F.embedding(ids,self.wordhead.weight)).tanh()
        out,_=self.lexical185_gru(inp,h[None])
        held=torch.cat((h[:,None],out),1).gather(1,count[...,None].expand(B,T,64))
        return held,held[:,-1]
    def core(self,x,state=None,remote=True):
        z,st,r,lp,base=super(Transport,self).core(x,None if state is None else state[:13],remote)
        B,T=x.shape
        if state is None:
            q0=z.new_zeros(B,self.trie175.n,dtype=torch.float64)
            e0=z.new_zeros(B,dtype=torch.float64)
            prev=z.new_full((B,256),-math.log(256),dtype=torch.float64)
            node=torch.zeros(B,dtype=torch.long,device=x.device)
        else:q0,e0,prev,node=state[13:17]
        # Current trie node depends only on observed prefix bytes.
        nodes=self.trie175.walk(x,node)
        oldnode=torch.cat((node[:,None],nodes[:,:-1]),1)
        prior=torch.cat((torch.full_like(x[:,:1],256) if state is None else state[0],x[:,:-1]),1)
        event=self.letters[prior]&~self.letters[x]
        ident=self.terminal185[oldnode]
        held,hidden=self.lexical_state(ident,event,z,state)
        if self.mode185=='wrong':held=held.roll(1,0)
        elif self.mode185=='zero':held=torch.zeros_like(held)
        if self.mode185!='disabled':
            signal=self.lexical185_out(held)
            z=z+signal*self.lexical185_gate(torch.cat((z,signal),-1)).sigmoid()
            base=self.byte(z)
        boundary=~self.letters[x]
        ix=torch.arange(1,T+1,device=x.device)[None].expand(B,T)
        last=torch.where(boundary,ix,0).cummax(1).values
        # One distribution per observed delimiter, not per byte.
        bz=z[boundary]
        q=self.wordhead(bz).double().softmax(-1)[:,1:]*self.gate175(bz).double().sigmoid()
        if self.mode175=='shuffled':q=q.roll(137,-1)
        table=torch.cat((q0,q),0)
        lut=torch.zeros_like(x)
        lut[boundary]=torch.arange(B,B+len(q),device=x.device)
        row=torch.cat((torch.arange(B,device=x.device)[:,None],lut),1).gather(1,last)
        cumulative=F.pad(table.cumsum(-1),(1,0))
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
        logb=(1-table.sum(-1)).clamp_min(1e-15).log()[row]+evidence
        weight=torch.sigmoid(prefix.clamp_min(1e-300).log()-logb)
        weight=torch.where(prefix>0,weight,0.)
        cond=mass/prefix.clamp_min(1e-300)[...,None]
        wordlaw=torch.zeros_like(native)
        wordlaw[...,self.letters175]=cond[...,:52]
        wordlaw[...,self.other175]=cond[...,52:]*native[...,self.other175].softmax(-1)
        law=((1-weight[...,None])*native.exp()+weight[...,None]*wordlaw).clamp_min(1e-300).log().to(base.dtype)
        if self.mode175=='disabled':law=base
        return z,(*st,table[row[:,-1]],evidence[:,-1],native[:,-1],nodes[:,-1],hidden),r,lp,law

def recover(c,lex,enabled,trie):
    if not enabled:return recover180(c,lex,True,trie)
    m=LexicalField(len(lex.words),trie)
    missing=m.load_state_dict(c['state'],strict=False)
    assert not missing.unexpected_keys and missing.missing_keys and all('185' in k for k in missing.missing_keys)
    tags=('157','158','161','170','175','185')
    groups=[[p for n,p in m.named_parameters() if not any(t in n for t in tags)]]
    groups.extend([[p for n,p in m.named_parameters() if t in n] for t in tags])
    assert sum(map(len,groups))==len(list(m.parameters()))
    opt=torch.optim.AdamW(groups[0],lr=.0002)
    for g in groups[1:3]:opt.add_param_group(dict(params=g,lr=.0002))
    opts=[opt,torch.optim.AdamW(groups[3],lr=.0004),torch.optim.AdamW(groups[4],lr=.0005),torch.optim.AdamW(groups[5],lr=.001)]
    assert len(opts)==len(c['optimizers'])
    for o,s in zip(opts,c['optimizers']):o.load_state_dict(copy.deepcopy(s))
    assert steps(opts)==c['optimizer_steps']
    opts.append(torch.optim.AdamW(groups[6],lr=.001))
    return m,opts

@torch.no_grad()
def field_test(m,parent,lex):
    # Real observed completed word identity, including unknown spelling.
    word=next(w for w in lex.words if len(w)>=4)
    x=torch.tensor([list(b' '+word+b' zzzzzzzzzz '+word+b' ')])
    p=m(x);assert torch.equal(p,parent(x))
    st=None;parts=[]
    for v in x.split(3,1):
        _,st,_,_,law=m.core(v,st);parts.append(law)
    torch.testing.assert_close(p,torch.cat(parts,1),rtol=3e-4,atol=7e-5)
    assert st[17].abs().max()>0
    assert m.terminal185[m.trie175.walk(torch.tensor([list(b' '+word)]),torch.zeros(1,dtype=torch.long))[0,-1]]==lex.ids[word]
    # Excite the zero-initialized output to ensure causal parity is tested
    # on a nontrivial lexical field, then restore exact parent inheritance.
    w=m.lexical185_out.weight
    w.normal_(0,.01)
    try:parity(m)
    finally:w.zero_()
    assert torch.equal(m(x),parent(x))
    print('RAW185_FIELD_TEST '+json.dumps(dict(exact_initial=True,observed_word_identity=True,hidden_nonzero=True,excited_causal_parity=True)),flush=True)

@torch.no_grad()
def field_ablation(net,rows):
    rr=[(r['context'],r['target'],r['book'],'fresh') for r in rows]
    result={}
    for mode in ('correct','wrong','zero','disabled'):
        net.mode185=mode
        result[mode]=dict(metrics=score(net,rr)['overall'])
        if mode!='wrong':result[mode].update(cert=audit(net,rows),event_ce=word_ce(net,rows))
    net.mode185='correct'
    print('RAW185_FIELD_ABLATION '+json.dumps(result),flush=True)
    return result

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=512);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(18500);rng=np.random.default_rng(18501)
    self_test();cycle_test();sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw180Diagnostic'
    assert ck['native180']['selected']=='word_cycle'
    cycle=ck['native180']['variants']['word_cycle']
    nc=ck['native158'];rc=ck['ring162']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    trie=Trie(lex.words)
    parent=Transport(len(lex.words),trie).eval().requires_grad_(False)
    parent.load_state_dict(cycle['state'])
    arms=[recover(cycle,lex,False,trie),recover(cycle,lex,True,trie)]
    assert not pointers(arms[0][1])&pointers(arms[1][1])
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():
        assert torch.equal(arms[0][0](x),parent(x))
        assert torch.equal(arms[1][0](x),parent(x))
    parity(arms[1][0]);field_test(arms[1][0],parent,lex)
    source=[c for c in more if len(c)>2305];assert source
    trace=[];tokens=0;t0=time.perf_counter();teacher_neg=roll_neg=word_neg=0
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,6,768 if i%4==0 else 512)
        replay=None;events=[]
        if i%8==0:
            prompt=x[:4,:128]
            replay=torch.cat((prompt,rollout(parent,prompt,96)),1)
            events=cycle_events(replay,128)
            word_neg+=len(events)
        stats=[]
        for j,(m,opts) in enumerate(arms):
            loss,z,law,r=objective(m,x,y,w,lex)
            gold=future_labels(x,y,lex);mask=gold>=0;n=int(mask.sum())
            future=F.cross_entropy(m.wordhead(m.future170(z[mask])),gold[mask])
            loss=loss+.12*future
            r.update(future_ce=float(future.detach()),future_events=n)
            if True:
                mask=negative_mask(x,y)
                ul,n=unlikelihood(law,mask)
                loss=loss+.15*ul;teacher_neg+=n
                r.update(teacher_cycle=float(ul.detach()),teacher_neg=n)
                if i%16==0:
                    prompt=x[:4,:128]
                    generated=rollout(m,prompt,48)
                    seq=torch.cat((prompt,generated),1)
                    # Only self-generated repetitions after prompt count.
                    # The last logit predicts a future byte; it is also
                    # a valid excessive-cycle completion candidate.
                    neg=negative_mask(generated)
                    p=m(seq)[:,128:]
                    u,n=unlikelihood(p,neg)
                    loss=loss+.12*u;roll_neg+=n
                    r.update(rollout_cycle=float(u.detach()),rollout_neg=n)
            if replay is not None and events:
                wu=word_cycle_loss(m(replay),events)
                loss=loss+.6*wu
                r.update(word_cycle=float(wu.detach()),word_neg=len(events))
            for o in opts:o.zero_grad()
            assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            for o in opts:o.step()
            stats.append(r)
        tokens+=y.numel()
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            with torch.no_grad():
                for (m,o),r in zip(arms,stats):r['cal']=score(m,cal[:12])['overall']
            rec=dict(step=i+1,tokens_each=tokens,control=stats[0],lexical_field=stats[1],
                teacher_neg=teacher_neg,rollout_neg=roll_neg,combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW185_TRACE '+json.dumps(rec),flush=True)
    expected=[s+a.steps for s in cycle['optimizer_steps']]
    assert teacher_neg>0 and roll_neg>0 and word_neg>0
    for j,(m,opts) in enumerate(arms):
        assert steps(opts)==expected+([a.steps] if j else [])
        m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    # Preserve the trained state before expensive independent audits.
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(ck,architecture='Raw185PreAudit',parent_sha256=sha,
        variants={name:dict(state=m.state_dict(),optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','lexical_field'),arms)}),a.out.with_name('raw185-preaudit.pt'))
    # Calibration only: compare both arms with frozen starting model.
    cv={};fr=fresh(a.books,dm,rows);cr=calibration_words(cal)
    variants=[('raw180_word_cycle',parent),('control',arms[0][0]),('lexical_field',arms[1][0])]
    for name,m in variants:
        cv[name]=dict(metrics=score(m,cal)['overall'],generation=gen_panel(m,cal),cert=audit(m,cr),event_ce=word_ce(m,cr))
    ref=cv['control'];new=cv['lexical_field'];base=cv['raw180_word_cycle']
    selected='lexical_field' if (new['metrics']['bpb']<=ref['metrics']['bpb']-.005 and
        new['event_ce']<ref['event_ce']-.02 and new['cert']['top1']>=ref['cert']['top1'] and
        new['generation']['repetition']<=base['generation']['repetition']+.015) else 'raw180_word_cycle'
    print('RAW185_SELECT '+json.dumps(dict(selected=selected,cal={k:dict(bpb=v['metrics']['bpb'],
        repetition=v['generation']['repetition'],cert=v['cert'],event_ce=v['event_ce']) for k,v in cv.items()})),flush=True)
    results={}
    for name,m in variants:
        print('RAW185_MODEL '+name,flush=True)
        fixed=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        gen=gen_panel(m,[(r['context'],r['target'],r['book'],'dev') for r in rows],48)
        # Preserve retrieval ability as an independent regression gate.
        oracle=oracle_panel(m,a.books,dm,lex)
        ce=word_ce(m,fr)
        for v in oracle.values():
            v['base_first_byte_top1']=v.pop('first_byte_top1');v['base_first_byte_bpb']=v.pop('first_byte_bpb')
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,generation=gen,oracle=oracle,event_ce=ce)
        print('RAW185_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte,
            generation_repetition=gen['repetition'],event_ce=ce,retrieval={k:v for k,v in oracle['native'].items() if not k.startswith('base_first_byte')})),flush=True)
        for v in gen['records'][:4]:print('RAW185_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    assert digest(a.parent)==sha
    ablation=transport_ablation(arms[1][0],fr)
    lexical=field_ablation(arms[1][0],fr)
    future_panel={name:future_eval(m,rows,lex) for name,m in variants}
    print('RAW185_FUTURE '+json.dumps(future_panel),flush=True)
    payload=dict(ck,architecture='Raw185Diagnostic',parent_sha256=sha,promotion=False,
        native185=dict(selected=selected,variants={name:dict(state=m.state_dict(),
            optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','lexical_field'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,future_panel=future_panel,ablation=ablation,lexical_ablation=lexical,word_neg=word_neg,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        optimizer_steps=[expected,expected+[a.steps]],promotion=False),indent=2,allow_nan=False))
    print('RAW185_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,tokens_each=tokens,
        teacher_neg=teacher_neg,rollout_neg=roll_neg,word_neg=word_neg,optimizer_steps=[expected,expected+[a.steps]],promotion=False)),flush=True)
if __name__=='__main__':main()
