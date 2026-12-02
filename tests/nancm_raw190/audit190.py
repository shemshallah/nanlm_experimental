"""Raw190: shared-vocabulary mixture of context-dependent lexical hypotheses, direct mixed-prior supervision. Matched continuation from experimental Raw189 spelling branch; native escape and memory objectives retained."""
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

from audit180 import recover as recover180,cycle_events,word_cycle_loss,cycle_test
from audit146 import TEST_SHA
from audit176 import H,T,book_panel,external_panel,targets,swap_indices
from audit188 import summarize
from audit189 import spelling_events,native_spelling,spelling_test,cal_spelling


class HypothesisTransport(Transport):
    def __init__(self,nwords,trie):
        super().__init__(nwords,trie)
        self.mode190='correct'
        self.router190=nn.Linear(D,3)
        self.projections190=nn.ModuleList([nn.Sequential(nn.Linear(D,32),nn.Tanh(),nn.Linear(32,D,bias=False)) for _ in range(2)])
        for p in self.projections190:nn.init.zeros_(p[-1].weight)
    def prior190(self,z):
        p0=self.wordhead(z).double().softmax(-1)
        if self.mode190=='disabled':return p0
        weights=self.router190(z).double().softmax(-1)
        if self.mode190=='uniform':weights=torch.full_like(weights,1./3.)
        p=p0*weights[...,0:1]
        for i,m in enumerate(self.projections190,1):
            v=self.wordhead(z+m(z)).double().softmax(-1)
            if self.mode190=='shuffled':v=torch.cat((v[...,:1],v[...,1:].roll(137,-1)),-1)
            p=p+weights[...,i:i+1]*v
        return p
    def core(self,x,state=None,remote=True):
        z,st,r,lp,base=super(Transport,self).core(x,None if state is None else state[:13],remote)
        B,T=x.shape
        if state is None:
            q0=z.new_zeros(B,self.trie175.n,dtype=torch.float64)
            e0=z.new_zeros(B,dtype=torch.float64)
            prev=z.new_full((B,256),-math.log(256),dtype=torch.float64)
            node=torch.zeros(B,dtype=torch.long,device=x.device)
        else:q0,e0,prev,node=state[13:]
        boundary=~self.letters[x]
        ix=torch.arange(1,T+1,device=x.device)[None].expand(B,T)
        last=torch.where(boundary,ix,0).cummax(1).values
        # One distribution per observed delimiter, not per byte.
        bz=z[boundary]
        q=self.prior190(bz)[:,1:]*self.gate175(bz).double().sigmoid()
        if self.mode175=='shuffled':q=q.roll(137,-1)
        table=torch.cat((q0,q),0)
        lut=torch.zeros_like(x)
        lut[boundary]=torch.arange(B,B+len(q),device=x.device)
        row=torch.cat((torch.arange(B,device=x.device)[:,None],lut),1).gather(1,last)
        cumulative=F.pad(table.cumsum(-1),(1,0))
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
        logb=(1-table.sum(-1)).clamp_min(1e-15).log()[row]+evidence
        weight=torch.sigmoid(prefix.clamp_min(1e-300).log()-logb)
        weight=torch.where(prefix>0,weight,0.)
        cond=mass/prefix.clamp_min(1e-300)[...,None]
        wordlaw=torch.zeros_like(native)
        wordlaw[...,self.letters175]=cond[...,:52]
        wordlaw[...,self.other175]=cond[...,52:]*native[...,self.other175].softmax(-1)
        law=((1-weight[...,None])*native.exp()+weight[...,None]*wordlaw).clamp_min(1e-300).log().to(base.dtype)
        if self.mode175=='disabled':law=base
        return z,(*st,table[row[:,-1]],evidence[:,-1],native[:,-1],nodes[:,-1]),r,lp,law

def recover190(c,lex,trie):
    m=HypothesisTransport(len(lex.words),trie)
    missing=m.load_state_dict(c['state'],strict=False)
    assert not missing.unexpected_keys and missing.missing_keys and all('190' in k for k in missing.missing_keys)
    tags=('157','158','161','170','175','190')
    groups=[[p for n,p in m.named_parameters() if not any(t in n for t in tags)]]
    groups.extend([[p for n,p in m.named_parameters() if t in n] for t in tags])
    assert sum(map(len,groups))==len(list(m.parameters()))
    opt=torch.optim.AdamW(groups[0],lr=.0002)
    for g in groups[1:3]:opt.add_param_group(dict(params=g,lr=.0002))
    opts=[opt,torch.optim.AdamW(groups[3],lr=.0004),torch.optim.AdamW(groups[4],lr=.0005),
          torch.optim.AdamW(groups[5],lr=.001)]
    assert len(opts)==len(c['optimizers'])
    for o,s in zip(opts,c['optimizers']):o.load_state_dict(copy.deepcopy(s))
    assert steps(opts)==c['optimizer_steps']
    opts.append(torch.optim.AdamW(groups[6],lr=.001))
    return m,opts

@torch.no_grad()
def hypothesis_test(m,parent,lex):
    x=torch.tensor([list((b'The river rose. Xylophonic zzzword. '+bytes([255,0,128]))*4)]*2)
    ref=parent(x)
    m.mode190='disabled';assert torch.equal(m(x),ref)
    m.mode190='correct';torch.testing.assert_close(m(x),ref,rtol=2e-5,atol=5e-6)
    for p in m.projections190:p[-1].weight.normal_(0,.01)
    try:
        parity(m)
        law=m(x);st=None;parts=[]
        for b in x.split(7,1):
            _,st,_,_,p=m.core(b,st);parts.append(p)
        torch.testing.assert_close(law,torch.cat(parts,1),rtol=3e-4,atol=7e-5)
        torch.testing.assert_close(law.double().exp().sum(-1),torch.ones_like(law[...,0],dtype=torch.float64),rtol=1e-5,atol=2e-6)
        assert (law-ref).abs().max()>1e-5
    finally:
        for p in m.projections190:p[-1].weight.zero_()
    print('RAW190_PARITY '+json.dumps(dict(disabled_exact=True,initial_equivalence=True,excited_causal=True,normalized=True,chunk=True)),flush=True)

@torch.no_grad()
def mixture_ablation(net,rows):
    rr=[(r['context'],r['target'],r['book'],'fresh') for r in rows]
    out={}
    for mode in ('correct','uniform','disabled','shuffled'):
        net.mode190=mode
        out[mode]=dict(metrics=score(net,rr)['overall'],cert=audit(net,rows),event_ce=word_ce(net,rows))
    net.mode190='correct'
    print('RAW190_MIXTURE_ABLATION '+json.dumps(out),flush=True)
    return out

@torch.no_grad()
def evaluate(net,rows,events,mode,transport):
    offset=H-256 if mode=='local256' else 0
    perm=swap_indices(rows)
    records=[]
    for i in range(0,len(rows),4):
        rr=rows[i:i+4];ee=events[i:i+4]
        raw=[r['raw'] for r in rr]
        if mode=='wrong_remote':
            raw=[rows[perm[i+j]]['raw'][:H-256]+v[H-256:] for j,v in enumerate(raw)]
        assert all(v[H-256:]==r['raw'][H-256:] for v,r in zip(raw,rr))
        x=torch.tensor([list(v[offset:-1]) for v in raw])
        z,_,_,_,law=net.core(x)
        law=law.double().log_softmax(-1)
        native=net.byte(z).double().log_softmax(-1)
        gold=torch.tensor([list(r['raw'][H:]) for r in rr])
        nll=-law[:,H-offset-1:].gather(-1,gold[...,None]).squeeze(-1)
        for j,(r,ev) in enumerate(zip(rr,ee)):
            wr=[]
            if ev:
                starts=[e['start']-offset-1 for e in ev]
                head=net.prior190(z[j,starts]) if hasattr(net,'prior190') else net.wordhead(z[j,starts]).double().softmax(-1)
                rank=head[:,1:].topk(5).indices+1
                alpha=net.gate175(z[j,starts]).double().sigmoid().flatten() if transport else torch.zeros(len(ev),dtype=torch.float64)
                escape=1-alpha*(1-head[:,0])
                for k,e in enumerate(ev):
                    s=starts[k];w=e['word'];n=len(w);ident=e['ident']
                    y=torch.tensor(list(w))
                    def mass(p):
                        first=p[j,s,w[0]]
                        suffix=p[j,s+1:s+n].gather(-1,y[1:,None]).sum() if n>1 else first*0
                        end=torch.logsumexp(p[j,s+n,torch.as_tensor(DELIMS)],0)
                        return first,suffix,end
                    first,suffix,end=mass(law)
                    actual=first+suffix+end
                    native_log=sum(mass(native))
                    lexmass=alpha[k]*head[k,ident] if ident else alpha[k]*0
                    escape_log=escape[k].log()+native_log
                    total=torch.logaddexp(lexmass.log(),escape_log)
                    # The integrated transport law must telescope to the
                    # exact prior word mass plus native escape event mass.
                    err=float((actual-total).abs())
                    assert err<2e-4,(mode,w,err,float(actual),float(total))
                    posterior=float((lexmass.log()-total).exp())
                    wr.append(dict(length=e['length'],occurrence=e['occurrence'],known=bool(ident),
                        nll=float(-actual),native_nll=float(-native_log),gain=float(actual-native_log),
                        first=float(-first),suffix=float(-suffix),end=float(-end),
                        gate=float(alpha[k]),escape=float(escape[k]),posterior=posterior,
                        head_nll=float(-head[k,ident].log()),head1=bool(ident and rank[k,0]==ident),
                        head5=bool(ident and (rank[k]==ident).any()),decomposition_error=err))
            records.append(dict(group=r['group'],offset=r['offset'],bits=float(nll[j].sum())/math.log(2),
                bytes=T,events=wr))
    return records

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=512);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(19000);rng=np.random.default_rng(19001)
    self_test();cycle_test();spelling_test();assert digest(a.wiki)==TEST_SHA;sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw189Diagnostic'
    assert ck['native189']['selected']=='raw180_word_cycle'
    cycle=ck['native189']['variants']['spelling']
    nc=ck['native158'];rc=ck['ring162']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    trie=Trie(lex.words)
    parent=Transport(len(lex.words),trie).eval().requires_grad_(False)
    parent.load_state_dict(cycle['state'])
    arms=[recover180(cycle,lex,True,trie),recover190(cycle,lex,trie)]
    assert not pointers(arms[0][1])&pointers(arms[1][1])
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():
        assert torch.equal(arms[0][0](x),parent(x))
        torch.testing.assert_close(arms[1][0](x),parent(x),rtol=2e-5,atol=5e-6)
    hypothesis_test(arms[1][0],parent,lex);parity(arms[1][0])
    source=[c for c in more if len(c)>2305];assert source
    trace=[];tokens=0;t0=time.perf_counter();teacher_neg=roll_neg=word_neg=oov_events=0
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,6,768 if i%4==0 else 512)
        replay=None;events=[]
        if i%8==0:
            prompt=x[:4,:128]
            replay=torch.cat((prompt,rollout(parent,prompt,96)),1)
            events=cycle_events(replay,128)
            word_neg+=len(events)
        spell=spelling_events(x,y,lex)
        oov_events+=len(spell)
        stats=[]
        for j,(m,opts) in enumerate(arms):
            loss,z,law,r=objective(m,x,y,w,lex)
            bc,oc=native_spelling(m.byte(z),y,spell)
            loss=loss+.2*bc+.25*oc
            if j:
                mask=w>=0
                base_ce=F.cross_entropy(m.wordhead(z[mask]),w[mask])
                mix=m.prior190(z[mask]);mix_ce=-mix.gather(1,w[mask][:,None]).clamp_min(1e-300).log().mean()
                # Replace only the inherited predictive word CE. Stored and retrieved
                # identities retain their existing shared word-head supervision.
                loss=loss+.35*(mix_ce-base_ce)
                r.update(mixture_ce=float(mix_ce.detach()),base_word_ce=float(base_ce.detach()))
            r.update(native_ce=float(bc.detach()),native_oov_ce=float(oc.detach()),oov_events=len(spell))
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
            rec=dict(step=i+1,tokens_each=tokens,control=stats[0],hypotheses=stats[1],
                teacher_neg=teacher_neg,rollout_neg=roll_neg,oov_events=oov_events,combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW190_TRACE '+json.dumps(rec),flush=True)
    expected=[s+a.steps for s in cycle['optimizer_steps']]
    assert teacher_neg>0 and roll_neg>0 and word_neg>0 and oov_events>0
    for j,(m,opts) in enumerate(arms):
        assert steps(opts)==expected+([a.steps] if j else [])
        m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    # Preserve the trained state before expensive independent audits.
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(ck,architecture='Raw190PreAudit',parent_sha256=sha,
        variants={name:dict(state=m.state_dict(),optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','hypotheses'),arms)}),a.out.with_name('raw190-preaudit.pt'))
    # Calibration only: compare both arms with frozen starting model.
    cv={};fr=fresh(a.books,dm,rows);cr=calibration_words(cal)
    variants=[('raw189_spelling',parent),('control',arms[0][0]),('hypotheses',arms[1][0])]
    for name,m in variants:
        cv[name]=dict(metrics=score(m,cal)['overall'],generation=gen_panel(m,cal),cert=audit(m,cr),event_ce=word_ce(m,cr),spelling=cal_spelling(m,cal,lex))
    ref=cv['control'];new=cv['hypotheses'];base=cv['raw189_spelling']
    selected='hypotheses' if (new['metrics']['bpb']<=ref['metrics']['bpb']-.005 and
        new['event_ce']<=min(ref['event_ce'],base['event_ce'])-.03 and
        new['cert']['top1']>=max(ref['cert']['top1'],base['cert']['top1']) and
        new['generation']['repetition']<=min(ref['generation']['repetition'],base['generation']['repetition'])+.015 and
        new['spelling']['unknown']['integrated_ce']<=ref['spelling']['unknown']['integrated_ce']+.05) else 'raw189_spelling'
    print('RAW190_SELECT '+json.dumps(dict(selected=selected,cal={k:dict(bpb=v['metrics']['bpb'],
        repetition=v['generation']['repetition'],cert=v['cert'],event_ce=v['event_ce'],spelling=v['spelling']) for k,v in cv.items()})),flush=True)
    results={}
    for name,m in variants:
        print('RAW190_MODEL '+name,flush=True)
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
        print('RAW190_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte,
            generation_repetition=gen['repetition'],event_ce=ce,retrieval={k:v for k,v in oracle['native'].items() if not k.startswith('base_first_byte')})),flush=True)
        for v in gen['records'][:4]:print('RAW190_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    broad={}
    for domain,rr in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        ev=targets(rr,lex);panel={}
        for name,m in variants:
            rec=evaluate(m,rr,ev,'correct',True);s=summarize(rec)
            panel[name]=dict(summary=s,records=rec)
            print('RAW190_BROAD '+json.dumps(dict(domain=domain,model=name,summary=s)),flush=True)
        broad[domain]=panel
    assert digest(a.parent)==sha
    ablation=transport_ablation(arms[1][0],fr)
    hyp=mixture_ablation(arms[1][0],fr)
    future_panel={name:future_eval(m,rows,lex) for name,m in variants}
    print('RAW190_FUTURE '+json.dumps(future_panel),flush=True)
    payload=dict(ck,architecture='Raw190Diagnostic',parent_sha256=sha,promotion=False,
        native190=dict(selected=selected,variants={name:dict(state=m.state_dict(),
            optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','hypotheses'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,future_panel=future_panel,ablation=ablation,mixture_ablation=hyp,broad=broad,word_neg=word_neg,oov_events=oov_events,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        optimizer_steps=[expected,expected+[a.steps]],promotion=False),indent=2,allow_nan=False))
    print('RAW190_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,tokens_each=tokens,
        teacher_neg=teacher_neg,rollout_neg=roll_neg,word_neg=word_neg,oov_events=oov_events,optimizer_steps=[expected,expected+[a.steps]],promotion=False)),flush=True)
if __name__=='__main__':main()
