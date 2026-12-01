"""Raw171: native causal latent-segment probability law.
Matched control from selected Raw170, preserve all five optimizer groups.
16 latent modes, 16 spelling positions, 53-category normalized emissions
(ASCII letters plus nonletter escape). Bayesian posterior updates from
observed bytes only. No vocabulary strings or external dictionary used
at inference. Nonletters retain the native conditional nonletter law.
"""
import argparse,copy,json,math,time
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
from audit158 import word_batch
from audit161 import N,labels
from audit162 import targets,oracle_panel
from audit166 import steps,pointers,self_test,negative_mask,unlikelihood
from audit170 import Horizon,future_labels,future_eval
from train126 import score
from train115 import digest

K171=16
P171=16

class Segment(Horizon):
    def __init__(self,nwords,latent):
        super().__init__(nwords,False)
        self.latent171=latent
        self.mode171='correct'
        if latent:
            self.prior171=nn.Linear(D,K171)
            self.emission171=nn.Parameter(torch.zeros(P171,K171,53))
            letters=self.letters[:256].nonzero().flatten()
            other=(~self.letters[:256]).nonzero().flatten()
            assert len(letters)==52
            cat=torch.full((256,),52,dtype=torch.long)
            cat[letters]=torch.arange(52)
            # Derived constants: not checkpoint parameters.
            self.register_buffer('letter171',letters,persistent=False)
            self.register_buffer('other171',other,persistent=False)
            self.register_buffer('category171',cat,persistent=False)
    def core(self,x,state=None,remote=True):
        z,st,r,lp=super().features(x,None if state is None else state[:13],remote)
        base=self.byte(z)
        if not self.latent171:return z,st,r,lp,base
        B,T=x.shape
        if state is None:
            post=z.new_full((B,K171),-math.log(K171))
            previous=z.new_full((B,K171,53),-math.log(53))
            pos=torch.zeros(B,dtype=torch.long,device=x.device)
        else:
            post,previous,pos=state[13:]
        boundary=~self.letters[x]
        ix=torch.arange(1,T+1,device=x.device)[None].expand(B,T)
        last=torch.where(boundary,ix,0).cummax(1).values
        position=torch.where(last>0,ix-last,ix+pos[:,None])
        other=torch.logsumexp(base.index_select(-1,self.other171),-1,keepdim=True)
        cats=torch.cat((base.index_select(-1,self.letter171),other),-1)
        emit=self.emission171[position.clamp_max(P171-1)]
        comp=(cats[:,:,None,:]+emit).log_softmax(-1)
        # Observe x[t] using the distribution predicted by t-1.
        past=torch.cat((previous[:,None],comp[:,:-1]),1)
        obs=past.gather(-1,self.category171[x][...,None,None].expand(B,T,K171,1)).squeeze(-1)
        obs=obs.masked_fill(boundary[...,None],0.)
        # Double precision accumulation prevents long-prefix cancellation.
        sums=F.pad(obs.double().cumsum(1),(0,0,1,0))
        reset=sums.gather(1,last[...,None].expand(B,T,K171))
        evidence=(sums[:,1:]-reset).to(z.dtype)
        prior=self.prior171(z).log_softmax(-1)
        if self.mode171=='uniform':prior=torch.full_like(prior,-math.log(K171))
        held=torch.cat((post[:,None],prior),1).gather(1,last[...,None].expand(B,T,K171))
        posterior=(held+evidence).log_softmax(-1)
        weights=held.log_softmax(-1) if self.mode171=='no_filter' else posterior
        catlaw=torch.logsumexp(weights[...,None]+comp,2)
        law=catlaw.index_select(-1,self.category171)
        law=torch.where(self.letters[:256][None,None,:],law,law+base-other)
        if self.mode171=='disabled':law=base
        return z,(*st,posterior[:,-1],comp[:,-1],position[:,-1]),r,lp,law
    def encode(self,x,state=None,remote=True):
        z,st,_,_,_=self.core(x,state,remote)
        return z,st
    def forward(self,x,plen=None):
        return self.core(x)[-1]
    @torch.no_grad()
    def prefill(self,prompt):
        x=torch.tensor([list(prompt)],device=self.emb.weight.device)
        _,st,_,_,law=self.core(x)
        return st,None,law[0,-1].double().softmax(-1).cpu().numpy()
    @torch.no_grad()
    def advance(self,state,anchor,b):
        x=torch.tensor([[b]],device=self.emb.weight.device)
        _,st,_,_,law=self.core(x,state)
        return st,law[0,-1].double().softmax(-1).cpu().numpy()

def objective(net,x,y,w,lex):
    net.capture162=True
    z,_,r,lp,law=net.core(x)
    writes=net.writes162;net.writes162=None;net.capture162=False
    bc=F.cross_entropy(law.transpose(1,2),y)
    m=w>=0;wc=F.cross_entropy(net.wordhead(z[m]),w[m])
    pos,gold=labels(x,y,lex);active=gold>=0
    if active.any():
        addr=-torch.logsumexp(lp[active][:,:N].masked_fill(~pos[active],-1e9),-1).mean()
        retrieval=F.cross_entropy(net.wordhead(r[active]),gold[active])
    else:addr=lp.sum()*0.;retrieval=r.sum()*0.
    written,absent=targets(x,y,lex);wm=written>=0
    # Reconstruct completed words from the vector actually stored in memory.
    # Train every stored value rather than only rare successful retrievals.
    vr=net.signed161(net.read161(writes[wm]))
    value=F.cross_entropy(net.wordhead(vr),written[wm]) if wm.any() else writes.sum()*0.
    null=-lp[absent][:,-1].mean() if absent.any() else lp.sum()*0.
    loss=bc+.35*wc+.35*addr+.15*retrieval+.25*value+.04*null
    return loss,z,law,dict(byte=float(bc.detach()),word=float(wc.detach()),address=float(addr.detach()),
        retrieved=float(retrieval.detach()),stored_value=float(value.detach()),null=float(null.detach()),
        events=int(active.sum()),writes=int(wm.sum()))


def recover(c,lex,latent):
    net=Segment(len(lex.words),latent)
    r=net.load_state_dict(c['state'],strict=not latent)
    assert not r.unexpected_keys and all('171' in n for n in r.missing_keys)
    tags=('157','158','161','170','171')
    groups=[[p for n,p in net.named_parameters() if not any(t in n for t in tags)]]
    groups.extend([[p for n,p in net.named_parameters() if t in n] for t in tags[:(5 if latent else 4)]])
    assert sum(map(len,groups))==len(list(net.parameters()))
    opt=torch.optim.AdamW(groups[0],lr=.0002)
    for group in groups[1:3]:opt.add_param_group(dict(params=group,lr=.0002))
    opts=[opt,torch.optim.AdamW(groups[3],lr=.0004),torch.optim.AdamW(groups[4],lr=.0005)]
    for o,s in zip(opts,c['optimizers']):o.load_state_dict(copy.deepcopy(s))
    assert steps(opts)==c['optimizer_steps']
    for o,lr in zip(opts,(.0002,.0004,.0005)):
        for g in o.param_groups:g['lr']=lr
    if latent:opts.append(torch.optim.AdamW(groups[5],lr=.001))
    return net,opts

@torch.no_grad()
def mixed_test(net,parent):
    x=torch.tensor([list((b'The river rose. The river fell. '*12)[:300])]*3)
    torch.testing.assert_close(net(x).softmax(-1),parent(x).softmax(-1),rtol=3e-5,atol=2e-7)
    # Exercise nonzero emissions, including chunks inside long words.
    saved=net.emission171.clone()
    net.emission171.normal_(0,.15)
    try:
        law=net(x);st=None;parts=[]
        for block in x.split(17,1):
            _,st,_,_,p=net.core(block,st);parts.append(p)
        torch.testing.assert_close(law,torch.cat(parts,1),rtol=3e-4,atol=5e-5)
        torch.testing.assert_close(law.exp().sum(-1),torch.ones_like(law[...,0]),rtol=2e-5,atol=2e-6)
        other=x.clone();other[:,151:]=torch.randint(0,256,other[:,151:].shape)
        torch.testing.assert_close(law[:,:151],net(other)[:,:151],rtol=3e-4,atol=5e-5)
        parity(net)
    finally:net.emission171.copy_(saved)
    net.mode171='disabled'
    assert torch.equal(net(x),parent(x))
    net.mode171='correct'
    print('RAW171_PREFLIGHT '+json.dumps(dict(initial_probability_parity=True,disabled_exact=True,
        nonzero_emission_chunk=True,normalized=True,causal=True)),flush=True)

@torch.no_grad()
def event_check(net,source,lex,rng):
    from audit137 import target_mass
    histories,words=word_batch(source,rng,n=3)
    for h,w in zip(histories,words):
        raw=bytes(h.tolist());x=torch.tensor([list(raw+w)])
        logits=net(x)[0].double().log_softmax(-1);offset=len(raw)-1
        a=sum(float(logits[offset+i,b]) for i,b in enumerate(w))
        a+=float(torch.logsumexp(logits[offset+len(w),torch.as_tensor(DELIMS)],0))
        b=math.log(max(target_mass(net,raw,w),1e-300))
        np.testing.assert_allclose(a,b,rtol=2e-5,atol=5e-5)
    print('RAW171_EVENT_PARITY '+json.dumps(dict(events=len(words),exact_word_event=True)),flush=True)

@torch.no_grad()
def rollout(net,prompt,length):
    _,st,_,_,law=net.core(prompt)
    q=law[:,-1];out=[]
    for _ in range(length):
        b=q.argmax(-1)[:,None];out.append(b)
        _,st,_,_,law=net.core(b,st);q=law[:,-1]
    return torch.cat(out,1)

@torch.no_grad()
def gen_panel(net,rows,limit=24):
    results=[]
    for i in range(0,min(limit,len(rows)),4):
        rr=rows[i:i+4]
        x=torch.tensor([list(v[0][-256:]) for v in rr])
        g=rollout(net,x,96)
        for v,r in zip(g.tolist(),rr):
            raw=bytes(v);grams=[raw[j:j+4] for j in range(len(raw)-3)]
            results.append(dict(book=r[2],text=raw.decode(errors='replace'),
                repetition=1-len(set(grams))/len(grams)))
    return dict(n=len(results),repetition=float(np.mean([v['repetition'] for v in results])),records=results)


@torch.no_grad()
def depth_ablation(net,rows):
    rr=[(r['context'],r['target'],r['book'],'fresh') for r in rows]
    out={}
    for mode in ('correct','uniform','no_filter','disabled'):
        net.mode171=mode;out[mode]=score(net,rr)['overall']
    net.mode171='correct'
    print('RAW171_ABLATION '+json.dumps(out),flush=True)
    return out

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=512);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(17100);rng=np.random.default_rng(17101)
    self_test();sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw170Diagnostic'
    assert ck['native170']['selected']=='control'
    cycle=ck['native170']['variants']['control']
    nc=ck['native158'];rc=ck['ring162']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    parent=Segment(len(lex.words),False).eval().requires_grad_(False)
    parent.load_state_dict(cycle['state'])
    arms=[recover(cycle,lex,False),recover(cycle,lex,True)]
    assert not pointers(arms[0][1])&pointers(arms[1][1])
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():
        assert torch.equal(arms[0][0](x),parent(x))
        torch.testing.assert_close(arms[1][0](x).softmax(-1),parent(x).softmax(-1),rtol=3e-5,atol=2e-7)
    parity(arms[1][0]); mixed_test(arms[1][0],parent)
    source=[c for c in more if len(c)>2305];assert source
    trace=[];tokens=0;t0=time.perf_counter();teacher_neg=roll_neg=0
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,6,768 if i%4==0 else 512)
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
            rec=dict(step=i+1,tokens_each=tokens,control=stats[0],latent=stats[1],
                teacher_neg=teacher_neg,rollout_neg=roll_neg,combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW171_TRACE '+json.dumps(rec),flush=True)
    expected=[s+a.steps for s in cycle['optimizer_steps']]
    assert teacher_neg>0 and roll_neg>0
    for j,(m,opts) in enumerate(arms):
        assert steps(opts)==expected+([a.steps] if j else [])
        m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    # Preserve the trained state before expensive independent audits.
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(ck,architecture='Raw171PreAudit',parent_sha256=sha,
        variants={name:dict(state=m.state_dict(),optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','latent'),arms)}),a.out.with_name('raw171-preaudit.pt'))
    # Calibration only: compare both arms with frozen starting model.
    cv={};fr=fresh(a.books,dm,rows)
    variants=[('raw170_control',parent),('control',arms[0][0]),('latent',arms[1][0])]
    for name,m in variants:
        cv[name]=dict(metrics=score(m,cal)['overall'],generation=gen_panel(m,cal))
    ref=cv['control'];new=cv['latent'];base=cv['raw170_control']
    selected='latent' if (new['metrics']['bpb']<ref['metrics']['bpb']-.002 and
        new['generation']['repetition']<=ref['generation']['repetition']+.015) else 'control'
    if (cv[selected]['metrics']['bpb']>base['metrics']['bpb']+.005 or
        cv[selected]['generation']['repetition']>base['generation']['repetition']+.015):selected='raw170_control'
    print('RAW171_SELECT '+json.dumps(dict(selected=selected,cal={k:dict(bpb=v['metrics']['bpb'],
        repetition=v['generation']['repetition']) for k,v in cv.items()})),flush=True)
    results={}
    for name,m in variants:
        print('RAW171_MODEL '+name,flush=True)
        fixed=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        gen=gen_panel(m,[(r['context'],r['target'],r['book'],'dev') for r in rows],48)
        # Preserve retrieval ability as an independent regression gate.
        oracle=oracle_panel(m,a.books,dm,lex)
        for v in oracle.values():
            v['base_first_byte_top1']=v.pop('first_byte_top1');v['base_first_byte_bpb']=v.pop('first_byte_bpb')
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,generation=gen,oracle=oracle)
        print('RAW171_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte,
            generation_repetition=gen['repetition'],retrieval={k:v for k,v in oracle['native'].items() if not k.startswith('base_first_byte')})),flush=True)
        for v in gen['records'][:4]:print('RAW171_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    assert digest(a.parent)==sha
    ablation=depth_ablation(arms[1][0],fr)
    future_panel={name:future_eval(m,rows,lex) for name,m in variants}
    print('RAW171_FUTURE '+json.dumps(future_panel),flush=True)
    payload=dict(ck,architecture='Raw171Diagnostic',parent_sha256=sha,promotion=False,
        native171=dict(selected=selected,variants={name:dict(state=m.state_dict(),
            optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','latent'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,ablation=ablation,future_panel=future_panel,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        optimizer_steps=[expected,expected+[a.steps]],promotion=False),indent=2,allow_nan=False))
    print('RAW171_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,tokens_each=tokens,
        teacher_neg=teacher_neg,rollout_neg=roll_neg,optimizer_steps=[expected,expected+[a.steps]],promotion=False)),flush=True)
if __name__=='__main__':main()
