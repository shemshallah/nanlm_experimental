"""Raw169: second-level signed multiscale recurrence.
Explicit experimental continuation from Raw166 cycle (not promoted).
Compare equally trained shallow and deep models, both using cycle loss.
No new vocabulary, lookup table or inference-time penalty.
"""
import argparse,copy,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from audit128 import fixtures,run
from audit129 import corpus
from audit133 import Lexicon
from audit135 import expanded
from audit153 import fresh
from audit156 import D,Clock,Signed,sample,word_panel,audit
from audit157 import parity
from audit158 import event_check
from audit162 import SupervisedRing,objective,oracle_panel
from audit166 import steps,pointers,self_test,negative_mask,unlikelihood,rollout,gen_panel
from train126 import score
from train115 import digest

class Deep(SupervisedRing):
    def __init__(self,nwords):
        super().__init__(nwords)
        self.input169=nn.Linear(2*D,D)
        self.fast169=Clock(D,[2.,8.,32.,128.])
        self.slow_input169=nn.Linear(3*D,D)
        self.slow169=Clock(D,[1.,4.,16.,64.])
        self.expand169=nn.Linear(4*D,4*D)
        self.contract169=nn.Linear(2*D,D)
        self.signed169=Signed(D)
        self.out169=nn.Linear(D,D,bias=False)
        nn.init.zeros_(self.out169.weight)
        self.enabled169=True
        self.mode169='correct'
    def features(self,x,state=None,remote=True):
        z,st,r,lp=super().features(x,None if state is None else state[:13],remote)
        if state is None:
            prev=torch.full((len(x),1),256,dtype=torch.long,device=x.device)
            fast=slow=z.new_zeros(len(x),D)
        else:
            prev=state[0];fast,slow=state[13:]
        prior=torch.cat((prev,x[:,:-1]),1)
        event=(self.letters[prior]&~self.letters[x])[...,None].to(z.dtype)
        u=self.input169(torch.cat((z,r),-1)).tanh()
        f,fast=self.fast169(u,torch.ones_like(event),fast)
        v=self.slow_input169(torch.cat((z,f,r),-1)).tanh()
        s,slow=self.slow169(v,event,slow)
        if self.mode169=='wrong':s=s.roll(1,0);f=f.roll(1,0)
        elif self.mode169=='zero':s=torch.zeros_like(s);f=torch.zeros_like(f)
        a,b=self.expand169(torch.cat((z,f,s,f*s),-1)).chunk(2,-1)
        update=self.signed169(self.contract169(F.silu(a)*b))
        if self.enabled169:z=z+self.out169(update)
        return z,(*st,fast,slow),r,lp

def recover(c,lex,deep):
    net=(Deep if deep else SupervisedRing)(len(lex.words))
    r=net.load_state_dict(c['state'],strict=not deep)
    assert not r.unexpected_keys and all('169' in n for n in r.missing_keys)
    tags=('157','158','161','169')
    groups=[[p for n,p in net.named_parameters() if not any(t in n for t in tags)]]
    groups.extend([[p for n,p in net.named_parameters() if t in n] for t in tags[:(4 if deep else 3)]])
    assert sum(map(len,groups))==len(list(net.parameters()))
    opt=torch.optim.AdamW(groups[0],lr=.0002)
    for g in groups[1:3]:opt.add_param_group(dict(params=g,lr=.0002))
    opt.load_state_dict(copy.deepcopy(c['optimizers'][0]))
    ring=torch.optim.AdamW(groups[3],lr=.0004)
    ring.load_state_dict(copy.deepcopy(c['optimizers'][1]))
    for g in opt.param_groups:g['lr']=.0002
    ring.param_groups[0]['lr']=.0004
    opts=[opt,ring]
    assert steps(opts)==c['optimizer_steps']
    if deep:opts.append(torch.optim.AdamW(groups[4],lr=.001,weight_decay=.01))
    return net,opts

@torch.no_grad()
def mixed_test(net,parent):
    x=torch.tensor([list((b'The river rose. The river fell. '*12)[:300])]*3)
    assert torch.equal(net(x),parent(x))
    z,st=net.encode(x);s=None;parts=[]
    for v in x.split(17,1):
        a,s=net.encode(v,s);parts.append(a)
    torch.testing.assert_close(z,torch.cat(parts,1),rtol=3e-4,atol=5e-5)
    for a,b in zip(st,s):torch.testing.assert_close(a,b,rtol=3e-4,atol=5e-5)
    print('RAW169_PREFLIGHT '+json.dumps(dict(initial_exact=True,mixed_chunk=True,
        parameters=sum(p.numel() for p in net.parameters()),added_parameters=sum(p.numel() for n,p in net.named_parameters() if '169' in n))),flush=True)

@torch.no_grad()
def depth_ablation(net,rows):
    rr=[(r['context'],r['target'],r['book'],'fresh') for r in rows]
    out={}
    for mode in ('correct','wrong','zero','disabled'):
        net.enabled169=mode!='disabled';net.mode169=mode if mode!='disabled' else 'correct'
        out[mode]=score(net,rr)['overall']
    net.mode169='correct';net.enabled169=True
    print('RAW169_ABLATION '+json.dumps(out),flush=True)
    return out

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(16900);rng=np.random.default_rng(16901)
    self_test();sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw166Diagnostic'
    cycle=ck['native166']['variants']['cycle']
    nc=ck['native158'];rc=ck['ring162']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    parent=SupervisedRing(len(lex.words)).eval().requires_grad_(False)
    parent.load_state_dict(cycle['state'])
    arms=[recover(cycle,lex,False),recover(cycle,lex,True)]
    assert not pointers(arms[0][1])&pointers(arms[1][1])
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():assert all(torch.equal(m(x),parent(x)) for m,o in arms)
    parity(arms[1][0]); mixed_test(arms[1][0],parent)
    source=[c for c in more if len(c)>2305];assert source
    trace=[];tokens=0;t0=time.perf_counter();teacher_neg=roll_neg=0
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,6,768 if i%4==0 else 512)
        stats=[]
        for j,(m,opts) in enumerate(arms):
            loss,r=objective(m,x,y,w,lex)
            if True:
                mask=negative_mask(x,y)
                ul,n=unlikelihood(m(x),mask)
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
            rec=dict(step=i+1,tokens_each=tokens,control=stats[0],deep=stats[1],
                teacher_neg=teacher_neg,rollout_neg=roll_neg,combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW169_TRACE '+json.dumps(rec),flush=True)
    expected=[s+a.steps for s in cycle['optimizer_steps']]
    assert teacher_neg>0 and roll_neg>0
    for j,(m,opts) in enumerate(arms):
        assert steps(opts)==expected+([a.steps] if j else [])
        m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    # Calibration only: compare both arms with frozen starting model.
    cv={};fr=fresh(a.books,dm,rows)
    variants=[('raw166_cycle',parent),('control',arms[0][0]),('deep',arms[1][0])]
    for name,m in variants:
        cv[name]=dict(metrics=score(m,cal)['overall'],generation=gen_panel(m,cal))
    ref=cv['control'];new=cv['deep'];base=cv['raw166_cycle']
    selected='deep' if (new['metrics']['bpb']<ref['metrics']['bpb']-.002 and
        new['generation']['repetition']<=ref['generation']['repetition']+.015) else 'control'
    if (cv[selected]['metrics']['bpb']>base['metrics']['bpb']+.005 or
        cv[selected]['generation']['repetition']>base['generation']['repetition']+.015):selected='raw166_cycle'
    print('RAW169_SELECT '+json.dumps(dict(selected=selected,cal={k:dict(bpb=v['metrics']['bpb'],
        repetition=v['generation']['repetition']) for k,v in cv.items()})),flush=True)
    results={}
    for name,m in variants:
        print('RAW169_MODEL '+name,flush=True)
        fixed=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        gen=gen_panel(m,[(r['context'],r['target'],r['book'],'dev') for r in rows],48)
        # Preserve retrieval ability as an independent regression gate.
        oracle=oracle_panel(m,a.books,dm,lex)
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,generation=gen,oracle=oracle)
        print('RAW169_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte,
            generation_repetition=gen['repetition'],retrieval=oracle['native'])),flush=True)
        for v in gen['records'][:4]:print('RAW169_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    assert digest(a.parent)==sha
    ablation=depth_ablation(arms[1][0],fr)
    payload=dict(ck,architecture='Raw169Diagnostic',parent_sha256=sha,promotion=False,
        native169=dict(selected=selected,variants={name:dict(state=m.state_dict(),
            optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','deep'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,ablation=ablation,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        optimizer_steps=[expected,expected+[a.steps]],promotion=False),indent=2,allow_nan=False))
    print('RAW169_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,tokens_each=tokens,
        teacher_neg=teacher_neg,rollout_neg=roll_neg,optimizer_steps=[expected,expected+[a.steps]],promotion=False)),flush=True)
if __name__=='__main__':main()
