"""Raw170: hierarchical completed-word recurrence and multi-horizon prediction.
Both arms resume the calibration-selected Raw169 shallow control, with
matched corpus, cycle losses and second-next-word auxiliary supervision.
Only the candidate carries an additional recurrent word-event state.
No oracle inputs, no lexical lookup or inference-time correction.
"""
import argparse,copy,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from audit128 import fixtures,run
from audit129 import corpus
from audit131 import WORD
from audit133 import Lexicon
from audit135 import expanded
from audit153 import fresh
from audit156 import D,Signed,sample,word_panel,audit
from audit157 import parity
from audit158 import event_check
from audit162 import SupervisedRing,objective,oracle_panel
from audit166 import steps,pointers,self_test,negative_mask,unlikelihood,rollout,gen_panel
from train126 import score
from train115 import digest

class Horizon(SupervisedRing):
    def __init__(self,nwords,hierarchical):
        super().__init__(nwords)
        self.hierarchical=hierarchical
        self.future170=nn.Sequential(nn.Linear(D,D),nn.GELU(),nn.LayerNorm(D))
        if hierarchical:
            self.input170=nn.Linear(2*D,D)
            self.gru170=nn.GRU(D,D,batch_first=True)
            self.signed170=Signed(D)
            self.gate170=nn.Linear(2*D,D)
            self.out170=nn.Linear(D,D,bias=False)
            nn.init.zeros_(self.out170.weight)
        self.enabled170=True
        self.mode170='correct'
    def features(self,x,state=None,remote=True):
        z,st,r,lp=super().features(x,None if state is None else state[:13],remote)
        if not self.hierarchical:return z,st,r,lp
        B,T=x.shape
        prior=torch.cat((torch.full_like(x[:,:1],256) if state is None else state[0],x[:,:-1]),1)
        h=z.new_zeros(B,D) if state is None else state[13]
        event=self.letters[prior]&~self.letters[x]
        count=event.long().cumsum(1)
        width=int(count[:,-1].max())
        if width:
            ix=torch.arange(T,device=x.device)[None].expand(B,T)
            loc=torch.where(event,ix,T).sort(1).values[:,:width].clamp_max(T-1)
            inp=self.input170(torch.cat((z,r),-1)).tanh()
            compact=inp.gather(1,loc[...,None].expand(B,width,D))
            out,_=self.gru170(compact,h[None])
            # Padded event outputs are never selected. Each byte reads only
            # events completed at or before its own position.
            allstates=torch.cat((h[:,None],out),1)
            held=allstates.gather(1,count[...,None].expand(B,T,D))
            final=held[:,-1]
        else:
            held=h[:,None].expand(B,T,D);final=h
        if self.mode170=='wrong':held=held.roll(1,0)
        elif self.mode170=='zero':held=torch.zeros_like(held)
        u=self.signed170(held)
        g=self.gate170(torch.cat((z,u),-1)).sigmoid()
        if self.enabled170:z=z+self.out170(u*g)
        return z,(*st,final),r,lp

def future_labels(x,y,lex):
    out=torch.full_like(x,-100)
    for i in range(len(x)):
        raw=bytes(x[i].tolist()+[int(y[i,-1])])
        words=list(WORD.finditer(raw))
        for a,b in zip(words,words[1:]):
            if a.start()>0 and b.end()<len(raw):
                out[i,a.start()-1]=lex.ids.get(b.group(),0)
    return out

def future_loss(net,x,y,lex):
    z,_=net.encode(x);gold=future_labels(x,y,lex);m=gold>=0
    assert m.any()
    logits=net.wordhead(net.future170(z[m]))
    return F.cross_entropy(logits,gold[m]),int(m.sum())

@torch.no_grad()
def future_eval(net,rows,lex):
    # Use the same held-out rows as the native word panel. Second-next-word
    # labels are never inputs to the recurrent state.
    total=known=top1=top5=0;ce=0.
    for i in range(0,len(rows),8):
        rr=rows[i:i+8];raw=[v['context']+v['target'] for v in rr]
        x=torch.tensor([list(v[:-1]) for v in raw])
        y=torch.tensor([list(v[1:]) for v in raw])
        gold=future_labels(x,y,lex)
        for j,v in enumerate(rr):gold[j,:len(v['context'])-1]=-100
        z,_=net.encode(x);m=gold>=0
        if not m.any():continue
        logits=net.wordhead(net.future170(z[m]));g=gold[m]
        rank=logits[:,1:].topk(5).indices+1
        total+=len(g);known+=int((g>0).sum())
        top1+=int((rank[:,0]==g).sum());top5+=int((rank==g[:,None]).any(-1).sum())
        ce+=float(F.cross_entropy(logits,g,reduction='sum'))
    return dict(n=total,known=known,top1=top1,top5=top5,ce=ce/max(1,total))

def recover(c,lex,deep):
    net=Horizon(len(lex.words),deep)
    r=net.load_state_dict(c['state'],strict=False)
    assert not r.unexpected_keys and all('170' in n for n in r.missing_keys)
    tags=('157','158','161','170')
    groups=[[p for n,p in net.named_parameters() if not any(t in n for t in tags)]]
    groups.extend([[p for n,p in net.named_parameters() if t in n] for t in tags])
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
    opts.append(torch.optim.AdamW(groups[4],lr=.001,weight_decay=.01))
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
    _,s=net.encode(torch.tensor([list(b'The ')]))
    _,t=net.encode(torch.tensor([list(b'river')]),s)
    assert torch.equal(s[-1],t[-1])
    print('RAW170_PREFLIGHT '+json.dumps(dict(initial_exact=True,mixed_chunk=True,word_event_carry=True,
        parameters=sum(p.numel() for p in net.parameters()),added_parameters=sum(p.numel() for n,p in net.named_parameters() if '170' in n))),flush=True)

@torch.no_grad()
def depth_ablation(net,rows):
    rr=[(r['context'],r['target'],r['book'],'fresh') for r in rows]
    out={}
    for mode in ('correct','wrong','zero','disabled'):
        net.enabled170=mode!='disabled';net.mode170=mode if mode!='disabled' else 'correct'
        out[mode]=score(net,rr)['overall']
    net.mode170='correct';net.enabled170=True
    print('RAW170_ABLATION '+json.dumps(out),flush=True)
    return out

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(17000);rng=np.random.default_rng(17001)
    self_test();sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw169Diagnostic'
    assert ck['native169']['selected']=='control'
    cycle=ck['native169']['variants']['control']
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
            future,n=future_loss(m,x,y,lex)
            loss=loss+.12*future
            r.update(future_ce=float(future.detach()),future_events=n)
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
            rec=dict(step=i+1,tokens_each=tokens,control=stats[0],hierarchical=stats[1],
                teacher_neg=teacher_neg,rollout_neg=roll_neg,combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW170_TRACE '+json.dumps(rec),flush=True)
    expected=[s+a.steps for s in cycle['optimizer_steps']]
    assert teacher_neg>0 and roll_neg>0
    for j,(m,opts) in enumerate(arms):
        assert steps(opts)==expected+[a.steps]
        m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    # Calibration only: compare both arms with frozen starting model.
    cv={};fr=fresh(a.books,dm,rows)
    variants=[('raw169_control',parent),('control',arms[0][0]),('hierarchical',arms[1][0])]
    for name,m in variants:
        cv[name]=dict(metrics=score(m,cal)['overall'],generation=gen_panel(m,cal))
    ref=cv['control'];new=cv['hierarchical'];base=cv['raw169_control']
    selected='hierarchical' if (new['metrics']['bpb']<ref['metrics']['bpb']-.002 and
        new['generation']['repetition']<=ref['generation']['repetition']+.015) else 'control'
    if (cv[selected]['metrics']['bpb']>base['metrics']['bpb']+.005 or
        cv[selected]['generation']['repetition']>base['generation']['repetition']+.015):selected='raw169_control'
    print('RAW170_SELECT '+json.dumps(dict(selected=selected,cal={k:dict(bpb=v['metrics']['bpb'],
        repetition=v['generation']['repetition']) for k,v in cv.items()})),flush=True)
    results={}
    for name,m in variants:
        print('RAW170_MODEL '+name,flush=True)
        fixed=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        gen=gen_panel(m,[(r['context'],r['target'],r['book'],'dev') for r in rows],48)
        # Preserve retrieval ability as an independent regression gate.
        oracle=oracle_panel(m,a.books,dm,lex)
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,generation=gen,oracle=oracle)
        print('RAW170_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte,
            generation_repetition=gen['repetition'],retrieval=oracle['native'])),flush=True)
        for v in gen['records'][:4]:print('RAW170_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    assert digest(a.parent)==sha
    ablation=depth_ablation(arms[1][0],fr)
    future_panel={name:future_eval(m,rows,lex) for name,m in variants if name!='raw169_control'}
    print('RAW170_FUTURE '+json.dumps(future_panel),flush=True)
    payload=dict(ck,architecture='Raw170Diagnostic',parent_sha256=sha,promotion=False,
        native170=dict(selected=selected,variants={name:dict(state=m.state_dict(),
            optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','hierarchical'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,ablation=ablation,future_panel=future_panel,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        optimizer_steps=[expected+[a.steps],expected+[a.steps]],promotion=False),indent=2,allow_nan=False))
    print('RAW170_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,tokens_each=tokens,
        teacher_neg=teacher_neg,rollout_neg=roll_neg,optimizer_steps=[expected,expected+[a.steps]],promotion=False)),flush=True)
if __name__=='__main__':main()
