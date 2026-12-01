"""Raw172: directional multi-objective gradient routing.
Matched training from Raw171 selected control, no new inference parameters.
Separate predictive loss (byte, next/second-next word and cycle) from memory
loss (address, reconstruction, retrieval, abstention). For shared native
parameter groups, project only the conflicting component of memory gradient
away from the predictive gradient. Memory-specific parameters retain their
ordinary summed gradient. No change to forward law or deployment.
"""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from audit128 import fixtures,run
from audit129 import corpus
from audit133 import Lexicon
from audit135 import expanded
from audit153 import fresh
from audit156 import sample,word_panel,audit
from audit157 import parity
from audit161 import N,labels
from audit162 import targets,oracle_panel
from audit166 import steps,pointers,self_test,negative_mask,unlikelihood
from audit170 import future_labels,future_eval
from audit171 import Segment,recover,event_check,rollout,gen_panel
from train126 import score
from train115 import digest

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
    prediction=bc+.35*wc
    memory=.35*addr+.15*retrieval+.25*value+.04*null
    return prediction,memory,z,law,dict(byte=float(bc.detach()),word=float(wc.detach()),address=float(addr.detach()),
        retrieved=float(retrieval.detach()),stored_value=float(value.detach()),null=float(null.detach()),
        events=int(active.sum()),writes=int(wm.sum()))



def directional_backward(model,prediction,memory,project):
    # Separate by module rather than projecting a global gradient that
    # would conceal conflicts in the large shared word classifier.
    groups={}
    for name,p in model.named_parameters():
        if '161' in name or '170' in name:continue
        groups.setdefault(name.split('.')[0],[]).append(p)
    params=[p for g in groups.values() for p in g]
    gs=torch.autograd.grad(memory,params,retain_graph=True,allow_unused=True)
    mem={id(p):g for p,g in zip(params,gs)}
    (prediction+memory).backward()
    report=dict(groups=0,conflicts=0,cosine_sum=0.)
    with torch.no_grad():
        for ps in groups.values():
            pairs=[(p,mem[id(p)]) for p in ps if mem[id(p)] is not None and p.grad is not None]
            if not pairs:continue
            # total = predictive + memory
            gp=[p.grad-g for p,g in pairs]
            dot=sum((a*g).sum() for a,(_,g) in zip(gp,pairs))
            pp=sum(a.square().sum() for a in gp)
            mm=sum(g.square().sum() for _,g in pairs)
            if float(pp)<=1e-20 or float(mm)<=1e-20:continue
            report['groups']+=1
            report['cosine_sum']+=float(dot/(pp*mm).sqrt())
            if float(dot)<0:
                report['conflicts']+=1
                if project:
                    coef=dot/pp
                    for a,(p,g) in zip(gp,pairs):p.grad.sub_(coef*a)
    return report

def projection_test():
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.shared=torch.nn.Parameter(torch.tensor([1.,2.]))
    m=Toy();p=m.shared
    r=directional_backward(m,p[0],-2*p[0]+3*p[1],True)
    torch.testing.assert_close(p.grad,torch.tensor([1.,3.]))
    assert r['conflicts']==1
    m.zero_grad();directional_backward(m,p[0],-2*p[0]+3*p[1],False)
    torch.testing.assert_close(p.grad,torch.tensor([-1.,3.]))
    print('RAW172_PROJECTION_TEST '+json.dumps(dict(conflict_projection=True,control_exact=True)),flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=768);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(17200);rng=np.random.default_rng(17201)
    self_test();projection_test();sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw171Diagnostic'
    assert ck['native171']['selected']=='control'
    cycle=ck['native171']['variants']['control']
    nc=ck['native158'];rc=ck['ring162']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    parent=Segment(len(lex.words),False).eval().requires_grad_(False)
    parent.load_state_dict(cycle['state'])
    arms=[recover(cycle,lex,False),recover(cycle,lex,False)]
    assert not pointers(arms[0][1])&pointers(arms[1][1])
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():
        assert torch.equal(arms[0][0](x),parent(x))
        assert torch.equal(arms[1][0](x),parent(x))
    parity(arms[1][0])
    source=[c for c in more if len(c)>2305];assert source
    trace=[];tokens=0;t0=time.perf_counter();teacher_neg=roll_neg=0
    grad_summary=[dict(groups=0,conflicts=0,cosine_sum=0.) for _ in arms]
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,6,768 if i%4==0 else 512)
        stats=[]
        for j,(m,opts) in enumerate(arms):
            loss,memory,z,law,r=objective(m,x,y,w,lex)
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
            assert torch.isfinite(loss+memory)
            conflict=directional_backward(m,loss,memory,project=bool(j))
            r['gradient']=conflict
            for k in grad_summary[j]:grad_summary[j][k]+=conflict[k]
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            for o in opts:o.step()
            stats.append(r)
        tokens+=y.numel()
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            with torch.no_grad():
                for (m,o),r in zip(arms,stats):r['cal']=score(m,cal[:12])['overall']
            rec=dict(step=i+1,tokens_each=tokens,control=stats[0],projected=stats[1],
                teacher_neg=teacher_neg,rollout_neg=roll_neg,combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW172_TRACE '+json.dumps(rec),flush=True)
    expected=[s+a.steps for s in cycle['optimizer_steps']]
    assert teacher_neg>0 and roll_neg>0
    for j,(m,opts) in enumerate(arms):
        assert steps(opts)==expected
        m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    # Preserve the trained state before expensive independent audits.
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(ck,architecture='Raw172PreAudit',parent_sha256=sha,
        variants={name:dict(state=m.state_dict(),optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','projected'),arms)}),a.out.with_name('raw172-preaudit.pt'))
    # Calibration only: compare both arms with frozen starting model.
    cv={};fr=fresh(a.books,dm,rows)
    variants=[('raw171_control',parent),('control',arms[0][0]),('projected',arms[1][0])]
    for name,m in variants:
        cv[name]=dict(metrics=score(m,cal)['overall'],generation=gen_panel(m,cal))
    ref=cv['control'];new=cv['projected'];base=cv['raw171_control']
    selected='projected' if (new['metrics']['bpb']<ref['metrics']['bpb']-.002 and
        new['generation']['repetition']<=ref['generation']['repetition']+.015) else 'control'
    if (cv[selected]['metrics']['bpb']>base['metrics']['bpb']+.005 or
        cv[selected]['generation']['repetition']>base['generation']['repetition']+.015):selected='raw171_control'
    print('RAW172_SELECT '+json.dumps(dict(selected=selected,cal={k:dict(bpb=v['metrics']['bpb'],
        repetition=v['generation']['repetition']) for k,v in cv.items()})),flush=True)
    results={}
    for name,m in variants:
        print('RAW172_MODEL '+name,flush=True)
        fixed=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        gen=gen_panel(m,[(r['context'],r['target'],r['book'],'dev') for r in rows],48)
        # Preserve retrieval ability as an independent regression gate.
        oracle=oracle_panel(m,a.books,dm,lex)
        for v in oracle.values():
            v['base_first_byte_top1']=v.pop('first_byte_top1');v['base_first_byte_bpb']=v.pop('first_byte_bpb')
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,generation=gen,oracle=oracle)
        print('RAW172_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte,
            generation_repetition=gen['repetition'],retrieval={k:v for k,v in oracle['native'].items() if not k.startswith('base_first_byte')})),flush=True)
        for v in gen['records'][:4]:print('RAW172_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    assert digest(a.parent)==sha
    future_panel={name:future_eval(m,rows,lex) for name,m in variants}
    print('RAW172_FUTURE '+json.dumps(future_panel),flush=True)
    payload=dict(ck,architecture='Raw172Diagnostic',parent_sha256=sha,promotion=False,
        native172=dict(selected=selected,variants={name:dict(state=m.state_dict(),
            optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','projected'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,future_panel=future_panel,gradient_summary=grad_summary,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        optimizer_steps=[expected,expected],promotion=False),indent=2,allow_nan=False))
    print('RAW172_GRADIENT '+json.dumps(grad_summary),flush=True)
    print('RAW172_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,tokens_each=tokens,
        teacher_neg=teacher_neg,rollout_neg=roll_neg,optimizer_steps=[expected,expected],promotion=False)),flush=True)
if __name__=='__main__':main()
