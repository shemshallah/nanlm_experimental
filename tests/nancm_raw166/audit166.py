"""Raw166: joint native consolidation and cycle-aware training.

From verified Raw162, resume ALL four native optimizer groups. Matched
control and cycle-aware objective, no new inference parameters, no
generation-time penalty. Use real TRAIN text for positive supervision;
generated rollouts only supply self-generated excessive-cycle negatives.
Freeze no native parameters; retain inherited historical checkpoint.
"""
import argparse,copy,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from audit128 import fixtures,run
from audit129 import corpus
from audit133 import Lexicon
from audit135 import expanded
from audit153 import fresh
from audit156 import sample,word_panel,audit,stochastic
from audit157 import parity
from audit158 import event_check
from audit161 import N
from audit162 import SupervisedRing,objective,oracle_panel
from train126 import score
from train115 import digest

def make(nc,rc,lex):
    net=SupervisedRing(len(lex.words))
    net.load_state_dict(dict(nc['state'],**rc['state']))
    groups=[[p for n,p in net.named_parameters() if not any(t in n for t in ('157','158','161'))]]
    groups.extend([[p for n,p in net.named_parameters() if tag in n] for tag in ('157','158','161')])
    assert sum(map(len,groups))==len(list(net.parameters()))
    opt=torch.optim.AdamW(groups[0],lr=.0002)
    for g in groups[1:3]:opt.add_param_group(dict(params=g,lr=.0002))
    opt.load_state_dict(copy.deepcopy(nc['optimizer']))
    # Ring optimizer uses standalone indices; append its exact tensor history.
    ring=torch.optim.AdamW(groups[3],lr=.0004)
    ring.load_state_dict(copy.deepcopy(rc['optimizer']))
    opts=[opt,ring]
    for o in opts:
        for group in o.param_groups:group['lr']=.0002 if o is opt else .0004
    assert steps(opts)==nc['optimizer_steps']+[rc['steps']]
    return net,opts

def steps(opts):
    out=[]
    for o in opts:
        for g in o.param_groups:
            s={int(o.state[p]['step']) for p in g['params']}
            assert len(s)==1;out.append(s.pop())
    return out

def pointers(opts):
    return {v.untyped_storage().data_ptr() for o in opts for s in o.state.values() for v in s.values() if torch.is_tensor(v)}

def negative_mask(x,y=None,start=0):
    # At prediction position t, only past completed 4grams are counted.
    # Penalize a completion only if it would form the SAME 4gram for
    # at least the third time within the current sequence segment.
    # Corpus truth is exempt, including legitimate repetition.
    from collections import Counter
    mask=torch.zeros((*x.shape,256),dtype=torch.bool,device=x.device)
    for i,raw in enumerate(x.detach().cpu().tolist()):
        grams=Counter();by_prefix={}
        for t in range(3,len(raw)):
            gram=tuple(raw[t-3:t+1]);grams[gram]+=1
            if grams[gram]==2:by_prefix.setdefault(gram[:3],set()).add(gram[3])
            if t<max(3,start):continue
            options=by_prefix.get(tuple(raw[t-2:t+1]),set())
            for v in options:
                if y is None or v!=int(y[i,t]):mask[i,t,v]=True
    return mask

def unlikelihood(logits,negative):
    # Penalize total unwanted completion probability, not independent
    # duplicate terms. Exactly zero if no unwanted completion is known.
    active=negative.any(-1)
    if not active.any():return logits.sum()*0.,0
    p=logits[active].softmax(-1)
    mass=(p*negative[active]).sum(-1).clamp(max=1.-1e-6)
    return -torch.log1p(-mass).mean(),int(active.sum())

@torch.no_grad()
def rollout(net,prompt,length):
    z,st=net.encode(prompt);q=net.byte(z[:,-1]);out=[]
    for _ in range(length):
        b=q.argmax(-1)[:,None];out.append(b)
        z,st=net.encode(b,st);q=net.byte(z[:,-1])
    return torch.cat(out,1)

def self_test():
    raw=torch.tensor([list(b'abcdabcdabc')])
    # after the final abc, d would produce the third abcd occurrence
    neg=negative_mask(raw)
    assert neg[0,-1,ord('d')] and not neg[0,3,ord('d')]
    truth=torch.full_like(raw,ord('d'))
    assert not negative_mask(raw,truth)[0,-1,ord('d')]
    logits=torch.zeros((1,len(raw[0]),256),requires_grad=True)
    loss,n=unlikelihood(logits,neg);assert n>0 and loss>0
    loss.backward();assert logits.grad[0,-1,ord('d')]>0
    print('RAW166_CYCLE_TEST '+json.dumps(dict(causal_mask=True,truth_exempt=True,gradient=True)),flush=True)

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

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=768);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(16600);rng=np.random.default_rng(16601)
    self_test();sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw162Candidate'
    nc=ck['native158'];rc=ck['ring162']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    parent=SupervisedRing(len(lex.words)).eval().requires_grad_(False)
    parent.load_state_dict(dict(nc['state'],**rc['state']))
    arms=[make(nc,rc,lex),make(nc,rc,lex)]
    assert not pointers(arms[0][1])&pointers(arms[1][1])
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():assert all(torch.equal(m(x),parent(x)) for m,o in arms)
    source=[c for c in more if len(c)>2305];assert source
    trace=[];tokens=0;t0=time.perf_counter();teacher_neg=roll_neg=0
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,6,768 if i%4==0 else 512)
        stats=[]
        for j,(m,opts) in enumerate(arms):
            loss,r=objective(m,x,y,w,lex)
            if j==1:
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
            rec=dict(step=i+1,tokens_each=tokens,control=stats[0],cycle=stats[1],
                teacher_neg=teacher_neg,rollout_neg=roll_neg,combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW166_TRACE '+json.dumps(rec),flush=True)
    expected=[s+a.steps for s in nc['optimizer_steps']+[rc['steps']]]
    assert teacher_neg>0 and roll_neg>0
    for m,opts in arms:
        assert steps(opts)==expected
        m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    # Calibration only: compare both arms with frozen starting model.
    cv={};fr=fresh(a.books,dm,rows)
    variants=[('raw162',parent),('control',arms[0][0]),('cycle',arms[1][0])]
    for name,m in variants:
        cv[name]=dict(metrics=score(m,cal)['overall'],generation=gen_panel(m,cal))
    ref=cv['control'];new=cv['cycle']
    selected='cycle' if (new['metrics']['bpb']<=ref['metrics']['bpb']+.005 and
        new['generation']['repetition']<ref['generation']['repetition']-.025) else 'control'
    if (cv[selected]['metrics']['bpb']>cv['raw162']['metrics']['bpb']+.005 or
        cv[selected]['generation']['repetition']>cv['raw162']['generation']['repetition']+.015):selected='raw162'
    print('RAW166_SELECT '+json.dumps(dict(selected=selected,cal={k:dict(bpb=v['metrics']['bpb'],
        repetition=v['generation']['repetition']) for k,v in cv.items()})),flush=True)
    results={}
    for name,m in variants:
        print('RAW166_MODEL '+name,flush=True)
        fixed=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        gen=gen_panel(m,[(r['context'],r['target'],r['book'],'dev') for r in rows],48)
        # Preserve retrieval ability as an independent regression gate.
        oracle=oracle_panel(m,a.books,dm,lex)
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,generation=gen,oracle=oracle)
        print('RAW166_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte,
            generation_repetition=gen['repetition'],retrieval=oracle['native'])),flush=True)
        for v in gen['records'][:4]:print('RAW166_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    assert digest(a.parent)==sha
    payload=dict(ck,architecture='Raw166Diagnostic',parent_sha256=sha,promotion=False,
        native166=dict(selected=selected,variants={name:dict(state=m.state_dict(),
            optimizers=[o.state_dict() for o in opts],optimizer_steps=expected)
            for name,(m,opts) in zip(('control','cycle'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        optimizer_steps=expected,promotion=False),indent=2,allow_nan=False))
    print('RAW166_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,tokens_each=tokens,
        teacher_neg=teacher_neg,rollout_neg=roll_neg,optimizer_steps=expected,promotion=False)),flush=True)
if __name__=='__main__':main()
