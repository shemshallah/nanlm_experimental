"""Raw180: matched continuation from experimental Raw175 transport, exact word-event unlikelihood on shared frozen-parent cycle replay. No inference changes or hard blocking."""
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

def recover(c,lex,transport,trie):
    assert transport
    m=Transport(len(lex.words),trie)
    m.load_state_dict(c['state'])
    tags=('157','158','161','170','175')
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
    return m,opts

def cycle_events(seq,start):
    # Only completed words generated after the prompt are considered.
    # A negative event finishes a trigram already completed twice.
    out=[]
    for i,raw in enumerate(seq.tolist()):
        raw=bytes(raw)
        ms=[m for m in WORD.finditer(raw) if m.start()>=start and m.end()<len(raw)]
        words=[m.group().lower() for m in ms];seen=Counter()
        for k in range(2,len(ms)):
            key=tuple(words[k-2:k+1]);m=ms[k]
            if seen[key]>=2 and m.start()>0:
                out.append((i,m.start()-1,m.group()))
            seen[key]+=1
    return out

def word_cycle_loss(law,events):
    if not events:return law.sum()*0.
    logp=law.log_softmax(-1);masses=[]
    for i,s,w in events:
        target=torch.tensor(list(w),device=law.device)
        p=logp[i,s:s+len(w)].gather(-1,target[:,None]).sum()
        p=p+torch.logsumexp(logp[i,s+len(w),torch.as_tensor(DELIMS,device=law.device)],0)
        masses.append(p)
    # Negative log complement of an actual complete word event.
    mass=torch.stack(masses).exp().clamp(max=1.-1e-6)
    return -torch.log1p(-mass).mean()

def cycle_test():
    x=torch.tensor([list(b'red blue green red blue green red blue green.')])
    ev=cycle_events(x,0);assert ev==[(0,38,b'green')],ev
    logits=torch.zeros((1,x.shape[1],256),requires_grad=True)
    loss=word_cycle_loss(logits,ev)
    loss.backward()
    assert torch.isfinite(loss) and loss>0 and logits.grad[0,38,ord('g')]>0
    print('RAW180_WORD_CYCLE_TEST '+json.dumps(dict(third_trigram=True,exact_event_gradient=True)),flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=512);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(18000);rng=np.random.default_rng(18001)
    self_test();cycle_test();sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw175Diagnostic'
    cycle=ck['native175']['variants']['transport']
    assert ck['native175']['selected']=='raw172_control'
    nc=ck['native158'];rc=ck['ring162']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    trie=Trie(lex.words)
    parent=Transport(len(lex.words),trie).eval().requires_grad_(False)
    parent.load_state_dict(cycle['state'])
    arms=[recover(cycle,lex,True,trie),recover(cycle,lex,True,trie)]
    assert not pointers(arms[0][1])&pointers(arms[1][1])
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():
        assert torch.equal(arms[0][0](x),parent(x))
        assert torch.equal(arms[1][0](x),parent(x))
    parity(arms[1][0])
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
                if j:loss=loss+.6*wu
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
            rec=dict(step=i+1,tokens_each=tokens,control=stats[0],word_cycle=stats[1],
                teacher_neg=teacher_neg,rollout_neg=roll_neg,combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW180_TRACE '+json.dumps(rec),flush=True)
    expected=[s+a.steps for s in cycle['optimizer_steps']]
    assert teacher_neg>0 and roll_neg>0 and word_neg>0
    for j,(m,opts) in enumerate(arms):
        assert steps(opts)==expected
        m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    # Preserve the trained state before expensive independent audits.
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(ck,architecture='Raw180PreAudit',parent_sha256=sha,
        variants={name:dict(state=m.state_dict(),optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','word_cycle'),arms)}),a.out.with_name('raw180-preaudit.pt'))
    # Calibration only: compare both arms with frozen starting model.
    cv={};fr=fresh(a.books,dm,rows);cr=calibration_words(cal)
    variants=[('raw175_transport',parent),('control',arms[0][0]),('word_cycle',arms[1][0])]
    for name,m in variants:
        cv[name]=dict(metrics=score(m,cal)['overall'],generation=gen_panel(m,cal),cert=audit(m,cr),event_ce=word_ce(m,cr))
    ref=cv['control'];new=cv['word_cycle'];base=cv['raw175_transport']
    eligible=[name for name in ('control','word_cycle') if cv[name]['metrics']['bpb']<=base['metrics']['bpb']+.015 and
        cv[name]['event_ce']<=base['event_ce']+.08 and cv[name]['cert']['top1']>=base['cert']['top1'] and
        cv[name]['generation']['repetition']<=base['generation']['repetition']-.05]
    selected=min(eligible,key=lambda k:cv[k]['generation']['repetition']) if eligible else 'raw175_transport'
    print('RAW180_SELECT '+json.dumps(dict(selected=selected,cal={k:dict(bpb=v['metrics']['bpb'],
        repetition=v['generation']['repetition'],cert=v['cert'],event_ce=v['event_ce']) for k,v in cv.items()})),flush=True)
    results={}
    for name,m in variants:
        print('RAW180_MODEL '+name,flush=True)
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
        print('RAW180_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte,
            generation_repetition=gen['repetition'],event_ce=ce,retrieval={k:v for k,v in oracle['native'].items() if not k.startswith('base_first_byte')})),flush=True)
        for v in gen['records'][:4]:print('RAW180_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    assert digest(a.parent)==sha
    ablation=transport_ablation(arms[1][0],fr)
    future_panel={name:future_eval(m,rows,lex) for name,m in variants}
    print('RAW180_FUTURE '+json.dumps(future_panel),flush=True)
    payload=dict(ck,architecture='Raw180Diagnostic',parent_sha256=sha,promotion=False,
        native180=dict(selected=selected,variants={name:dict(state=m.state_dict(),
            optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','word_cycle'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,future_panel=future_panel,ablation=ablation,word_neg=word_neg,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        optimizer_steps=[expected,expected],promotion=False),indent=2,allow_nan=False))
    print('RAW180_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,tokens_each=tokens,
        teacher_neg=teacher_neg,rollout_neg=roll_neg,word_neg=word_neg,optimizer_steps=[expected,expected],promotion=False)),flush=True)
if __name__=='__main__':main()
