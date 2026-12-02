"""Raw189: direct native spelling supervision with complete unknown word loss; matched continuation from Raw180. Full transport and all inherited optimizer histories preserved."""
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

from audit180 import recover,cycle_events,word_cycle_loss,cycle_test
from audit146 import TEST_SHA
from audit176 import book_panel,external_panel,targets
from audit188 import evaluate,summarize

def spelling_events(x,y,lex):
    out=[]
    for i in range(len(x)):
        raw=bytes(x[i].tolist()+[int(y[i,-1])])
        for m in WORD.finditer(raw):
            s,e=m.span()
            if s>0 and e<len(raw) and m.group() not in lex.ids:
                out.append((i,s-1,e-1))
    return out

def native_spelling(logits,y,events):
    # Exact observed byte NLL (includes punctuation/space everywhere).
    lp=logits.log_softmax(-1)
    nll=-lp.gather(-1,y[...,None]).squeeze(-1)
    # Each complete unknown word is weighted equally, including its
    # nonletter termination probability rather than a chosen delimiter.
    ev=[]
    delim=torch.as_tensor(DELIMS,device=logits.device)
    for i,s,e in events:
        ev.append((nll[i,s:e].sum()-torch.logsumexp(lp[i,e,delim],0))/(e-s+1))
    return nll.mean(),torch.stack(ev).mean() if ev else nll.sum()*0.

def spelling_test():
    from types import SimpleNamespace
    raw=b' the abc.'
    x=torch.tensor([list(raw[:-1])]);y=torch.tensor([list(raw[1:])])
    ev=spelling_events(x,y,SimpleNamespace(ids={b'the':1}))
    assert ev==[(0,4,7)],ev
    p=torch.zeros((1,x.shape[1],256),requires_grad=True)
    bc,oc=native_spelling(p,y,ev);oc.backward()
    assert p.grad[0,4,ord('a')]<0 and not p.grad[0,:4].any()
    assert p.grad[0,7,ord('.')]<0 and p.grad[0,7,ord('a')]>0
    print('RAW189_SPELLING_TEST '+json.dumps(dict(exact_unknown_span=True,known_exempt=True,termination_gradient=True)),flush=True)

@torch.no_grad()
def cal_spelling(net,cal,lex):
    out={'known':[],'unknown':[]}
    for h,t,key,_ in cal:
        raw=h+t
        x=torch.tensor([list(raw[:-1])])
        z,_,_,_,law=net.core(x)
        p=law[0].double().log_softmax(-1);b=net.byte(z)[0].double().log_softmax(-1)
        for m in WORD.finditer(raw):
            s,e=m.span()
            if s<len(h) or e>=len(raw):continue
            ids=torch.tensor(list(m.group()));k='known' if m.group() in lex.ids else 'unknown'
            nll=lambda v:-float(v[s-1:e-1].gather(-1,ids[:,None]).sum()+torch.logsumexp(v[e-1,torch.as_tensor(DELIMS)],0))
            out[k].append((nll(p),nll(b)))
    assert all(out.values())
    return {k:dict(n=len(v),integrated_ce=float(np.mean([a for a,b in v])),native_ce=float(np.mean([b for a,b in v]))) for k,v in out.items()}

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=512);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(18900);rng=np.random.default_rng(18901)
    self_test();cycle_test();spelling_test();assert digest(a.wiki)==TEST_SHA;sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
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
    arms=[recover(cycle,lex,True,trie),recover(cycle,lex,True,trie)]
    assert not pointers(arms[0][1])&pointers(arms[1][1])
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():
        assert torch.equal(arms[0][0](x),parent(x))
        assert torch.equal(arms[1][0](x),parent(x))
    parity(arms[1][0])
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
            if j:loss=loss+.2*bc+.25*oc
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
            rec=dict(step=i+1,tokens_each=tokens,control=stats[0],spelling=stats[1],
                teacher_neg=teacher_neg,rollout_neg=roll_neg,oov_events=oov_events,combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW189_TRACE '+json.dumps(rec),flush=True)
    expected=[s+a.steps for s in cycle['optimizer_steps']]
    assert teacher_neg>0 and roll_neg>0 and word_neg>0 and oov_events>0
    for j,(m,opts) in enumerate(arms):
        assert steps(opts)==expected
        m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    # Preserve the trained state before expensive independent audits.
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(ck,architecture='Raw189PreAudit',parent_sha256=sha,
        variants={name:dict(state=m.state_dict(),optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','spelling'),arms)}),a.out.with_name('raw189-preaudit.pt'))
    # Calibration only: compare both arms with frozen starting model.
    cv={};fr=fresh(a.books,dm,rows);cr=calibration_words(cal)
    variants=[('raw180_word_cycle',parent),('control',arms[0][0]),('spelling',arms[1][0])]
    for name,m in variants:
        cv[name]=dict(metrics=score(m,cal)['overall'],generation=gen_panel(m,cal),cert=audit(m,cr),event_ce=word_ce(m,cr),spelling=cal_spelling(m,cal,lex))
    ref=cv['control'];new=cv['spelling'];base=cv['raw180_word_cycle']
    selected='spelling' if (new['metrics']['bpb']<=min(ref['metrics']['bpb'],base['metrics']['bpb'])+.005 and
        new['event_ce']<=base['event_ce']+.03 and new['cert']['top1']>=base['cert']['top1'] and
        new['generation']['repetition']<=base['generation']['repetition']+.015 and
        new['spelling']['unknown']['integrated_ce']<min(ref['spelling']['unknown']['integrated_ce'],base['spelling']['unknown']['integrated_ce'])-.05) else 'raw180_word_cycle'
    print('RAW189_SELECT '+json.dumps(dict(selected=selected,cal={k:dict(bpb=v['metrics']['bpb'],
        repetition=v['generation']['repetition'],cert=v['cert'],event_ce=v['event_ce'],spelling=v['spelling']) for k,v in cv.items()})),flush=True)
    results={}
    for name,m in variants:
        print('RAW189_MODEL '+name,flush=True)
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
        print('RAW189_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte,
            generation_repetition=gen['repetition'],event_ce=ce,retrieval={k:v for k,v in oracle['native'].items() if not k.startswith('base_first_byte')})),flush=True)
        for v in gen['records'][:4]:print('RAW189_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    broad={}
    for domain,rr in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        ev=targets(rr,lex);panel={}
        for name,m in variants:
            rec=evaluate(m,rr,ev,'correct',True);s=summarize(rec)
            panel[name]=dict(summary=s,records=rec)
            print('RAW189_BROAD '+json.dumps(dict(domain=domain,model=name,summary=s)),flush=True)
        broad[domain]=panel
    assert digest(a.parent)==sha
    ablation=transport_ablation(arms[1][0],fr)
    future_panel={name:future_eval(m,rows,lex) for name,m in variants}
    print('RAW189_FUTURE '+json.dumps(future_panel),flush=True)
    payload=dict(ck,architecture='Raw189Diagnostic',parent_sha256=sha,promotion=False,
        native189=dict(selected=selected,variants={name:dict(state=m.state_dict(),
            optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','spelling'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,future_panel=future_panel,ablation=ablation,broad=broad,word_neg=word_neg,oov_events=oov_events,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        optimizer_steps=[expected,expected],promotion=False),indent=2,allow_nan=False))
    print('RAW189_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,tokens_each=tokens,
        teacher_neg=teacher_neg,rollout_neg=roll_neg,word_neg=word_neg,oov_events=oov_events,optimizer_steps=[expected,expected],promotion=False)),flush=True)
if __name__=='__main__':main()
