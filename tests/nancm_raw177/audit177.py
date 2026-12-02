"""Raw177: same-suffix contextual discrimination for novel content words.
Matched positive-event objective on both arms, extra context discrimination
only in candidate. Both use identical ordinary corpus batches and all
inherited losses. No target labels or new parameters at inference.
"""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from audit128 import fixtures,run
from audit129 import corpus
from audit131 import WORD
from audit133 import Lexicon
from audit135 import expanded
from audit153 import fresh
from audit156 import sample,word_panel,audit
from audit157 import parity
from audit158 import event_scores
from audit162 import oracle_panel
from audit166 import steps,pointers,self_test,negative_mask,unlikelihood
from audit167 import calibration_words,word_ce
from audit170 import future_labels,future_eval
from audit171 import Segment,recover,objective,event_check,rollout,gen_panel
from audit176 import book_panel,targets,evaluate,summarize,swap_indices
from train126 import score
from train115 import digest

def contrast_batch(source,lex,rng,n=12):
    hs=[];ws=[];ids=[];wrong=[];books=[]
    # Each expanded source is one checksum-verified training book.
    for _ in range(n):
        for attempt in range(400):
            i=int(rng.integers(len(source)));raw=source[i]
            at=int(rng.integers(256,len(raw)-128))
            matches=[m for m in WORD.finditer(raw[at:at+128])
                if m.start()>0 and m.end()<128 and 4<=len(m.group())<=20 and m.group() in lex.ids]
            if not matches:continue
            m=matches[int(rng.integers(len(matches)))];w=m.group();s=at+m.start()
            h=raw[s-256:s]
            if w.lower() in {v.group().lower() for v in WORD.finditer(h)}:continue
            j=int(rng.integers(len(source)-1));j+=int(j>=i)
            neg=source[j];start=int(rng.integers(0,len(neg)-224+1))
            wh=neg[start:start+224]+h[-32:]
            if w.lower() in {v.group().lower() for v in WORD.finditer(wh)}:continue
            assert i!=j and len(h)==len(wh)==256 and h[-32:]==wh[-32:]
            hs.append(h);wrong.append(wh);ws.append(w);ids.append(lex.ids[w]);books.append((i,j));break
        else:raise RuntimeError('Cannot find novel known training target')
    assert all(i!=j for i,j in books)
    return torch.tensor([list(v) for v in hs]),torch.tensor([list(v) for v in wrong]),ws,torch.tensor(ids)

def extra_objective(net,batch):
    h,wrong,words,ids=batch
    z,st=net.encode(h);v=z[:,-1]
    p=net.wordhead(v).log_softmax(-1).gather(1,ids[:,None]).squeeze(1)
    event=event_scores(net,net.byte(v),st,words)
    # Both arms learn identical gold word events and classifier labels.
    positive=-.5*(p+event).mean()
    # The counterfactual is a fixed comparison, not a negative label for
    # a different possibly valid continuation. Only correct branch receives
    # gradients; prevents artificially worsening unrelated context scores.
    with torch.no_grad():
        nz,ns=net.encode(wrong);nv=nz[:,-1]
        np_=net.wordhead(nv).log_softmax(-1).gather(1,ids[:,None]).squeeze(1)
        ne=event_scores(net,net.byte(nv),ns,words)
    contrast=.5*(F.softplus(.5+np_-p)+F.softplus(.5+ne-event)).mean()
    return positive,contrast,dict(extra_events=len(words),extra_positive=float(positive.detach()),
        extra_contrast=float(contrast.detach()),head_gap=float((p-np_).mean().detach()),
        event_gap=float((event-ne).mean().detach()))

@torch.no_grad()
def contrast_panel(net,rows,ev,lex):
    perm=swap_indices(rows);hs=[];wrong=[];words=[];ids=[];groups=[]
    for i,(r,events) in enumerate(zip(rows,ev)):
        count=0
        for e in events:
            w=e['word'];s=e['start']
            if e['occurrence']!='absent' or not e['ident'] or len(w)<4:continue
            h=r['raw'][s-256:s]
            donor=rows[perm[i]]['raw'][544:768]
            wh=donor+h[-32:]
            if w.lower() in {v.group().lower() for v in WORD.finditer(h+wh)}:continue
            hs.append(h);wrong.append(wh);words.append(w);ids.append(e['ident']);groups.append(r['group'])
            count+=1
            if count>=3 or len(hs)>=1500:break
        if len(hs)>=1500:break
    assert len(hs)>100
    result=[]
    for i in range(0,len(hs),16):
        w=words[i:i+16];g=torch.tensor(ids[i:i+16])
        vals=[]
        for ctx in (hs[i:i+16],wrong[i:i+16]):
            z,st=net.encode(torch.tensor([list(v) for v in ctx]));v=z[:,-1]
            q=net.wordhead(v).log_softmax(-1)
            lp=q.gather(1,g[:,None]).squeeze(1)
            event=event_scores(net,net.byte(v),st,w)
            rank=q[:,1:].topk(5).indices+1
            vals.append((lp,event,rank))
        a,b=vals
        for j in range(len(w)):
            result.append(dict(group=groups[i+j],head=float(a[0][j]-b[0][j]),event=float(a[1][j]-b[1][j]),
                correct_event_nll=-float(a[1][j]),wrong_event_nll=-float(b[1][j]),
                head1=int(a[2][j,0]==g[j]),head5=int((a[2][j]==g[j]).any())))
    grouped={}
    for r in result:
        grouped.setdefault(r['group'],np.zeros(3))[:] += [r['head'],r['event'],1]
    arr=np.array(list(grouped.values()));rng=np.random.default_rng(17703)
    draw=arr[rng.integers(len(arr),size=(3000,len(arr)))].sum(1)
    return dict(n=len(result),books=len(arr),
        **{k:float(np.mean([r[k] for r in result])) for k in ('head','event','correct_event_nll','wrong_event_nll','head1','head5')},
        head_gap_ci=np.quantile(draw[:,0]/draw[:,2],[.025,.975]).tolist(),
        event_gap_ci=np.quantile(draw[:,1]/draw[:,2],[.025,.975]).tolist())

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=768);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(17700);rng=np.random.default_rng(17701)
    self_test();sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw172Diagnostic'
    assert ck['native172']['selected']=='control'
    cycle=ck['native172']['variants']['control']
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
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,6,768 if i%4==0 else 512)
        extra=contrast_batch(source,lex,np.random.default_rng(17710+i),n=12) if i%4==0 else None
        stats=[]
        for j,(m,opts) in enumerate(arms):
            loss,z,law,r=objective(m,x,y,w,lex)
            if extra is not None:
                positive,contrast,metrics=extra_objective(m,extra)
                loss=loss+.12*positive+(.15*contrast if j else 0.)
                r.update(metrics)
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
            assert torch.isfinite(loss)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            for o in opts:o.step()
            stats.append(r)
        tokens+=y.numel()
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            with torch.no_grad():
                for (m,o),r in zip(arms,stats):r['cal']=score(m,cal[:12])['overall']
            rec=dict(step=i+1,tokens_each=tokens,control=stats[0],contextual=stats[1],
                teacher_neg=teacher_neg,rollout_neg=roll_neg,combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW177_TRACE '+json.dumps(rec),flush=True)
    expected=[s+a.steps for s in cycle['optimizer_steps']]
    assert teacher_neg>0 and roll_neg>0
    for j,(m,opts) in enumerate(arms):
        assert steps(opts)==expected
        m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    # Preserve the trained state before expensive independent audits.
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(ck,architecture='Raw177PreAudit',parent_sha256=sha,
        variants={name:dict(state=m.state_dict(),optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','contextual'),arms)}),a.out.with_name('raw177-preaudit.pt'))
    # Calibration only: compare both arms with frozen starting model.
    cv={};fr=fresh(a.books,dm,rows);cr=calibration_words(cal)
    variants=[('raw172_control',parent),('control',arms[0][0]),('contextual',arms[1][0])]
    for name,m in variants:
        cv[name]=dict(metrics=score(m,cal)['overall'],generation=gen_panel(m,cal),
            cert=audit(m,cr),event_ce=word_ce(m,cr))
    ref=cv['control'];new=cv['contextual'];base=cv['raw172_control']
    selected='contextual' if (new['metrics']['bpb']<=ref['metrics']['bpb']+.005 and
        new['generation']['repetition']<=ref['generation']['repetition']+.015 and
        new['cert']['top1']>=ref['cert']['top1'] and new['event_ce']<ref['event_ce']-.02) else 'control'
    if (cv[selected]['metrics']['bpb']>base['metrics']['bpb']+.005 or
        cv[selected]['generation']['repetition']>base['generation']['repetition']+.015):selected='raw172_control'
    print('RAW177_SELECT '+json.dumps(dict(selected=selected,cal={k:dict(bpb=v['metrics']['bpb'],
        repetition=v['generation']['repetition'],cert=v['cert'],event_ce=v['event_ce']) for k,v in cv.items()})),flush=True)
    results={}
    for name,m in variants:
        print('RAW177_MODEL '+name,flush=True)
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
        print('RAW177_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte,
            generation_repetition=gen['repetition'],event_ce=ce,retrieval={k:v for k,v in oracle['native'].items() if not k.startswith('base_first_byte')})),flush=True)
        for v in gen['records'][:4]:print('RAW177_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    assert digest(a.parent)==sha
    rr=book_panel(a.books,dm);ev=targets(rr,lex)
    broad={}
    for name,m in variants:
        rec=evaluate(m,rr,ev,'correct');broad[name]=summarize(rec)
        contrast=contrast_panel(m,rr,ev,lex)
        broad[name]['contrast']=contrast
        print('RAW177_BROAD '+json.dumps(dict(model=name,summary=broad[name])),flush=True)
    future_panel={name:future_eval(m,rows,lex) for name,m in variants}
    print('RAW177_FUTURE '+json.dumps(future_panel),flush=True)
    payload=dict(ck,architecture='Raw177Diagnostic',parent_sha256=sha,promotion=False,
        native177=dict(selected=selected,variants={name:dict(state=m.state_dict(),
            optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','contextual'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,future_panel=future_panel,broad=broad,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        optimizer_steps=[expected,expected],promotion=False),indent=2,allow_nan=False))
    print('RAW177_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,tokens_each=tokens,
        teacher_neg=teacher_neg,rollout_neg=roll_neg,optimizer_steps=[expected,expected],promotion=False)),flush=True)
if __name__=='__main__':main()
