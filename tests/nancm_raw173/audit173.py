"""Raw173: separate recognition and prediction readouts.
Matched training from verified Raw172 control, same forward native field.
Clone the shared word classifier AND its optimizer moments into a dedicated
training-only reconstruction/read classifier. The native word/byte heads
remain predictive. Report shared-head and dedicated-head retrieval separately.
No new inference parameters and no hard lexical restriction.
"""
import argparse,copy,hashlib,json,math,re,time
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
from audit162 import targets
from audit166 import steps,pointers,self_test,negative_mask,unlikelihood
from audit167 import calibration_words,word_ce
from audit170 import future_labels,future_eval
from audit171 import Segment,recover,event_check,rollout,gen_panel
from train126 import score
from train115 import digest

def make(c,lex,separate):
    m,opts=recover(c,lex,False)
    if not separate:return m,opts
    m.memory173=copy.deepcopy(m.wordhead)
    # Copy AdamW moments with independent tensor storage and identical step.
    original=opts[0]
    group=next(g for g in original.param_groups if any(p is m.wordhead.weight for p in g['params']))
    config={k:copy.deepcopy(v) for k,v in group.items() if k!='params'}
    # Checkpoint parameter groups may include internal AdamW keys not accepted
    # by the constructor (e.g. decoupled_weight_decay). Restore via state_dict.
    aux=torch.optim.AdamW(m.memory173.parameters(),lr=group['lr'])
    aux.param_groups[0].update(config)
    for p,q in zip(m.wordhead.parameters(),m.memory173.parameters()):
        assert torch.equal(p,q)
        aux.state[q]=copy.deepcopy(original.state[p])
        assert int(aux.state[q]['step'])==c['optimizer_steps'][0]
    assert not pointers([aux])&pointers(opts)
    opts.append(aux)
    print('RAW173_HEAD '+json.dumps(dict(training_only_params=sum(p.numel() for p in m.memory173.parameters()),
        copied_optimizer_step=c['optimizer_steps'][0],independent_storage=True)),flush=True)
    return m,opts

def objective(net,x,y,w,lex):
    net.capture162=True
    z,_,r,lp,law=net.core(x)
    writes=net.writes162;net.writes162=None;net.capture162=False
    bc=F.cross_entropy(law.transpose(1,2),y)
    m=w>=0;wc=F.cross_entropy(net.wordhead(z[m]),w[m])
    readout=getattr(net,'memory173',net.wordhead)
    pos,gold=labels(x,y,lex);active=gold>=0
    if active.any():
        addr=-torch.logsumexp(lp[active][:,:N].masked_fill(~pos[active],-1e9),-1).mean()
        retrieval=F.cross_entropy(readout(r[active]),gold[active])
    else:addr=lp.sum()*0.;retrieval=r.sum()*0.
    written,absent=targets(x,y,lex);wm=written>=0
    # Reconstruct completed words from the vector actually stored in memory.
    # Train every stored value rather than only rare successful retrievals.
    vr=net.signed161(net.read161(writes[wm]))
    value=F.cross_entropy(readout(vr),written[wm]) if wm.any() else writes.sum()*0.
    null=-lp[absent][:,-1].mean() if absent.any() else lp.sum()*0.
    prediction=bc+.35*wc
    memory=.35*addr+.15*retrieval+.25*value+.04*null
    return prediction,memory,z,law,dict(byte=float(bc.detach()),word=float(wc.detach()),address=float(addr.detach()),
        retrieved=float(retrieval.detach()),stored_value=float(value.detach()),null=float(null.detach()),
        events=int(active.sum()),writes=int(wm.sum()))




@torch.no_grad()
def oracle_panel(net,root,dm,lex,dedicated=False):
    readout=getattr(net,'memory173',net.wordhead) if dedicated else net.wordhead
    names={v['book']:v for v in dm};seq=[]
    for f in sorted(root.rglob('*.txt')):
        if f.stem not in names:continue
        r=names.pop(f.stem);raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==r['sha256']
        raw=re.sub(rb'\s+',b' ',raw)
        if len(raw)<1537:continue
        rng=np.random.default_rng(int(r['sha256'][16:24],16)^16203)
        for _ in range(6):
            at=int(rng.integers(0,len(raw)-1537+1));seq.append(raw[at:at+1537])
    assert not names and len(seq)>100
    x=torch.tensor([list(v) for v in seq]);out={}
    for mode in ('native','wrong','zero','oracle'):
        n=addr1=addr5=rv1=rv5=full1=full5=byte1=0;rn=fn=bn=0.;wn=w1=w5=0;wce=0.
        for b in x.split(4):
            a=b[:,:-1];y=b[:,1:];p,g=labels(a,y,lex);active=g>=0
            net.mode161=mode if mode in ('wrong','zero') else 'correct'
            net.oracle162=p if mode=='oracle' else None
            net.capture162=True
            try:
                z,_,r,lp=net.features(a)
                writes=net.writes162
            finally:
                net.oracle162=None;net.capture162=False;net.writes162=None
            written,_=targets(a,y,lex);wm=written>=0
            if wm.any():
                pred=readout(net.signed161(net.read161(writes[wm])))
                gwrite=written[wm];rk=pred[:,1:].topk(5).indices+1
                wn+=len(gwrite);w1+=int((rk[:,0]==gwrite).sum());w5+=int((rk==gwrite[:,None]).any(-1).sum())
                wce+=float(F.cross_entropy(pred,gwrite,reduction='sum'))
            if not active.any():continue
            g=g[active];n+=len(g)
            ix=lp[active].topk(5).indices
            hits=F.pad(p[active],(0,1),value=False).gather(1,ix)
            addr1+=int(hits[:,0].sum());addr5+=int(hits.any(-1).sum())
            for v,is_read in ((readout(r[active]),True),(net.wordhead(z[active]),False)):
                ranks=v[:,1:].topk(5).indices+1
                one=int((ranks[:,0]==g).sum());five=int((ranks==g[:,None]).any(-1).sum())
                ce=float(F.cross_entropy(v,g,reduction='sum'))
                if is_read:rv1+=one;rv5+=five;rn+=ce
                else:full1+=one;full5+=five;fn+=ce
            by=net.byte(z[active]);gy=y[active]
            byte1+=int((by.argmax(-1)==gy).sum());bn+=float(F.cross_entropy(by,gy,reduction='sum'))
        out[mode]=dict(events=n,address_top1=addr1,address_top5=addr5,read_top1=rv1,read_top5=rv5,
            read_ce=rn/max(1,n),integrated_top1=full1,integrated_top5=full5,integrated_ce=fn/max(1,n),
            first_byte_top1=byte1,first_byte_bpb=bn/max(1,n)/math.log(2),
            stored_events=wn,stored_top1=w1,stored_top5=w5,stored_ce=wce/max(1,wn))
        print('RAW173_ORACLE '+json.dumps(dict(mode=mode,dedicated=dedicated,**out[mode])),flush=True)
    net.mode161='correct';assert out['native']['events']>100
    return out


def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(17300);rng=np.random.default_rng(17301)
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
    arms=[make(cycle,lex,False),make(cycle,lex,True)]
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
            (loss+memory).backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            for o in opts:o.step()
            stats.append(r)
        tokens+=y.numel()
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            with torch.no_grad():
                for (m,o),r in zip(arms,stats):r['cal']=score(m,cal[:12])['overall']
            rec=dict(step=i+1,tokens_each=tokens,control=stats[0],separate=stats[1],
                teacher_neg=teacher_neg,rollout_neg=roll_neg,combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW173_TRACE '+json.dumps(rec),flush=True)
    expected=[s+a.steps for s in cycle['optimizer_steps']]
    assert teacher_neg>0 and roll_neg>0
    for j,(m,opts) in enumerate(arms):
        assert steps(opts)==expected+([expected[0]] if j else [])
        m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    # Preserve the trained state before expensive independent audits.
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(ck,architecture='Raw173PreAudit',parent_sha256=sha,
        variants={name:dict(state=m.state_dict(),optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','separate'),arms)}),a.out.with_name('raw173-preaudit.pt'))
    # Calibration only: compare both arms with frozen starting model.
    cv={};fr=fresh(a.books,dm,rows);cr=calibration_words(cal)
    variants=[('raw172_control',parent),('control',arms[0][0]),('separate',arms[1][0])]
    for name,m in variants:
        cv[name]=dict(metrics=score(m,cal)['overall'],generation=gen_panel(m,cal),
            cert=audit(m,cr),event_ce=word_ce(m,cr))
    ref=cv['control'];new=cv['separate'];base=cv['raw172_control']
    selected='separate' if (new['metrics']['bpb']<=ref['metrics']['bpb']+.005 and
        new['generation']['repetition']<=ref['generation']['repetition']+.015 and
        new['cert']['top1']>=ref['cert']['top1'] and new['event_ce']<ref['event_ce']-.02) else 'control'
    if (cv[selected]['metrics']['bpb']>base['metrics']['bpb']+.005 or
        cv[selected]['generation']['repetition']>base['generation']['repetition']+.015):selected='raw172_control'
    print('RAW173_SELECT '+json.dumps(dict(selected=selected,cal={k:dict(bpb=v['metrics']['bpb'],
        repetition=v['generation']['repetition'],cert=v['cert'],event_ce=v['event_ce']) for k,v in cv.items()})),flush=True)
    results={}
    for name,m in variants:
        print('RAW173_MODEL '+name,flush=True)
        fixed=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        gen=gen_panel(m,[(r['context'],r['target'],r['book'],'dev') for r in rows],48)
        # Preserve retrieval ability as an independent regression gate.
        shared=oracle_panel(m,a.books,dm,lex)
        oracle=oracle_panel(m,a.books,dm,lex,dedicated=True) if hasattr(m,'memory173') else shared
        ce=word_ce(m,fr)
        for v in oracle.values():
            v['base_first_byte_top1']=v.pop('first_byte_top1');v['base_first_byte_bpb']=v.pop('first_byte_bpb')
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,generation=gen,oracle=oracle,shared_head=shared,event_ce=ce)
        print('RAW173_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte,
            generation_repetition=gen['repetition'],event_ce=ce,shared_read_top1=shared['native']['read_top1'],shared_stored_top1=shared['native']['stored_top1'],retrieval={k:v for k,v in oracle['native'].items() if not k.startswith('base_first_byte')})),flush=True)
        for v in gen['records'][:4]:print('RAW173_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    assert digest(a.parent)==sha
    future_panel={name:future_eval(m,rows,lex) for name,m in variants}
    print('RAW173_FUTURE '+json.dumps(future_panel),flush=True)
    payload=dict(ck,architecture='Raw173Diagnostic',parent_sha256=sha,promotion=False,
        native173=dict(selected=selected,variants={name:dict(state=m.state_dict(),
            optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','separate'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,future_panel=future_panel,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        optimizer_steps=[expected,expected+[expected[0]]],promotion=False),indent=2,allow_nan=False))
    print('RAW173_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,tokens_each=tokens,
        teacher_neg=teacher_neg,rollout_neg=roll_neg,optimizer_steps=[expected,expected+[expected[0]]],promotion=False)),flush=True)
if __name__=='__main__':main()
