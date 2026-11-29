"""Raw150: joint differentiable word/spelling/return field continuation.
Restore all six existing field AdamW groups (4+1+1), update jointly.
Frozen native chat/selector paths remain exact. No TEST data access.
"""
import argparse,copy,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import batch
from audit128 import fixtures,run,word_search
from audit129 import corpus,Suffix
from audit132 import ContextWords
from audit133 import Lexicon
from audit135 import expanded,prefix_groups,prefix_loss
from audit137 import bounded_search
from audit148 import Subword,spelling,recover
from audit149 import ReturnField,Training,make,panel,cal_score
from train115 import digest

def restore(ck,lex,expert,words):
    _,args,learn=recover(dict(ck,architecture='Raw145'),lex,expert,words)
    sub=Subword().eval();sub.load_state_dict(ck['subword148']['state'])
    ret=ReturnField().eval();ret.load_state_dict(ck['return149']['state'])
    return args,learn,sub,ret

def optimizers(ck,field,sub,ret):
    wc=ck['word_checkpoint']
    groups=[
        [p for n,p in field.named_parameters() if not any(k in n for k in ('134','142','145'))],
        [p for n,p in field.named_parameters() if '134' in n],
        [field.position142],
        [p for n,p in field.named_parameters() if '145' in n]]
    assert len({id(p) for g in groups for p in g})==len(list(field.parameters()))
    opt=torch.optim.AdamW([{'params':g} for g in groups],lr=.0001)
    opt.load_state_dict(wc['optimizer145'])
    os=torch.optim.AdamW(sub.parameters(),lr=.0001);os.load_state_dict(ck['subword148']['optimizer'])
    ore=torch.optim.AdamW(ret.parameters(),lr=.0001);ore.load_state_dict(ck['return149']['optimizer'])
    opts=[opt,os,ore]
    expected=wc['optimizer_steps']+[ck['subword148']['steps'],ck['return149']['steps']]
    rates=[.00010,.00008,.00008,.00015,.00025,.00020]
    flat=[(o,g) for o in opts for g in o.param_groups]
    assert len(flat)==len(expected)==len(rates)
    for (o,g),n,lr in zip(flat,expected,rates):
        assert all(int(o.state[p]['step'])==n for p in g['params'])
        g['lr']=lr
    return opts,expected

def tensors(learn,raws):
    hh=[];bb=[];xx=[]
    for raw in raws:
        h,p=learn.state(raw)
        boundary=raw[:-len(p)] if p else raw
        hh.append(h);bb.append(spelling(boundary));xx.append(spelling(raw))
    return tuple(torch.tensor(v) for v in (hh,bb,xx))

def joint(field,sub,ret,t,scale):
    h,b,x=t
    z=field(h)
    local=sub.gru(sub.embed(b))[0][:,-1]
    w=z+scale*F.linear(ret(local),field.read.weight)
    ctx=w.softmax(-1)@field.read.weight
    return w,sub(x,ctx)

def byte_sample(chunks,rng,n):
    raw=[];gold=[]
    for _ in range(n):
        c=chunks[int(rng.integers(len(chunks)))];at=int(rng.integers(64,len(c)))
        raw.append(c[max(0,at-int(rng.choice([64,256,512]))):at]);gold.append(c[at])
    return raw,torch.tensor(gold)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=2048);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(15000);rng=np.random.default_rng(15001)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw149'
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    assert {v['sha256'] for v in em}<={v['sha256'] for v in tm if v['split']=='train'}
    lex=Lexicon(chunks);expert=Suffix(chunks);words=ContextWords(chunks)
    pargs,pl,ps,pr=restore(ck,lex,expert,words)
    ps.requires_grad_(False);pr.requires_grad_(False)
    args,learn,sub,ret=restore(ck,lex,expert,words)
    field=learn.field.requires_grad_(True);sub.requires_grad_(True);ret.requires_grad_(True)
    opts,expected=optimizers(ck,field,sub,ret)
    scale=ck['return149']['scale'];assert scale>0
    strength=ck['recurrence144']['strength'];weight=ck['subword148']['weight']
    parent,pword=make(pargs,pl,ps,pr,scale,strength,weight)
    start,_=make(args,learn,sub,ret,scale,strength,weight)
    with torch.no_grad():
        r=rows[0];x,y,n=batch([(r['context'],r['target'][:16],'','')])
        assert torch.equal(start(x,n),parent(x,n))
    del start
    train=Training(more);replay=Training(chunks)
    g1,s1=prefix_groups(lex,1);g2,s2=prefix_groups(lex,2)
    print('RAW150_DATA '+json.dumps(dict(train_bytes=sum(map(len,more)),books=len(more),optimizer_steps=expected)),flush=True)
    trace=[]
    for i in range(a.steps):
        source=train if i%4 else replay
        raw,y=source.sample(rng,lex,48)
        br,by=byte_sample(more if i%4 else chunks,rng,48)
        tw=tensors(learn,raw);tb=tensors(learn,br)
        wz,bz=joint(field,sub,ret,tw,scale)
        _,bb=joint(field,sub,ret,tb,scale)
        # At a word boundary, the byte target is the first literal byte.
        first=torch.tensor([lex.words[int(v)-1][0] if v else 0 for v in y])
        known=y!=0
        firstloss=F.cross_entropy(bz[known],first[known]) if known.any() else bz.sum()*0.
        wc=F.cross_entropy(wz,y);bc=F.cross_entropy(bb,by)
        with torch.no_grad():
            pw,pb=joint(pl.field,ps,pr,tw,scale)
            _,pbb=joint(pl.field,ps,pr,tb,scale)
        keep=F.kl_div(wz.log_softmax(-1),pw.softmax(-1),reduction='batchmean')+F.kl_div(bb.log_softmax(-1),pbb.softmax(-1),reduction='batchmean')
        loss=wc+bc+.25*firstloss+.12*prefix_loss(wz,y,g1,s1)+.08*prefix_loss(wz,y,g2,s2)+.12*keep
        for o in opts:o.zero_grad(set_to_none=True)
        assert torch.isfinite(loss);loss.backward()
        params=list(field.parameters())+list(sub.parameters())+list(ret.parameters())
        if i==0:
            for module in (field,sub,ret):
                assert any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters())
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        for o in opts:o.step()
        if i==0 or (i+1)%256==0 or i+1==a.steps:
            rec=dict(step=i+1,word_ce=float(wc.detach()),byte_ce=float(bc.detach()),first=float(firstloss.detach()),retain=float(keep.detach()))
            trace.append(rec);print('RAW150_TRACE '+json.dumps(rec),flush=True)
    actual=[]
    for o in opts:
        for g in o.param_groups:
            steps={int(o.state[p]['step']) for p in g['params']}
            assert len(steps)==1;actual.append(steps.pop())
    assert actual==[v+a.steps for v in expected],(actual,expected)
    for module in (field,sub,ret):module.eval().requires_grad_(False)
    # Keep inherited transport coefficients for a clean continuation comparison.
    model,rw=make(args,learn,sub,ret,scale,strength,weight)
    baseline_cal=cal_score(parent,cal);candidate_cal=cal_score(model,cal)
    print('RAW150_CAL '+json.dumps(dict(parent=baseline_cal,candidate=candidate_cal)),flush=True)
    with torch.no_grad():
        for r in rows[:5]:
            h=r['context'];t=r['target'][:32];x,y,n=batch([(h,t,'','')])
            law=model(x,n).double().softmax(-1);st,an,q=model.prefill(h)
            for j,b in enumerate(t):
                np.testing.assert_allclose(q,law[0,len(h)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-6
                st,q=model.advance(st,an,b)
        x,y,n=batch([(b'User: Color?\\nAssistant: ',b'Blue.','a','chat')])
        assert torch.equal(model(x,n),parent(x,n))
    controls={}
    for label,l,s,r in [('raw149',pl,ps,pr),('joint150',learn,sub,ret)]:
        controls[label]=panel(l,s,r,[(v['context'],v['target'],v['book'],'dev') for v in rows])
    print('RAW150_CONTROL '+json.dumps(controls),flush=True)
    results={};cert={}
    for label,m,l in [('raw149',parent,pword),('joint150',model,rw)]:
        results[label]=run(m,rows)
        rec=[]
        for r in rows:
            h=r['context'];seed=set(word_search(m,h))|set(words.candidates(h,32))|set(l.candidates(h,32))
            f=bounded_search(m,h,budget=1024,seed=sorted(seed));rank=f['words']
            rec.append(dict(book=r['book'],target=r['word'].decode(),known=r['word'] in lex.ids,
                certified=bool(f['certified']),top1=bool(rank and rank[0]==r['word']),top5=r['word'] in rank))
        cert[label]=dict(n=len(rec),records=rec,summary={k:sum(v[k] for v in rec) for k in ('certified','top1','top5')})
        print('RAW150_CERT '+json.dumps(dict(model=label,**cert[label]['summary'])),flush=True)
    assert digest(a.parent)==sha
    payload=dict(ck)
    payload.update(architecture='Raw150',parent_sha256=sha,promotion=False,
        word_checkpoint=dict(ck['word_checkpoint'],field145=field.state_dict(),optimizer145=opts[0].state_dict(),optimizer_steps=actual[:4]),
        subword148=dict(ck['subword148'],state=sub.state_dict(),optimizer=opts[1].state_dict(),steps=actual[4]),
        return149=dict(ck['return149'],state=ret.state_dict(),optimizer=opts[2].state_dict(),steps=actual[5]))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,optimizer_steps=actual,trace=trace,controls=controls,
        calibration=dict(parent=baseline_cal,candidate=candidate_cal),results=results,certified=cert,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal_parity=True,chat_exact=True,promotion=False),indent=2,allow_nan=False))
    print('RAW150_FINAL '+json.dumps(dict(steps=a.steps,optimizer_steps=actual,promotion=False)),flush=True)
if __name__=='__main__':main()
