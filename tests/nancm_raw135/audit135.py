"""Raw135: joint continuation of the existing signed recurrent word field.

No new parameters. Restore the unified Raw134 state and both Adam histories.
Train on expanded, hash-verified TRAIN books only. Match the original DEV
fixtures and additionally measure disjoint passages from the same DEV books.
Prefix loss sums the probability of all vocabulary words sharing the gold
first letter or two-letter prefix; it does not expose a target prefix as input.
"""
import argparse,copy,hashlib,json,re
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import batch
from field127 import Chat127
from audit128 import fixtures,run
from audit129 import corpus,Suffix
from audit130 import Gate
from audit131 import WORD,WordMix
from audit132 import ContextWords
from audit133 import Lexicon,NeuralWords,NeuralMix,calibrate,search_audit,HORIZON
from audit134 import Field134,word_panel,measure
from train115 import digest

def expanded(root,manifest,budget):
    eligible={r['book']:r for r in manifest if r['split']=='train'}
    per=max(1024,budget//len(eligible));chunks=[];records=[]
    for f in sorted(root.rglob('*.txt')):
        if f.stem not in eligible:continue
        rec=eligible.pop(f.stem);raw=f.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==rec['sha256']
        raw=re.sub(rb'\s+',b' ',raw)
        rng=np.random.default_rng(int(rec['sha256'][8:16],16))
        at=int(rng.integers(0,max(1,len(raw)-per+1)))
        part=raw[at:at+per];chunks.append(part)
        records.append(dict(book=f.stem,sha256=rec['sha256'],offset=at,bytes=len(part)))
    assert not eligible
    return chunks,records

def fresh_rows(root,original,manifest):
    sources={r['book']:r for r in manifest};out=[]
    for f in sorted(root.rglob('*.txt')):
        if f.stem not in sources:continue
        rec=sources.pop(f.stem);raw=f.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==rec['sha256']
        raw=re.sub(rb'\s+',b' ',raw)
        rng=np.random.default_rng(int(rec['sha256'][24:32],16))
        old=int(rec['offset'])
        for _ in range(128):
            at=int(rng.integers(256,len(raw)-128))
            if abs(at-old)>512:
                out.append((raw[at-256:at],raw[at:at+128],f.stem,'fresh_dev_passage'))
                break
    assert len(out)>40
    return out

def prefix_groups(lex,n):
    groups={}
    ids=[0]
    for w in lex.words:
        key=w[:n]
        if key not in groups:groups[key]=len(groups)+1
        ids.append(groups[key])
    return torch.tensor(ids),len(groups)+1

def prefix_loss(logits,y,group,size):
    prob=logits.softmax(-1)
    mass=torch.zeros((len(y),size),dtype=prob.dtype,device=prob.device)
    mass.scatter_add_(1,group.expand(len(y),-1),prob)
    gold=mass.gather(1,group[y][:,None]).squeeze(1)
    known=y!=0
    return -gold[known].clamp_min(1e-30).log().mean() if known.any() else logits.sum()*0.

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=8192);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(13501);rng=np.random.default_rng(13502)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw134';wc=ck['word_checkpoint']
    net=Chat127().eval().requires_grad_(False);net.load_state_dict(ck['chat_checkpoint']['chat127']);net.scale127=1.
    gate=Gate().eval().requires_grad_(False);gate.load_state_dict(ck['selector_checkpoint']['gate130'])
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    expert=Suffix(chunks);words=ContextWords(chunks);lex=Lexicon(chunks)
    assert lex.words==wc['words'] and lex.inputs==wc['inputs']
    more,em=expanded(a.books,tm,32000000)
    assert not {r['sha256'] for r in em}&{r['sha256'] for r in dm}
    oldx,oldy=lex.training(chunks);xx,yy=lex.training(more)
    print('RAW135_DATA '+json.dumps(dict(original_bytes=sum(map(len,chunks)),expanded_bytes=sum(map(len,more)),
        original_windows=len(oldy),expanded_windows=len(yy),train_books=len(em))),flush=True)
    old=Field134(len(lex.inputs),len(lex.words)).eval().requires_grad_(False)
    old.load_state_dict(wc['field134']);old.scale134=1.
    field=Field134(len(lex.inputs),len(lex.words))
    field.load_state_dict(wc['field134']);field.scale134=1.
    oldparams=[p for n,p in field.named_parameters() if '134' not in n]
    newparams=[p for n,p in field.named_parameters() if '134' in n]
    opt=torch.optim.AdamW(oldparams,lr=.002,weight_decay=.01)
    opt.add_param_group({'params':newparams,'lr':.001,'weight_decay':.01})
    opt.load_state_dict(wc['optimizer134'])
    expected=[wc['inherited_steps'],wc['additional_steps']]
    for group,step in zip(opt.param_groups,expected):
        assert all(int(opt.state[p]['step'])==step for p in group['params'])
    opt.param_groups[0]['lr']=.0005;opt.param_groups[1]['lr']=.0003
    cp=word_panel(lex,cal)
    dp=word_panel(lex,[(r['context'],r['target'],r['book'],'dev') for r in rows])
    fp=word_panel(lex,fresh_rows(a.books,rows,dm))
    with torch.no_grad():assert torch.equal(old(dp[0][:16]),field(dp[0][:16]))
    before={k:measure(old,p) for k,p in [('cal',cp),('dev',dp),('fresh',fp)]}
    print('RAW135_BASE '+json.dumps(before),flush=True)
    g1,s1=prefix_groups(lex,1);g2,s2=prefix_groups(lex,2)
    trace=[]
    for i in range(a.steps):
        ix=rng.integers(len(yy),size=96);rx=rng.integers(len(oldy),size=32)
        x=torch.from_numpy(np.concatenate((xx[ix],oldx[rx]))).long()
        y=torch.from_numpy(np.concatenate((yy[ix],oldy[rx]))).long()
        z=field(x)
        ce=F.cross_entropy(z,y)
        p1=prefix_loss(z,y,g1,s1);p2=prefix_loss(z,y,g2,s2)
        with torch.no_grad():teacher=old(x[96:]).softmax(-1)
        retain=F.kl_div(z[96:].log_softmax(-1),teacher,reduction='batchmean')
        loss=ce+.12*p1+.08*p2+.04*retain
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(field.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i==0 or (i+1)%512==0 or i+1==a.steps:
            item=dict(step=i+1,ce=float(ce.detach()),prefix1=float(p1.detach()),prefix2=float(p2.detach()),retain=float(retain.detach()))
            trace.append(item);print('RAW135_TRACE '+json.dumps(item),flush=True)
    field.eval().requires_grad_(False)
    after=opt.state_dict()
    for group,step in zip(opt.param_groups,expected):
        assert all(int(opt.state[p]['step'])==step+a.steps for p in group['params'])
    final={k:measure(field,p) for k,p in [('cal',cp),('dev',dp),('fresh',fp)]}
    print('RAW135_WORD '+json.dumps(dict(baseline=before,final=final)),flush=True)
    w131=wc['weight131'];oldweight=wc['weight134']
    oldlearn=NeuralWords(lex,old);learn=NeuralWords(lex,field)
    prior=WordMix(net,expert,gate,words,w131)
    baseline=NeuralMix(net,expert,gate,words,w131,oldlearn,oldweight)
    weight,grid=calibrate(prior,learn,cal)
    model=NeuralMix(net,expert,gate,words,w131,learn,weight)
    with torch.no_grad():
        for r in rows[:5]:
            p=r['context'];y=r['target'][:24];x,t,n=batch([(p,y,'','')])
            law=model(x,n).double().softmax(-1);st,an,q=model.prefill(p)
            for j,b in enumerate(y):
                np.testing.assert_allclose(q,law[0,len(p)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and abs(q.sum()-1)<1e-6
                st,q=model.advance(st,an,b)
        chat=[(b'User: What is the color of grass?\nAssistant: ',b'Green.','a','chat'),
              (b'User: A=red B=blue. Return B.\nAssistant: ',b'blue','b','chat')]
        x,y,p=batch(chat);assert torch.equal(model(x,p),baseline(x,p))
    results={}
    for label,m in [('attention134',baseline),('joint135',model)]:
        print('RAW135_MODEL '+label,flush=True);results[label]=run(m,rows)
    search=search_audit(model,words,learn,rows)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(ck);payload.update(architecture='Raw135',parent_sha256=sha,
        word_checkpoint=dict(field134=field.state_dict(),optimizer134=after,words=lex.words,inputs=lex.inputs,
            weight131=w131,weight134=weight,inherited_steps=expected[0]+a.steps,additional_steps=expected[1]+a.steps))
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,weight=weight,grid=grid,trace=trace,
        word=dict(baseline=before,final=final),results=results,search=search,train_manifest=tm,
        expanded_manifest=em,dev_manifest=dm,causal_parity=True,chat_fixture_exact=True,optimizer_history=True,
        promotion=False),indent=2,allow_nan=False))
    print('RAW135_FINAL '+json.dumps(dict(weight=weight,steps=a.steps,optimizer_steps=[v+a.steps for v in expected],
        causal_parity=True,chat_fixture_exact=True)),flush=True)
if __name__=='__main__':main()
