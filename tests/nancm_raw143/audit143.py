"""Raw143: factorized conditional answer ranking and extraction admission.
Continue Raw140's learned ranker and optimizer moments; fit a separate
admission correction on naturally distributed TRAIN examples. Keep the
Raw135 language checkpoint unchanged while evaluating this component.
"""
import argparse,json,math,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import EOT,batch,load_data
from field127 import Chat127
from audit128 import fixtures
from audit129 import corpus,Suffix
from audit130 import Gate
from audit132 import ContextWords
from audit133 import Lexicon,NeuralWords,NeuralMix
from audit134 import Field134
from audit140 import Spans,Ranker,Transport,parts,examples,expanded_context_data,ranking,fit_alpha
from train115 import digest
from train126 import sample,score,generations
from train119 import natural,evaluate
from train118 import recover_pairs

class Factorized(nn.Module):
    def __init__(self,rank):
        super().__init__()
        self.rank=rank
        self.teacher=copy.deepcopy(rank).eval().requires_grad_(False)
        self.admit=nn.Sequential(nn.Linear(77,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.admit[-1].weight);nn.init.zeros_(self.admit[-1].bias)
        self.enabled=True
    def gate(self,x):
        with torch.no_grad():
            z=self.teacher(x)
            odds=torch.logsumexp(z[1:],0)-z[0]
            f=torch.cat((x[0],x[1:].mean(0),x[1:].amax(0),odds.reshape(1),
                x.new_tensor([math.log(len(x)-1)/8.])))
        return odds+self.admit(f).squeeze()
    def forward(self,x):
        if not self.enabled:return self.teacher(x)
        odds=self.gate(x)
        conditional=self.rank(x[1:]).log_softmax(0)
        return torch.cat((F.logsigmoid(-odds).reshape(1),F.logsigmoid(odds)+conditional))

@torch.no_grad()
def detailed(model,rows):
    base=ranking(model,rows);hits=top1=top5=0;ce=0.;brier=0.;admit=0
    for *_,f,idx in rows:
        z=model(f);q=z.softmax(0);p=float(1-q[0]);yes=idx>0
        brier+=(p-float(yes))**2;admit+=p>=.5
        if yes:
            hits+=1
            rank=z[1:].argsort(descending=True)[:5].tolist()
            top1+=int(rank[0]==idx-1);top5+=int(idx-1 in rank)
            ce+=float(-z[1:].log_softmax(0)[idx-1])
    return dict(**base,conditional_n=hits,conditional_top1=top1,conditional_top5=top5,
        conditional_ce=ce/max(1,hits),admission_brier=brier/len(rows),admitted=admit)

def preflight143():
    torch.manual_seed(14300)
    rank=Ranker().eval();model=Factorized(rank)
    f=torch.randn(17,25)
    torch.testing.assert_close(rank(f).softmax(0),model(f).softmax(0),atol=2e-7,rtol=2e-6)
    model.enabled=False;assert torch.equal(model(f),rank(f));model.enabled=True
    loss=-model.rank(f[1:]).log_softmax(0)[3]+F.softplus(-model.gate(f))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in list(model.rank.parameters())+list(model.admit.parameters()))
    assert all(p.grad is None for p in model.teacher.parameters())
    print('RAW143_PREFLIGHT '+json.dumps(dict(initial_probability_parity=True,exact_bypass=True,gradient=True)),flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','span-parent','books','data','replay-report','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=2048);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(14301);preflight143();torch.manual_seed(14301)
    rng=np.random.default_rng(14302);sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    wc=ck['word_checkpoint'];assert ck['architecture']=='Raw135'
    net=Chat127().eval().requires_grad_(False);net.load_state_dict(ck['chat_checkpoint']['chat127']);net.scale127=1.
    gate=Gate().eval().requires_grad_(False);gate.load_state_dict(ck['selector_checkpoint']['gate130'])
    rawrows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==wc['words'] and lex.inputs==wc['inputs']
    field=Field134(len(lex.inputs),len(lex.words)).eval().requires_grad_(False)
    field.load_state_dict(wc['field134']);field.scale134=1.
    base=NeuralMix(net,Suffix(chunks),gate,ContextWords(chunks),wc['weight131'],NeuralWords(lex,field),wc['weight134'])
    train,dev,manifest=load_data(a.data);assert manifest['sha256']==ck['chat_checkpoint']['data_sha256']
    # Split TRAIN by normalized context, not answer or category. Exclude
    # context duplicates across the original instruction-based split.
    def key(p):return b' '.join(parts(p)[1].lower().split())
    et,ed=expanded_context_data(a.data)
    # Exclude even contexts from the original short held-out set.
    dev_context={key(p) for p,*_ in dev+ed if parts(p) is not None}
    dev_keys={r[2] for r in dev+ed}
    tr=[r for r in et if key(r[0]) not in dev_context and r[2] not in dev_keys]
    print('RAW143_ELIGIBLE '+json.dumps(dict(expanded_train=len(et),expanded_dev=len(ed),eligible_train=len(tr),
        original_context_dev=sum(parts(r[0]) is not None for r in dev))),flush=True)
    import hashlib
    group=lambda r:int(hashlib.sha256(key(r[0])).hexdigest()[:8],16)%5
    sp=Spans(lex,field)
    fit=examples(sample([r for r in tr if group(r)!=0],14003,768),sp)
    cal=examples(sample([r for r in tr if group(r)==0],14004,128),sp)
    hold=examples(sample(ed,14006,128),sp)
    print('RAW143_SPLIT '+json.dumps(dict(fit=len(fit),cal=len(cal),hold=len(hold))),flush=True)
    assert len(fit)>100 and len(cal)>20 and len(hold)>20
    assert not {key(r[0]) for r in fit}&{key(r[0]) for r in cal}
    assert not {key(r[0]) for r in fit+cal}&{key(r[0]) for r in hold}
    parent=torch.load(a.span_parent,map_location='cpu',weights_only=True)
    assert parent['parent_sha256']==sha
    ranker=Ranker();ranker.load_state_dict(parent['ranker140'])
    model143=Factorized(ranker)
    opt=torch.optim.AdamW(ranker.parameters(),lr=.002)
    opt.load_state_dict(parent['optimizer140'])
    assert all(int(opt.state[p]['step'])==parent['steps'] for p in ranker.parameters())
    opt.param_groups[0]['lr']=.0005
    opt.add_param_group({'params':model143.admit.parameters(),'lr':.001,'weight_decay':.01})
    positives=[r for r in fit if r[-1]>0];assert len(positives)>30
    before={k:detailed(model143.teacher,r) for k,r in [('cal',cal),('dev',hold)]}
    print('RAW143_BASE '+json.dumps(before),flush=True)
    trace=[]
    for i in range(a.steps):
        # Conditional ranking uses positive examples only. Admission is
        # learned from the original natural prevalence, never oversampled.
        pos=[positives[j] for j in rng.integers(len(positives),size=8)]
        natural_rows=[fit[j] for j in rng.integers(len(fit),size=16)]
        cond=torch.stack([-ranker(r[-2][1:]).log_softmax(0)[r[-1]-1] for r in pos]).mean()
        admission=torch.stack([F.binary_cross_entropy_with_logits(model143.gate(r[-2]),r[-2].new_tensor(float(r[-1]>0))) for r in natural_rows]).mean()
        loss=cond+admission
        opt.zero_grad();assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(list(ranker.parameters())+list(model143.admit.parameters()),1.,error_if_nonfinite=True);opt.step()
        if i==0 or (i+1)%256==0:
            rec=dict(step=i+1,conditional=float(cond.detach()),admission=float(admission.detach()))
            trace.append(rec);print('RAW143_TRACE '+json.dumps(rec),flush=True)
    model143.eval().requires_grad_(False)
    assert all(int(opt.state[p]['step'])==parent['steps']+a.steps for p in ranker.parameters())
    assert all(int(opt.state[p]['step'])==a.steps for p in model143.admit.parameters())
    results=dict(baseline=before,final={k:detailed(model143,r) for k,r in [('cal',cal),('dev',hold)]})
    print('RAW143_RANK '+json.dumps(results),flush=True)
    inherited=Transport(base,sp,model143.teacher,parent['alpha'])
    model=Transport(base,sp,model143,0.)
    alpha,grid=fit_alpha(model,cal);model.alpha=alpha
    with torch.no_grad():
        for r in hold[:5]:
            p,t=r[:2];x,y,n=batch([(p,t[:24],'','')]);model.alpha=0.
            assert torch.equal(model(x,n),base(x,n));model.alpha=alpha
            law=model(x,n).double().softmax(-1);st,an,q=model.prefill(p)
            for j,b in enumerate(t[:24]):
                np.testing.assert_allclose(q,law[0,len(p)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and abs(q.sum()-1)<1e-6
                st,q=model.advance(st,an,b)
        for r in rawrows[:5]:
            x,y,n=batch([(r['context'],r['target'][:24],'','')]);assert torch.equal(model(x,n),base(x,n))
    general=sample(dev,12623,256);nd=natural(dev,12622,128);gen=sample(dev,12624,24)
    context=[r[:4] for r in hold];ctx_gen=sample(context,14005,48)
    human={}
    for label,m in [('inherited',base),('span140',inherited),('factor143',model)]:
        result=dict(single=score(m,general),multi=score(m,nd),context=score(m,context),
                    generation=generations(m,gen),context_generation=generations(m,ctx_gen),extractive_generation=generations(m,[r[:4] for r in hold if r[-1]>0]))
        human[label]=result
        print('RAW143_HUMAN '+json.dumps(dict(label=label,**{k:result[k]['overall'] for k in ('single','multi','context')},
            generation={k:dict(n=len(result[k]),exact=sum(r['exact'] for r in result[k]),eot=sum(r['eot'] for r in result[k]),
                repeat=float(np.mean([r['repeated_4gram'] for r in result[k]]))) for k in ('generation','context_generation','extractive_generation')})),flush=True)
        for r in result['context_generation'][:8]:print('RAW143_GENERATION '+json.dumps(dict(label=label,**r)),flush=True)
    report=json.loads(a.replay_report.read_text())
    panels={k:recover_pairs(v['final']) for k,v in report['relational'].items()}
    rel={}
    for name,pairs in panels.items():
        # For panels without the span syntax, the complete probability
        # law is identical by construction, not merely matched accuracy.
        active=any(parts(r[0]) is not None for pair in pairs for r in pair)
        if active:
            b=evaluate(inherited,pairs);f=evaluate(model,pairs)
            rel[name]=dict(baseline=b['overall'],final=f['overall'])
        else:rel[name]=dict(exact_bypass=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(ranker143=model143.state_dict(),optimizer143=opt.state_dict(),alpha=alpha,
        parent_sha256=sha,span_parent_sha256=digest(a.span_parent),optimizer_steps=[parent['steps']+a.steps,a.steps]),a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,ranking=results,alpha=alpha,grid=grid,trace=trace,
        human=human,relational=rel,raw_exact=True,causal_parity=True,promotion=False),indent=2,allow_nan=False))
    print('RAW143_FINAL '+json.dumps(dict(alpha=alpha,raw_exact=True,causal_parity=True)),flush=True)
if __name__=='__main__':main()
