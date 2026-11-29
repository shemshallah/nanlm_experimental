"""NaNCM complete-response listwise objective, diagnostic only.

Scores include the learned terminal byte and are exact sums of causal
log probabilities. Hard negatives are generated from TRAIN prompts before
optimization; the decoder never receives the reference or alternatives.
This pilot saves reports only, not a competing checkpoint.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import batch,EOT
from field106 import Chat106
from query112 import query_pairs
from memory111 import inspect
from beam112 import beam

def sequence_scores(model,rows):
    x,y,p=batch(rows);z=F.log_softmax(model(x,p),-1)
    mask=y!=-100
    selected=z.gather(-1,y.clamp_min(0)[...,None]).squeeze(-1)
    return selected.masked_fill(~mask,0.).sum(-1),mask.sum(-1)

def candidates(parent,pairs,width=4):
    groups=[]
    for a,b in pairs:
        for row,other in ((a,b),(b,a)):
            prompt,target,identity,category=row
            # Only TRAIN partition records may be passed to this function.
            assert all(int(hashlib.sha256(r[1][:-1]).hexdigest()[:8],16)%10!=0 for r in (row,other))
            dec=beam(parent,prompt,width,24)
            generated=[seq for seq,_,ended in dec if ended and seq!=target]
            answers=list(dict.fromkeys([target,other[1]]+generated))
            assert len(answers)>=2 and all(y.endswith(bytes([EOT])) and EOT not in y[:-1] for y in answers)
            groups.append([(prompt,y,identity,category) for y in answers])
    return groups

def objectives(model,groups,margin=.5):
    rows=[r for g in groups for r in g]
    scores,length=sequence_scores(model,rows)
    ce=[];pair=[];rank=[]
    offset=0
    for g in groups:
        s=scores[offset:offset+len(g)]
        n=length[offset:offset+len(g)]
        # Common gold CE for both arms; old per-byte pair contrast is the
        # matched baseline. New listwise score compares complete answers.
        ce.append(-s[0]/n[0])
        pair.append(F.softplus(.4+s[1]/n[1]-s[0]/n[0]))
        rank.append(torch.logsumexp(torch.cat((s[:1],s[1:]+margin)),0)-s[0])
        offset+=len(g)
    return tuple(torch.stack(v).mean() for v in (ce,pair,rank))

def selftest():
    class Stub(nn.Module):
        def __init__(self):
            super().__init__();self.logits=nn.Parameter(torch.zeros(256))
        def forward(self,x,p):return self.logits.expand(*x.shape,256)
    model=Stub()
    groups=[[(b'User: test',b'a'+bytes([EOT]),'',''),
             (b'User: test',b'b'+bytes([EOT]),'',''),
             (b'User: test',b'c'+bytes([EOT]),'','')]]
    scores,length=sequence_scores(model,groups[0])
    assert torch.all(length==2)
    torch.testing.assert_close(scores,torch.full((3,),-2*math.log(256.)))
    ce,pair,rank=objectives(model,groups,margin=0.)
    torch.testing.assert_close(rank,torch.tensor(math.log(3.)))
    rank.backward()
    assert model.logits.grad[97]<0 and model.logits.grad[98]>0 and model.logits.grad[99]>0
    assert abs(float(model.logits.grad[EOT]))<1e-6
    # Candidate set order beyond the correct response is immaterial.
    _,_,reordered=objectives(model,[groups[0][:1]+groups[0][1:][::-1]],margin=0.)
    torch.testing.assert_close(rank,reordered)
    print('whole-answer ranking: exact EOT-inclusive scores, normalized candidate competition, opposing gradients and ordering invariance passed',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--selftest',action='store_true');p.add_argument('--steps',type=int,default=32)
    a=p.parse_args();selftest()
    if a.selftest:return
    torch.set_num_threads(2);torch.manual_seed(11301)
    sha=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    parent=Chat106().eval().requires_grad_(False);parent.load_state_dict(ck['chat106'])
    train=query_pairs(11311,4,False)
    used={r[1][:-1].decode() for pair in train for r in pair}
    probe=query_pairs(11312,4,False,used)
    # Separate training-partition probe, no held-out model selection.
    assert not used&{r[1][:-1].decode() for pair in probe for r in pair}
    groups=candidates(parent,train)
    baseline=inspect(parent,probe)
    def probe_summary(m):
        return inspect(m,probe)
    print('RANK113_BASE '+json.dumps(baseline['overall']),flush=True)
    indices=np.random.default_rng(11313).integers(0,len(groups)//2,size=(a.steps,2))
    results={}
    for mode in ('per_byte_control','whole_answer'):
        model=Chat106().eval().requires_grad_(False);model.load_state_dict(ck['chat106'])
        params=dict(model.named_parameters())
        inherited=[[n for n in params if not any(k in n for k in ('97','99','100','103','106'))]]
        inherited.extend([[n for n in params if k in n] for k in ('97','99','100','103','106')])
        opt=torch.optim.AdamW([params[n] for n in inherited[0]],lr=.0001)
        for names in inherited[1:]:opt.add_param_group({'params':[params[n] for n in names]})
        opt.load_state_dict(ck['optimizer106'])
        initial_steps=[int(opt.state[params[names[0]]]['step']) for names in inherited]
        assert all(int(opt.state[params[n]]['step'])==s for names,s in zip(inherited,initial_steps) for n in names)
        for g in opt.param_groups:g['lr']=.0001
        with torch.no_grad():
            x,y,p=batch([g[0] for g in groups[:2]])
            assert torch.equal(model(x,p),parent(x,p))
        model.requires_grad_(True);trace=[]
        for i,ix in enumerate(indices):
            selected=[groups[2*j+k] for j in ix for k in (0,1)]
            opt.zero_grad(set_to_none=True)
            ce,pair,rank=objectives(model,selected)
            loss=ce+.3*(pair if mode=='per_byte_control' else rank)
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            if i in (0,a.steps-1):trace.append({'step':i+1,'ce':float(ce.detach()),'pair':float(pair.detach()),'rank':float(rank.detach())})
        assert all(int(opt.state[params[n]]['step'])==s+a.steps for names,s in zip(inherited,initial_steps) for n in names)
        model.eval().requires_grad_(False)
        report=probe_summary(model)
        results[mode]={'trace':trace,'probe':report,'optimizer_steps':initial_steps,'steps':a.steps}
        print('RANK113_ARM '+json.dumps({'mode':mode,'trace':trace,'probe':report['overall'],'by_category':report['by_category']},allow_nan=False),flush=True)
        # Deliberately discard transient parameters; no competing checkpoint.
        del model,opt
    assert hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps({'report_stage':'final','parent_sha256':sha,
         'training_pairs':len(train),'probe_pairs':len(probe),'candidate_counts':[len(g) for g in groups],
         'baseline':baseline,'results':results,'scope':'synthetic TRAIN partition only, matched short diagnostic, no weights saved or promotion'},indent=2,allow_nan=False))
if __name__=='__main__':main()
