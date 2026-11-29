"""v126 general-language continuation of the exact v125 model.
No architecture replacement, synthetic-only training or optimizer restart.
Train the inherited recurrent language core with full human instruction
records, natural multi-turn replay and relational retention. Freeze all
16 other optimizer groups, preserving their parameters and moments.
"""
import argparse, copy, json, math, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from field96 import EOT,batch,load_data
from field125 import Chat125
from train115 import digest,values
from train118 import recover_pairs
from train119 import natural,evaluate,human_eval,generate
from train125 import extractive,extract_eval
from curriculum125 import curriculum125
from curriculum124 import train_words124

TAGS=('97','99','100','103','106','112','115','116','117','118','119','120','122','123','124','125')
EXPECTED=[5888,5120,3584,3072,2560,1792,384,256,384,512,512,384,512,512,256,1024,1024]

def sample(rows,seed,n):
    rng=np.random.default_rng(seed)
    by={}
    for r in rows:by.setdefault(r[3],[]).append(r)
    for v in by.values():rng.shuffle(v)
    out=[]
    while len(out)<min(n,len(rows)):
        for k in sorted(by):
            if by[k] and len(out)<n:out.append(by[k].pop())
    return out

@torch.no_grad()
def score(net,rows):
    totals={}
    for i in range(0,len(rows),8):
        rr=rows[i:i+8];x,y,p=batch(rr);z=net(x,p).double()
        for j,r in enumerate(rr):
            m=y[j]>=0;v=z[j,m];target=y[j,m]
            rec=totals.setdefault(r[3],[0.,0,0,0])
            rec[0]+=float(F.cross_entropy(v,target,reduction='sum'))/math.log(2)
            rec[1]+=len(target);rec[2]+=int((v.argmax(-1)==target).sum())
            rec[3]+=int((v.topk(5).indices==target[:,None]).any(-1).sum())
    def fmt(a):
        return dict(bpb=a[0]/a[1],bytes=a[1],byte_top1=a[2]/a[1],byte_top5=a[3]/a[1])
    return dict(overall=fmt([sum(a[i] for a in totals.values()) for i in range(4)]),
                categories={k:fmt(v) for k,v in totals.items()})

@torch.no_grad()
def generations(net,rows):
    out=[]
    for p,y,key,cat in rows:
        raw,_=generate(net,p,128)
        b=raw.removesuffix(bytes([EOT]));grams=[b[i:i+4] for i in range(max(0,len(b)-3))]
        out.append(dict(prompt=p.decode(errors='replace'),reference=y[:-1].decode(errors='replace'),
            response=b.decode(errors='replace'),response_hex=raw.hex(),category=cat,
            eot=raw.endswith(bytes([EOT])),exact=raw==y,
            repeated_4gram=1-len(set(grams))/max(1,len(grams)) if grams else 0.))
    return out

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','parent-metrics','data','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=512);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(12601);rng=np.random.default_rng(12602)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    report=json.loads(a.parent_metrics.read_text())
    assert report['report_stage']=='final' and report['parent_sha256']==ck['parent_sha256']
    parent=Chat125().eval().requires_grad_(False);parent.scale125=1.;parent.load_state_dict(ck['chat125'])
    model=Chat125().eval().requires_grad_(False);model.scale125=1.;model.load_state_dict(ck['chat125'])
    params=dict(model.named_parameters())
    groups=[[n for n in params if not any(t in n for t in TAGS)]]
    groups.extend([[n for n in params if t in n] for t in TAGS])
    assert len(groups)==17 and sum(map(len,groups))==len(params)
    opt=torch.optim.AdamW([params[n] for n in groups[0]],lr=.0001)
    for names in groups[1:]:opt.add_param_group({'params':[params[n] for n in names]})
    opt.load_state_dict(ck['optimizer125'])
    for names,step in zip(groups,EXPECTED):
        assert all(int(opt.state[params[n]]['step'])==step for n in names)
    old=copy.deepcopy(opt.state_dict())
    assert all(torch.equal(v,model.state_dict()[n]) for n,v in parent.state_dict().items())
    core=[params[n] for n in groups[0]]
    for p in core:p.requires_grad_(True)
    opt.param_groups[0]['lr']=min(float(opt.param_groups[0]['lr']),.00015)
    train,dev,manifest=load_data(a.data);assert manifest['sha256']==ck['data_sha256']
    panels={k:recover_pairs(v['final']) for k,v in report['reports'].items()}
    heldout=set().union(*(values(v) for v in panels.values()))
    replay=curriculum125(12611,512,False,heldout,train_words124(train))
    panels['fresh126']=curriculum125(12607,64,True,heldout|values(replay))
    assert not values(replay)&(heldout|values(panels['fresh126']))
    nt=natural(train,12621,256);nd=natural(dev,12622,128)
    general=sample(dev,12623,256);gen=sample(dev,12624,24)
    assert not {r[2] for r in train+nt}&{r[2] for r in general+nd+gen}
    print('GENERAL126_DATA '+json.dumps(dict(train=len(train),dev=len(dev),natural_train=len(nt),
        natural_dev=len(nd),general_dev=len(general),replay_pairs=len(replay),
        train_categories=Counter(r[3] for r in train),lr=opt.param_groups[0]['lr'])),flush=True)
    before={'single':score(parent,general),'multi':score(parent,nd)}
    print('GENERAL126_BASE '+json.dumps(before),flush=True)
    # Stratified human samples plus full-corpus random examples, multi-turn
    # examples, and counterfactual replay. Teacher probabilities on replay
    # constrain drift of the inherited relationship field.
    buckets={}
    for r in train:buckets.setdefault(r[3],[]).append(r)
    cats=sorted(buckets);seen=set();total=0;trace=[]
    for i in range(a.steps):
        rr=[train[j] for j in rng.integers(len(train),size=4)]
        rr += [buckets[c][int(rng.integers(len(buckets[c])))] for c in rng.choice(cats,2)]
        rr += [nt[int(rng.integers(len(nt)))] for _ in range(2)]
        seen.update(r[2] for r in rr);x,y,p=batch(rr);z=model(x,p)
        ce=F.cross_entropy(z.transpose(1,2),y,ignore_index=-100)
        ra=list(replay[int(rng.integers(len(replay)))])
        rx,ry,rp=batch(ra);rz=model(rx,rp);mask=ry>=0
        with torch.no_grad():teacher=parent(rx,rp)[mask].double().softmax(-1)
        retain=F.kl_div(rz[mask].double().log_softmax(-1),teacher,reduction='batchmean')
        rce=F.cross_entropy(rz[mask],ry[mask])
        loss=ce+.25*rce+.5*retain
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward()
        assert all(p.grad is None for names in groups[1:] for n in names for p in [params[n]])
        torch.nn.utils.clip_grad_norm_(core,1.,error_if_nonfinite=True);opt.step()
        total+=int((y>=0).sum())
        if i==0 or (i+1)%64==0 or i+1==a.steps:
            tr=dict(step=i+1,ce=float(ce.detach()),replay_ce=float(rce.detach()),replay_kl=float(retain.detach()),unique=len(seen),bytes=total)
            trace.append(tr);print('GENERAL126_TRACE '+json.dumps(tr),flush=True)
    model.eval().requires_grad_(False)
    final=opt.state_dict()
    assert final['param_groups'][1:]==old['param_groups'][1:]
    for names,pg in zip(groups[1:],old['param_groups'][1:]):
        for n,pid in zip(names,pg['params']):
            assert torch.equal(params[n],parent.state_dict()[n])
            for k,v in old['state'][pid].items():
                w=final['state'][pid][k];assert torch.equal(v,w) if torch.is_tensor(v) else v==w
    assert all(int(opt.state[p]['step'])==EXPECTED[0]+a.steps for p in core)
    assert any(not torch.equal(params[n],parent.state_dict()[n]) for n in groups[0])
    with torch.no_grad():
        for row in general[:4]+nd[:4]+list(replay[0]):
            x,y,p=batch([row]);law=model(x,p).double().softmax(-1)
            st,an,q=model.prefill(row[0])
            for j,b in enumerate(row[1]):
                np.testing.assert_allclose(q,law[0,len(row[0])-1+j].numpy(),rtol=1e-4,atol=1e-6)
                assert np.isfinite(q).all() and abs(q.sum()-1)<1e-6
                st,q=model.advance(st,an,b)
    after={'single':score(model,general),'multi':score(model,nd)}
    print('GENERAL126_DEV '+json.dumps(after),flush=True)
    reports={}
    for label,rr in panels.items():
        b=report['reports'][label]['final'] if label in report['reports'] else evaluate(parent,rr)
        f=evaluate(model,rr);reports[label]=dict(baseline=b,final=f)
        print('GENERAL126_REPLAY '+json.dumps(dict(panel=label,baseline=b['overall'],final=f['overall'])),flush=True)
    ext={'baseline':extract_eval(parent,extractive(dev)[:64]),'final':extract_eval(model,extractive(dev)[:64])}
    raw={'baseline':generations(parent,gen),'final':generations(model,gen)}
    for i,(b,f) in enumerate(zip(raw['baseline'],raw['final'])):
        print('GENERAL126_GENERATION '+json.dumps(dict(i=i,category=f['category'],prompt=f['prompt'],reference=f['reference'],baseline=b['response'],final=f['response'],eot=f['eot'])),flush=True)
    checks={k:after[k]['overall']['bpb']<=before[k]['overall']['bpb']+1e-5 for k in before}
    checks.update({k:v['final']['overall']['exact']>=v['baseline']['overall']['exact'] for k,v in reports.items()})
    checks['extractive']=ext['final']['exact']>=ext['baseline']['exact']
    checks['causal_rollout']=checks['optimizer_history']=True
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(ck);payload.update(chat126=model.state_dict(),optimizer126=final,architecture='Chat125',
        parent_sha256=sha,additional_steps=a.steps,inherited_steps=EXPECTED,core_steps=EXPECTED[0]+a.steps)
    del payload['chat125'],payload['optimizer125']
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(report_stage='final',parent_sha256=sha,manifest=manifest,
        training=trace,general=dict(baseline=before,final=after),reports=reports,extractive=ext,
        raw_generation=raw,checks=checks,optimizer_groups=len(groups),promotion=False),indent=2,allow_nan=False))
    print('GENERAL126_FINAL '+json.dumps(dict(checks=checks,groups=len(groups),core_steps=EXPECTED[0]+a.steps)),flush=True)
if __name__=='__main__':main()
