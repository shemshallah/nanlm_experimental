"""Fit a seven-parameter neutral-source contrast gain on TRAIN only.
Compare two fixed-strength controls and the learned gain on held-out data.
All fourteen inherited optimizer histories remain unchanged.
"""
import argparse,copy,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import EOT,batch,load_data
from field118 import Chat118
from field122 import Chat122
from field123 import Chat123
from train115 import digest,values
from train117 import vary
from train118 import recover_pairs
from train119 import cache,natural,evaluate,human_eval
from curriculum116 import pairs116
from query112 import query_pairs
from memory111 import build_pairs

@torch.no_grad()
def source_likelihood(ids,valid,hazard,y):
    # For each possible starting source position, marginal source-only
    # probability of emitting the entire reference including EOT.
    n=ids.shape[1];pos=torch.arange(n)[None]
    mass=torch.ones_like(ids,dtype=torch.double)*valid
    out=torch.zeros_like(mass)
    for j in range(y.shape[1]):
        t=y[:,j,None];at=(pos+j).expand_as(ids)
        ix=at.clamp_max(n-1)
        active=(at<n)&valid.gather(-1,ix)
        h=hazard.gather(-1,ix)
        if j==0:h=torch.zeros_like(h)
        stop=torch.where(active,h,torch.ones_like(h))
        out=torch.where(t==EOT,mass*stop,out)
        emit=active&(ids.gather(-1,ix)==t)
        mass=mass*emit*(1-h)
    return out

@torch.no_grad()
def cache123(model,free,rows,retrieval,opposites=None):
    p=cache(free,rows,retrieval)
    acc={k:[] for k in ('latent','neutral','history','active','lf','source','length','pos','negpos')}
    for i in range(0,len(rows),8):
        d={k:v[i:i+8] for k,v in p.items()}
        ids,valid,y,q=d['ids'],d['valid'],d['y'],d['q']
        latent=model.start119(d['anchor'],d['path'],ids,q[:,0])
        neutral,history,active=model.neutral123(ids,valid)
        hz=model.hazards119(d['keys'],ids,valid)
        src=source_likelihood(ids,valid,hz,y)
        lf=(q.gather(-1,y.clamp_min(0)[...,None]).squeeze(-1).clamp_min(1e-300).log()*(y>=0)).sum(-1)
        neg=torch.tensor([r[0].find(o[1][:-1]) for r,o in zip(rows[i:i+8],opposites[i:i+8])]) if retrieval else torch.full((len(y),),-1)
        if retrieval:assert (neg>=0).all()
        v=dict(latent=latent,neutral=neutral,history=history,active=active,lf=lf,source=src,
               length=(y>=0).sum(-1),pos=d['pos'],negpos=neg)
        for k,t in v.items():acc[k].append(t)
    return {k:torch.cat(v) for k,v in acc.items()}

def logprob(path,lf,source):
    prior=path.sum(-1)
    sp=(path[:,:-1]*source).sum(-1)
    return torch.logaddexp((1-prior).clamp_min(1e-300).log()+lf,sp.clamp_min(1e-300).log())

def objective(model,pack,ix,retrieval):
    d={k:v[ix] for k,v in pack.items()}
    new=model.adjust123(d['latent'],d['neutral'],d['history'],d['active'])
    ce=-(logprob(new,d['lf'],d['source'])/d['length']).mean()
    strength=model.strength123(model.features123(d['latent'],d['neutral'],d['history']))
    if retrieval:
        old=d['latent'][:,:-1];p=new[:,:-1]
        # Opposite-answer preference, including the worse member of each
        # pair. Train only on known TRAIN source addresses.
        good=p.gather(-1,d['pos'][:,None]).clamp_min(1e-300).log()
        bad=p.gather(-1,d['negpos'][:,None]).clamp_min(1e-300).log()
        opposed=F.softplus(1.-(good-bad).reshape(-1,2).min(-1).values).mean()
    else:opposed=ce*0.
    return ce,opposed,strength.mean()

@torch.no_grad()
def source_stats(model,pairs):
    ranks=[];margins=[];both=[];wrong=0
    for a,b in pairs:
        pair=[]
        for r,o in ((a,b),(b,a)):
            st,an,q=model.prefill(r[0]);p=st[1][0,:-1]
            pos=r[0].find(r[1][:-1]);neg=r[0].find(o[1][:-1])
            assert pos>=0 and neg>=0
            ranks.append(int((p>p[pos]).sum())+1)
            margin=float((p[pos].clamp_min(1e-300).log()-p[neg].clamp_min(1e-300).log())/math.log(2.))
            margins.append(margin);pair.append(margin>0)
        both.append(all(pair))
    return dict(address_top1=sum(r==1 for r in ranks),address_top5=sum(r<=5 for r in ranks),
                both_preferences=sum(both),mean_margin_bits=float(np.mean(margins)))

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','parent-metrics','data','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=256);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(12301)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    m=json.loads(a.parent_metrics.read_text());assert m['report_stage']=='final' and m['parent_sha256']==ck['parent_sha256']
    parent=Chat122().eval().requires_grad_(False);parent.scale122=0.;parent.load_state_dict(ck['chat122'])
    free=Chat118().eval().requires_grad_(False);free.scale118=1.
    extra=free.load_state_dict(ck['chat122'],strict=False)
    assert not extra.missing_keys and all(any(s in n for s in ('119','120','122')) for n in extra.unexpected_keys)
    model=Chat123().eval().requires_grad_(False)
    missing=model.load_state_dict(ck['chat122'],strict=False)
    assert not missing.unexpected_keys and set(missing.missing_keys)=={'gain123.weight','gain123.bias'}
    model.cache123={}
    params=dict(model.named_parameters());tags=('97','99','100','103','106','112','115','116','117','118','119','120','122')
    groups=[[n for n in params if not any(k in n for k in tags+('123',))]]
    groups.extend([[n for n in params if k in n] for k in tags])
    opt=torch.optim.AdamW([params[n] for n in groups[0]],lr=.0001)
    for names in groups[1:]:opt.add_param_group({'params':[params[n] for n in names]})
    opt.load_state_dict(ck['optimizer122'])
    expected=[5888,5120,3584,3072,2560,1792,384,256,384,512,512,384,512,512]
    for names,s in zip(groups,expected):
        assert all(int(opt.state[params[n]]['step'])==s for n in names)
        for n in names:
            for k in ('exp_avg','exp_avg_sq'):assert opt.state[params[n]][k].shape==params[n].shape
    old=copy.deepcopy(opt.state_dict());fresh=list(model.gain123.parameters())
    opt.add_param_group({'params':fresh,'lr':.005,'weight_decay':.01})
    panels={k:recover_pairs(v['baseline']) for k,v in m['reports'].items()}
    heldout=set().union(*(values(v) for v in panels.values()))
    train=vary(pairs116(12311,24,False)+query_pairs(12312,16,False)+build_pairs(12313,12,False),12314,heldout,False)
    panels['fresh123']=vary(pairs116(12307,8,True),12308,heldout|values(train),True)
    assert not values(train)&(heldout|values(panels['fresh123']))
    rt,dev,manifest=load_data(a.data);assert manifest['sha256']==ck['data_sha256']
    nt=natural(rt,12321,128)
    nd={'matched':natural(dev,11922,64),'fresh123':natural(dev,12322,64)}
    assert not {r[2] for r in nt}&{r[2] for rr in nd.values() for r in rr}
    human=[r for r in dev if b'\nUser: ' not in r[0]][:128];assert len(human)==128
    def parity():
        with torch.no_grad():
            for i in range(0,len(human),8):
                x,y,p=batch(human[i:i+8]);assert torch.equal(model(x,p),parent(x,p))
    parity()
    rows=[r for pair in train for r in pair];opp=[r for a0,b0 in train for r in (b0,a0)]
    rp=cache123(model,free,rows,True,opp);hp=cache123(model,free,nt,False)
    def check(pack,rr,net,corrected):
        with torch.no_grad():
            for i,r in enumerate(rr[:8]):
                d={k:v[i:i+1] for k,v in pack.items()}
                path=d['latent']
                if corrected:path=model.adjust123(path,d['neutral'],d['history'],d['active'])
                x,y,p=batch([r]);z=net(x,p).double()
                actual=-F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction='sum')
                torch.testing.assert_close(logprob(path,d['lf'],d['source'])[0],actual,rtol=1e-5,atol=2e-4)
    check(rp,rows,parent,False);check(hp,nt,parent,False)
    model.scale123=1.;model.gain123.requires_grad_(True)
    rng=np.random.default_rng(12315);trace=[]
    for i in range(a.steps):
        chosen=rng.integers(0,len(train),size=16)
        ri=torch.tensor(np.stack((2*chosen,2*chosen+1),-1).reshape(-1))
        hi=torch.tensor(rng.integers(0,len(nt),size=32))
        rc,op,rg=objective(model,rp,ri,True);hc,_,hg=objective(model,hp,hi,False)
        loss=rc+.4*op+hc+.01*(rg.square()+hg.square())
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(fresh,1.,error_if_nonfinite=True);opt.step()
        if i in (0,a.steps-1) or (i+1)%64==0:
            t=dict(step=i+1,retrieval_ce=float(rc.detach()),opposed=float(op.detach()),human_ce=float(hc.detach()),
                   retrieval_gain=float(rg.detach()),human_gain=float(hg.detach()))
            trace.append(t);print('CONTRAST123_TRACE '+json.dumps(t),flush=True)
    model.eval().requires_grad_(False);parity()
    check(rp,rows,model,True);check(hp,nt,model,True)
    final=opt.state_dict();assert final['param_groups'][:14]==old['param_groups']
    for pid,st in old['state'].items():
        for k,v in st.items():
            vv=final['state'][pid][k];assert torch.equal(v,vv) if torch.is_tensor(v) else v==vv
    assert all(torch.equal(w,model.state_dict()[n]) for n,w in parent.state_dict().items())
    assert all(int(opt.state[p]['step'])==a.steps for p in fresh)
    reports={}
    # Fixed strengths are controls, not a search used for checkpoint promotion.
    for arm,scale,gain in [('v119',0.,None),('fixed_half',1.,.5),('fixed_one',1.,1.),('learned',1.,None)]:
        model.scale123=scale;model.fixed123=gain
        memory={}
        for label,rr in panels.items():
            report=evaluate(model,rr)
            if label!='fresh123' and arm=='v119':
                assert [r['response_hex'] for r in report['responses']]==[r['response_hex'] for r in m['reports'][label]['baseline']['responses']]
            report['address']=source_stats(model,rr)
            report['wrong_alternative']=sum(r['response']==r['alternative'] and r['eot'] for r in report['responses'])
            memory[label]=report
            print('CONTRAST123_PANEL '+json.dumps(dict(arm=arm,panel=label,summary=report['overall'],address=report['address'],wrong=report['wrong_alternative']),allow_nan=False),flush=True)
        humans={k:human_eval(model,rr) for k,rr in nd.items()}
        summary=dict(arm=arm,matched_exact=sum(memory[k]['overall']['exact'] for k in list(m['reports'])[:7]),
                     all_exact=sum(v['overall']['exact'] for v in memory.values()),
                     all_n=sum(v['overall']['n'] for v in memory.values()),
                     human_bpb={k:v['bpb'] for k,v in humans.items()})
        reports[arm]=dict(memory=memory,human=humans,summary=summary)
        print('CONTRAST123_ARM '+json.dumps(summary,allow_nan=False),flush=True)
    assert digest(a.parent)==sha
    model.scale123=1.;model.fixed123=None
    base=reports['v119'];learned=reports['learned']
    checks={k:v['overall']['exact']>=base['memory'][k]['overall']['exact'] for k,v in learned['memory'].items()}
    checks.update({k+'_human_nonregression':v['bpb']<=base['human'][k]['bpb']+1e-5 for k,v in learned['human'].items()})
    checks.update(human_parity=True,optimizer_history_exact=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(chat123=model.state_dict(),optimizer123=final,parent_sha256=sha,additional_steps=a.steps,
        data_sha256=manifest['sha256'],selected_chat_gain=ck['selected_chat_gain'],inherited_steps=expected,
        scale115=1.,scale116=1.,scale117=1.,scale118=1.,scale119=1.,scale120=1.,scale122=0.,scale123=1.),a.out.with_suffix('.pt'))
    out=dict(report_stage='final',parent_sha256=sha,train_pairs=len(train),human_train=len(nt),trace=trace,arms=reports,
             checks=checks,optimizer_groups=len(opt.param_groups),promotion=False,
             scope='fixed neutral questions and TRAIN-only learned bounded gain; reused synthetic panels and new values; constructed human histories')
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
    print('CONTRAST123_FINAL '+json.dumps(dict(checks=checks,groups=len(opt.param_groups),arms={k:v['summary'] for k,v in reports.items()})),flush=True)
if __name__=='__main__':main()
