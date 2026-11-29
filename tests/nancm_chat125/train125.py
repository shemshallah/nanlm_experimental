"""v125 continuation: rarity-weighted graph relation and three-way source mixture.
Fit on TRAIN-only compositional memory, natural instruction histories,
and exact extractive examples recovered from the real Dolly TRAIN split.
Keep every inherited parameter and AdamW moment unchanged.
"""
import argparse,copy,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import EOT,batch,load_data
from field116 import question_mask116
from field118 import Chat118
from field124 import Chat124,tokenize124
from field125 import Chat125
from train115 import digest,values
from train118 import recover_pairs
from train119 import cache,natural,evaluate,human_eval,generate
from train123 import source_likelihood,logprob,source_stats
from curriculum124 import compositional124,train_words124
from curriculum125 import curriculum125
from curriculum116 import pairs116
from query112 import query_pairs
from memory111 import build_pairs
from train117 import vary

def extractive(rows):
    out=[]
    for p,y,key,cat in rows:
        if b'\nContext: ' not in p or b'\nUser: ' in p or not p.endswith(b'\nAssistant: '):continue
        question,ctx=p[:-len(b'\nAssistant: ')].split(b'\nContext: ',1)
        answer=y[:-1]
        if not 3<=len(answer)<=48 or ctx.count(answer)!=1 or answer in question:continue
        prompt=b'User: '+ctx+b'\nAssistant: Understood.\n'+question+b'\nAssistant: '
        if len(prompt)>320 or prompt.count(answer)!=1:continue
        out.append((prompt,y,key,cat))
    return out

@torch.no_grad()
def cache125(model,free,rows,retrieval,opposites=None):
    p=cache(free,rows,retrieval)
    ids,valid=p['ids'],p['valid']
    mask=question_mask116((None,None,ids,valid))
    t=tokenize124(ids,valid,mask)
    acc={k:[] for k in ('latent','lf','source','length','pos','negpos')}
    for i in range(0,len(rows),8):
        d={k:v[i:i+8] for k,v in p.items()}
        ids,valid,y,q=d['ids'],d['valid'],d['y'],d['q']
        latent=model.start119(d['anchor'],d['path'],ids,q[:,0])
        hz=model.hazards119(d['keys'],ids,valid)
        src=source_likelihood(ids,valid,hz,y)
        lf=(q.gather(-1,y.clamp_min(0)[...,None]).squeeze(-1).clamp_min(1e-300).log()*(y>=0)).sum(-1)
        neg=torch.tensor([r[0].find(o[1][:-1]) for r,o in zip(rows[i:i+8],opposites[i:i+8])]) if opposites is not None else torch.full((len(y),),-1)
        if opposites is not None:assert (neg>=0).all()
        v=dict(latent=latent,lf=lf,source=src,length=(y>=0).sum(-1),pos=d['pos'],negpos=neg)
        for k,z in v.items():acc[k].append(z)
    result={k:torch.cat(v) for k,v in acc.items()}
    result.update(ids=p['ids'],valid=p['valid'],tokens=t)
    return result

def objective(model,pack,ix,retrieval,paired=False):
    d={k:(v[ix] if k!='tokens' else {n:x[ix] for n,x in v.items()}) for k,v in pack.items()}
    new,relation,mix=model.adjust125(d['latent'],None,d['ids'],d['valid'],d['tokens'])
    ce=-(logprob(new,d['lf'],d['source'])/d['length']).mean()
    if retrieval:
        # Directly train the new field as well as the actual mixture.
        good=relation.gather(-1,d['pos'][:,None]).clamp_min(1e-300).log()
        address=-good.mean()
        if paired:
            bad=relation.gather(-1,d['negpos'][:,None]).clamp_min(1e-300).log()
            opposed=F.softplus(1.-(good-bad).reshape(-1,2).min(-1).values).mean()
        else:opposed=ce*0.
    else:address=opposed=ce*0.
    return ce,address,opposed,mix[:,2].mean()

@torch.no_grad()
def extract_eval(model,rows):
    rec=[]
    for p,y,_,cat in rows:
        raw,first=generate(model,p,64)
        rec.append(dict(prompt=p.decode(),reference=y[:-1].decode(),response=raw.removesuffix(bytes([EOT])).decode(errors='replace'),
            response_hex=raw.hex(),exact=raw==y,eot=raw.endswith(bytes([EOT])),category=cat))
    return dict(n=len(rec),exact=sum(r['exact'] for r in rec),eot=sum(r['eot'] for r in rec),responses=rec)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','parent-metrics','data','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(12501)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    m=json.loads(a.parent_metrics.read_text())
    assert m['report_stage']=='final' and m['parent_sha256']==ck['parent_sha256']
    parent=Chat124().eval().requires_grad_(False);parent.scale124=1.;parent.load_state_dict(ck['chat124'])
    free=Chat118().eval().requires_grad_(False);free.scale118=1.
    extra=free.load_state_dict(ck['chat124'],strict=False)
    assert not extra.missing_keys and all(any(s in n for s in ('119','120','122','123','124')) for n in extra.unexpected_keys)
    model=Chat125().eval().requires_grad_(False)
    missing=model.load_state_dict(ck['chat124'],strict=False)
    assert not missing.unexpected_keys and all('125' in n for n in missing.missing_keys)
    params=dict(model.named_parameters());tags=('97','99','100','103','106','112','115','116','117','118','119','120','122','123','124')
    groups=[[n for n in params if not any(k in n for k in tags+('125',))]]
    groups.extend([[n for n in params if k in n] for k in tags])
    opt=torch.optim.AdamW([params[n] for n in groups[0]],lr=.0001)
    for names in groups[1:]:opt.add_param_group({'params':[params[n] for n in names]})
    opt.load_state_dict(ck['optimizer124'])
    expected=[5888,5120,3584,3072,2560,1792,384,256,384,512,512,384,512,512,256,1024]
    for names,s in zip(groups,expected):
        assert all(int(opt.state[params[n]]['step'])==s for n in names)
        for n in names:
            for k in ('exp_avg','exp_avg_sq'):assert opt.state[params[n]][k].shape==params[n].shape
    old=copy.deepcopy(opt.state_dict());fresh=[p for n,p in params.items() if '125' in n]
    opt.add_param_group({'params':fresh,'lr':.001,'weight_decay':.01})
    ref={k:v['final'] for k,v in m['reports'].items()}
    panels={k:recover_pairs(v) for k,v in ref.items()}
    heldout=set().union(*(values(v) for v in panels.values()))
    rt,dev,manifest=load_data(a.data);assert manifest['sha256']==ck['data_sha256']
    words=train_words124(rt);assert len(words)>100
    newtrain=curriculum125(12511,1024,False,heldout,words)
    newtrain+=compositional124(12510,256,False,heldout|values(newtrain),words)
    train=newtrain+vary(pairs116(12512,16,False)+query_pairs(12513,12,False)+build_pairs(12514,8,False),12515,heldout|values(newtrain),False)
    panels['new_composition125']=curriculum125(12507,64,True,heldout|values(train))
    assert not values(train)&(heldout|values(panels['new_composition125']))
    nt=natural(rt,12521,128)
    nd={'matched':natural(dev,11922,64),'fresh125':natural(dev,12522,64)}
    et=extractive(rt);ed=extractive(dev)
    # No artificial duplication or replacement if the corpus has few exact spans.
    et=et[:256];ed=ed[:64]
    assert not {r[2] for r in nt+et}&{r[2] for rr in nd.values() for r in rr}&{r[2] for r in ed}
    assert not {r[2] for r in nt+et}&({r[2] for rr in nd.values() for r in rr}|{r[2] for r in ed})
    print('RELATION125_DATA '+json.dumps(dict(train_pairs=len(train),compositional_pairs=len(newtrain),
        train_word_types=len(words),human_train=len(nt),extractive_train=len(et),extractive_dev=len(ed),
        fresh_pairs=len(panels['new_composition125']))),flush=True)
    human=[r for r in dev if b'\nUser: ' not in r[0]][:128];assert len(human)==128
    def parity():
        with torch.no_grad():
            for i in range(0,len(human),8):
                x,y,p=batch(human[i:i+8]);assert torch.equal(model(x,p),parent(x,p))
    parity()
    rows=[r for pair in train for r in pair];opp=[r for aa,bb in train for r in (bb,aa)]
    rp=cache125(model,free,rows,True,opp);hp=cache125(model,free,nt,False)
    ep=cache125(model,free,et,True) if et else None
    def check(pack,rr,net,corrected):
        with torch.no_grad():
            for i,r in enumerate(rr[:8]):
                d={k:(v[i:i+1] if k!='tokens' else {n:t[i:i+1] for n,t in v.items()}) for k,v in pack.items()}
                path=d['latent']
                if corrected:path=net.adjust124(path,None,d['ids'],d['valid'],d['tokens'])[0]
                x,y,p=batch([r]);z=net(x,p).double()
                actual=-F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction='sum')
                torch.testing.assert_close(logprob(path,d['lf'],d['source'])[0],actual,rtol=1e-5,atol=2e-4)
    check(rp,rows,free,False) if False else None
    # Check the inherited v124 mixture, then the deployed v125 mixture.
    check(rp,rows,parent,True);check(hp,nt,parent,True)
    model.scale125=1.
    for p in fresh:p.requires_grad_(True)
    rng=np.random.default_rng(12516);trace=[]
    for i in range(a.steps):
        chosen=rng.integers(0,len(train),size=12)
        ri=torch.tensor(np.stack((2*chosen,2*chosen+1),-1).reshape(-1))
        hi=torch.tensor(rng.integers(0,len(nt),size=8))
        rc,src,op,rm=objective(model,rp,ri,True,True)
        hc,_,_,hm=objective(model,hp,hi,False)
        loss=rc+.65*src+.5*op+.7*hc
        ec=rc*0.
        if ep is not None:
            ei=torch.tensor(rng.integers(0,len(et),size=8))
            ec,es,_,_=objective(model,ep,ei,True)
            loss=loss+.3*ec+.15*es
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(fresh,1.,error_if_nonfinite=True);opt.step()
        if i in (0,a.steps-1) or (i+1)%128==0:
            t=dict(step=i+1,retrieval_ce=float(rc.detach()),address=float(src.detach()),opposed=float(op.detach()),
                   human_ce=float(hc.detach()),extractive_ce=float(ec.detach()),retrieval_mix=float(rm.detach()),human_mix=float(hm.detach()))
            trace.append(t);print('RELATION125_TRACE '+json.dumps(t),flush=True)
    model.eval().requires_grad_(False);parity()
    check(rp,rows,model,True);check(hp,nt,model,True)
    if ep is not None:check(ep,et,model,True)
    with torch.no_grad():
        for r in rows[:8]+nt[:4]:
            x,y,p=batch([r]);law=model(x,p).double().softmax(-1)
            st,an,q=model.prefill(r[0])
            for j,b in enumerate(r[1]):
                np.testing.assert_allclose(q,law[0,len(r[0])-1+j].numpy(),rtol=1e-4,atol=1e-6)
                st,q=model.advance(st,an,b)
    final=opt.state_dict();assert final['param_groups'][:16]==old['param_groups']
    for pid,st in old['state'].items():
        for k,v in st.items():
            vv=final['state'][pid][k];assert torch.equal(v,vv) if torch.is_tensor(v) else v==vv
    assert all(torch.equal(w,model.state_dict()[n]) for n,w in parent.state_dict().items())
    assert all(int(opt.state[p]['step'])==a.steps for p in fresh)
    reports={}
    for label,rr in panels.items():
        before=evaluate(parent,rr);after=evaluate(model,rr)
        if label!='new_composition125':assert [r['response_hex'] for r in before['responses']]==[r['response_hex'] for r in ref[label]['responses']]
        model.scale125=0.;disabled=evaluate(model,rr);model.scale125=1.;assert disabled==before
        before['address']=source_stats(parent,rr);after['address']=source_stats(model,rr)
        reports[label]={'baseline':before,'final':after}
        print('RELATION125_PANEL '+json.dumps(dict(panel=label,baseline=before['overall'],final=after['overall'],
            before_address=before['address'],final_address=after['address']),allow_nan=False),flush=True)
    natural_reports={k:dict(baseline=human_eval(parent,rr),final=human_eval(model,rr)) for k,rr in nd.items()}
    for k,v in natural_reports.items():
        print('RELATION125_HUMAN '+json.dumps(dict(panel=k,baseline=v['baseline']['bpb'],final=v['final']['bpb'])),flush=True)
    ext={'baseline':extract_eval(parent,ed),'final':extract_eval(model,ed)}
    print('RELATION125_EXTRACTIVE '+json.dumps({k:{j:v for j,v in r.items() if j!='responses'} for k,r in ext.items()}),flush=True)
    checks={k:v['final']['overall']['exact']>=v['baseline']['overall']['exact'] for k,v in reports.items()}
    checks.update({k+'_human_nonregression':v['final']['bpb']<=v['baseline']['bpb']+1e-5 for k,v in natural_reports.items()})
    checks.update(human_parity=True,optimizer_history_exact=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(chat125=model.state_dict(),optimizer125=final,parent_sha256=sha,additional_steps=a.steps,
        data_sha256=manifest['sha256'],selected_chat_gain=ck['selected_chat_gain'],inherited_steps=expected,
        scale115=1.,scale116=1.,scale117=1.,scale118=1.,scale119=1.,scale120=1.,scale122=0.,scale123=0.,scale124=1.,scale125=1.),a.out.with_suffix('.pt'))
    out=dict(report_stage='final',parent_sha256=sha,train_pairs=len(train),human_train=len(nt),extractive_train=len(et),trace=trace,
         reports=reports,natural=natural_reports,extractive=ext,checks=checks,optimizer_groups=len(opt.param_groups),promotion=False)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
    print('RELATION125_FINAL '+json.dumps(dict(checks=checks,groups=len(opt.param_groups),params=sum(p.numel() for p in fresh))),flush=True)
if __name__=='__main__':main()
