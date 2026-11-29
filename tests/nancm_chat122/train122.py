"""Sequence-marginal calibration of admission only. Preserve all thirteen
inherited optimizer groups. Never fit a threshold on the held-out panels."""
import argparse,copy,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import EOT,batch,load_data
from field116 import question_mask116
from field118 import Chat118
from field119 import Chat119
from field120 import Chat120
from field122 import Chat122
from train115 import digest,values
from train117 import vary
from train118 import recover_pairs
from train119 import cache,natural,evaluate,human_eval
from curriculum116 import pairs116
from query112 import query_pairs
from memory111 import build_pairs

@torch.no_grad()
def cache122(model,free,rows,retrieval):
    pack=cache(free,rows,retrieval)
    features=[];priors=[];logfree=[];logsource=[];length=[]
    for i in range(0,len(rows),8):
        d={k:v[i:i+8] for k,v in pack.items()}
        ids,valid,q,y=d['ids'],d['valid'],d['q'],d['y']
        mask=question_mask116((None,None,ids,valid))
        features.append(model.features122(d['anchor'],d['path'],ids,valid,d['keys'],mask,q[:,0]))
        priors.append(model.start119(d['anchor'],d['path'],ids,q[:,0]).sum(-1))
        path=d['path'].double()
        path=path/path.sum(-1,keepdim=True).clamp_min(1e-30)
        path=torch.cat((path,torch.zeros_like(path[:,:1])),-1)
        hz=model.hazards119(d['keys'],ids,valid)
        # Compute the entire source-only reference likelihood by propagating
        # joint (not posterior) path mass; EOT includes learned hazard.
        source=torch.zeros(len(y),dtype=torch.double)
        for j in range(y.shape[1]):
            target=y[:,j];ok=target>=0
            h=torch.zeros_like(hz) if j==0 else hz
            law=model.law119(torch.zeros_like(q[:,j]),path,ids,h)
            p=law.gather(-1,target.clamp_min(0)[:,None])[:,0]
            source=torch.where(target==EOT,p,source)
            nxt=model.update119(path,ids,valid,h,target.clamp_min(0),torch.ones_like(p[:,None]))
            path=torch.where(ok[:,None],nxt,path)
        gold=q.gather(-1,y.clamp_min(0)[...,None]).squeeze(-1)
        lf=(gold.clamp_min(1e-300).log()*(y>=0)).sum(-1)
        logfree.append(lf);logsource.append(source.clamp_min(1e-300).log())
        length.append((y>=0).sum(-1))
    return tuple(torch.cat(v,0) for v in (features,priors,logfree,logsource,length))

def likelihood(prior,lf,ls):
    return torch.logaddexp((1.-prior).clamp_min(1e-300).log()+lf,
                           prior.clamp_min(1e-300).log()+ls)

def objective(model,pack,ix):
    f,prior,lf,ls,length=[v[ix] for v in pack]
    suppression=model.suppression122(f).squeeze(-1).double()
    newprior=prior*(1.-suppression)
    nll=-likelihood(newprior,lf,ls)/length
    return nll.mean(),suppression,newprior

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','parent-metrics','data','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=512);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(12201)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    m=json.loads(a.parent_metrics.read_text());assert m['report_stage']=='final' and m['parent_sha256']==ck['parent_sha256']
    assert all(ck['scale'+str(v)]==1. for v in (115,116,117,118,119,120))
    parent=Chat120().eval().requires_grad_(False);parent.scale120=0.;parent.load_state_dict(ck['chat120'])
    free=Chat118().eval().requires_grad_(False);free.scale118=1.
    extra=free.load_state_dict(ck['chat120'],strict=False)
    assert not extra.missing_keys and all('119' in n or '120' in n for n in extra.unexpected_keys)
    model=Chat122().eval().requires_grad_(False)
    missing=model.load_state_dict(ck['chat120'],strict=False)
    assert not missing.unexpected_keys and all('122' in n for n in missing.missing_keys)
    params=dict(model.named_parameters());tags=('97','99','100','103','106','112','115','116','117','118','119','120')
    groups=[[n for n in params if not any(k in n for k in tags+('122',))]]
    groups.extend([[n for n in params if k in n] for k in tags])
    opt=torch.optim.AdamW([params[n] for n in groups[0]],lr=.0001)
    for names in groups[1:]:opt.add_param_group({'params':[params[n] for n in names]})
    opt.load_state_dict(ck['optimizer120'])
    expected=[5888,5120,3584,3072,2560,1792,384,256,384,512,512,384,512]
    for names,s in zip(groups,expected):
        assert all(int(opt.state[params[n]]['step'])==s for n in names)
        for n in names:
            for k in ('exp_avg','exp_avg_sq'):assert opt.state[params[n]][k].shape==params[n].shape
    old=copy.deepcopy(opt.state_dict());fresh=list(model.calibrate122.parameters())
    opt.add_param_group({'params':fresh,'lr':.001,'weight_decay':.01})
    panels={k:recover_pairs(v['baseline']) for k,v in m['reports'].items()}
    heldout=set().union(*(values(v) for v in panels.values()))
    train=vary(pairs116(12211,32,False)+query_pairs(12212,16,False)+build_pairs(12213,12,False),12214,heldout,False)
    panels['fresh122']=vary(pairs116(12207,8,True),12208,heldout|values(train),True)
    assert not values(train)&(heldout|values(panels['fresh122']))
    rt,dev,manifest=load_data(a.data);assert manifest['sha256']==ck['data_sha256']
    nt=natural(rt,12221,256);nd={'matched':natural(dev,11922,64),'previous_fresh':natural(dev,12022,64),'fresh122':natural(dev,12222,64)}
    assert not {r[2] for r in nt}&{r[2] for rows in nd.values() for r in rows}
    human=[r for r in dev if b'\nUser: ' not in r[0]][:128];assert len(human)==128
    def parity():
        with torch.no_grad():
            for i in range(0,len(human),8):
                x,y,p=batch(human[i:i+8]);assert torch.equal(model(x,p),parent(x,p))
    parity()
    rows=[r for pair in train for r in pair]
    rp=cache122(model,free,rows,True);hp=cache122(model,free,nt,False)
    # Confirm exact sequence marginal against deployed ancestral byte law.
    with torch.no_grad():
        for pack,rr in ((rp,rows),(hp,nt)):
            f,prior,lf,ls,length=pack
            for i,r in enumerate(rr[:12]):
                x,y,p=batch([r]);z=parent(x,p).double()
                actual=-F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction='sum')
                torch.testing.assert_close(likelihood(prior[i],lf[i],ls[i]),actual,rtol=1e-5,atol=1e-4)
    model.scale122=1.;model.calibrate122.requires_grad_(True)
    rng=np.random.default_rng(12215);trace=[]
    for i in range(a.steps):
        ri=torch.tensor(rng.integers(0,len(rp[0]),size=64));hi=torch.tensor(rng.integers(0,len(hp[0]),size=64))
        rc,rs,rprior=objective(model,rp,ri);hc,hs,hprior=objective(model,hp,hi)
        # Protect the already useful retrieval admission. Suppression is
        # penalized on retrieval, not rewarded by a synthetic class label.
        protect=-(1.-rs).clamp_min(1e-6).log().mean()
        loss=rc+hc+.5*protect
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(fresh,1.,error_if_nonfinite=True);opt.step()
        if i in (0,a.steps-1) or (i+1)%128==0:
            t=dict(step=i+1,retrieval_ce=float(rc.detach()),human_ce=float(hc.detach()),retrieval_suppression=float(rs.mean().detach()),human_suppression=float(hs.mean().detach()))
            trace.append(t);print('CALIB122_TRACE '+json.dumps(t),flush=True)
    model.eval().requires_grad_(False);parity()
    with torch.no_grad():
        for pack,rr in ((rp,rows),(hp,nt)):
            f,prior,lf,ls,length=pack
            for i,r in enumerate(rr[:12]):
                x,y,p=batch([r]);z=model(x,p).double()
                actual=-F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction='sum')
                pr=prior[i]*(1.-model.suppression122(f[i:i+1])[0,0].double())
                torch.testing.assert_close(likelihood(pr,lf[i],ls[i]),actual,rtol=1e-5,atol=1e-4)
                state,a0,q=model.prefill(r[0]);law=z.softmax(-1)
                for j,b in enumerate(r[1]):
                    np.testing.assert_allclose(q,law[0,len(r[0])-1+j].numpy(),rtol=1e-4,atol=1e-6)
                    state,q=model.advance(state,a0,b)
    final=opt.state_dict();assert final['param_groups'][:13]==old['param_groups']
    for pid,st in old['state'].items():
        for k,v in st.items():
            vv=final['state'][pid][k];assert torch.equal(v,vv) if torch.is_tensor(v) else v==vv
    assert all(torch.equal(w,model.state_dict()[n]) for n,w in parent.state_dict().items())
    assert all(int(opt.state[p]['step'])==a.steps for p in fresh)
    reports={}
    for label,rr in panels.items():
        before=evaluate(parent,rr);after=evaluate(model,rr)
        if label!='fresh122':assert [r['response_hex'] for r in before['responses']]==[r['response_hex'] for r in m['reports'][label]['baseline']['responses']]
        model.scale122=0.;disabled=evaluate(model,rr);model.scale122=1.;assert disabled==before
        reports[label]={'baseline':before,'final':after}
        print('CALIB122_PANEL '+json.dumps(dict(panel=label,baseline=before['overall'],final=after['overall']),allow_nan=False),flush=True)
    natural_reports={}
    for label,rr in nd.items():
        b=human_eval(parent,rr);f=human_eval(model,rr);ref=human_eval(free,rr)
        natural_reports[label]={'v118_free':ref,'baseline':b,'final':f}
        print('CALIB122_HUMAN '+json.dumps({'panel':label,**{k:{j:v for j,v in x.items() if j!='responses'} for k,x in natural_reports[label].items()}}),flush=True)
    checks={k:v['final']['overall']['exact']>=v['baseline']['overall']['exact'] for k,v in reports.items()}
    checks.update({k+'_human_improved':v['final']['bpb']<v['baseline']['bpb'] for k,v in natural_reports.items()})
    checks.update(human_parity=True,optimizer_history_exact=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'chat122':model.state_dict(),'optimizer122':final,'parent_sha256':sha,'additional_steps':a.steps,
        'data_sha256':manifest['sha256'],'selected_chat_gain':ck['selected_chat_gain'],
        **{'scale'+str(v):1. for v in (115,116,117,118,119,120,122)},'inherited_steps':expected,
        'scale120_semantics':'dispatch only; v120 source energy disabled'},a.out.with_suffix('.pt'))
    out=dict(report_stage='final',parent_sha256=sha,train_pairs=len(train),human_train=len(nt),trace=trace,
        reports=reports,natural=natural_reports,checks=checks,optimizer_groups=len(opt.param_groups),promotion=False)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
    print('CALIB122_FINAL '+json.dumps(dict(checks=checks,train_pairs=len(train),groups=len(opt.param_groups))),flush=True)
if __name__=='__main__':main()
