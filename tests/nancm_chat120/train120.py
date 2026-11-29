"""Train v120 source posterior and admission with exact frozen v119 lineage.

Use TRAIN-only synthetic pairs and constructed unrelated Dolly histories.
Sequence likelihood is marginalized over the free and source processes.
Human records supervise release to free generation, not answer extraction.
"""
import argparse,copy,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import EOT,batch,load_data
from field116 import question_mask116
from field118 import Chat118,lexical118
from field119 import Chat119
from field120 import Chat120
from train115 import digest,values
from train118 import recover_pairs
from train117 import vary
from train119 import natural,cache as cache119,evaluate,human_eval
from curriculum116 import pairs116
from query112 import query_pairs
from memory111 import build_pairs

@torch.no_grad()
def cache120(parent,free,rows,retrieval,opposites=None):
    p=cache119(free,rows,retrieval)
    p['mask']=question_mask116((None,None,p['ids'],p['valid']))
    lex=[];hz=[]
    for i in range(0,len(rows),8):
        j=slice(i,i+8)
        lex.append(lexical118(p['ids'][j],p['valid'][j],p['mask'][j]))
        hz.append(parent.hazards119(p['keys'][j],p['ids'][j],p['valid'][j]))
    p['lex']=torch.cat(lex);p['hazard']=torch.cat(hz)
    if retrieval:
        p['negpos']=torch.tensor([r[0].find(o[1][:-1]) for r,o in zip(rows,opposites)])
        assert (p['negpos']>=0).all()
    return p

def objective(model,pack,ix,retrieval):
    d={k:v[ix] for k,v in pack.items()}
    ids,valid,q,y=d['ids'],d['valid'],d['q'],d['y']
    path,addr,logit,delta=model.start120(d['anchor'],d['path'],ids,valid,d['keys'],d['mask'],q[:,0],d['lex'])
    hz=d['hazard'];nll=[];mask=[]
    for j in range(y.shape[1]):
        target=y[:,j];ok=target>=0
        h=torch.zeros_like(hz) if j==0 else hz
        law=model.law119(q[:,j],path,ids,h)
        prob=law.gather(-1,target.clamp_min(0)[:,None])
        nll.append(-prob[:,0].clamp_min(1e-30).log()*ok);mask.append(ok)
        nxt=model.update119(path,ids,valid,h,target.clamp_min(0),prob)
        path=torch.where(ok[:,None],nxt,path)
    ce=(torch.stack(nll,1).sum(1)/torch.stack(mask,1).sum(1).clamp_min(1)).mean()
    admit=F.binary_cross_entropy_with_logits(logit,torch.full_like(logit,.98 if retrieval else .02))
    if retrieval:
        good=addr.gather(-1,d['pos'][:,None]).squeeze(-1)
        bad=addr.gather(-1,d['negpos'][:,None]).squeeze(-1)
        source=-good.mean()
        opposed=F.softplus(1.-(good-bad).reshape(-1,2).min(-1).values).mean()
    else:source=opposed=ce*0.
    return ce,source,opposed,admit,delta.square().mean(),logit.sigmoid().mean()

def swapped_pairs(pairs):
    """Swap the two stored values, retaining the original questions.
    Both answer positions must appear exactly once in each history."""
    out=[]
    for a,b in pairs:
        av,bv=a[1][:-1],b[1][:-1]
        new=[]
        for r,target in ((a,bv),(b,av)):
            p=r[0].replace(av,b'\x01').replace(bv,b'\x02').replace(b'\x01',bv).replace(b'\x02',av)
            assert p.count(av)==p.count(bv)==1
            new.append((p,target+bytes([EOT]),r[2],r[3]))
        out.append(tuple(new))
    return out

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','parent-metrics','data','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=512);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(12001)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    m=json.loads(a.parent_metrics.read_text())
    assert m['report_stage']=='final' and m['parent_sha256']==ck['parent_sha256']
    assert all(ck['scale'+str(v)]==1. for v in (115,116,117,118,119))
    parent=Chat119().eval().requires_grad_(False);parent.scale119=1.;parent.load_state_dict(ck['chat119'])
    free=Chat118().eval().requires_grad_(False);free.scale118=1.
    extra=free.load_state_dict(ck['chat119'],strict=False)
    assert not extra.missing_keys and all('119' in n for n in extra.unexpected_keys)
    model=Chat120().eval().requires_grad_(False)
    missing=model.load_state_dict(ck['chat119'],strict=False)
    assert not missing.unexpected_keys and all('120' in n for n in missing.missing_keys)
    params=dict(model.named_parameters());tags=('97','99','100','103','106','112','115','116','117','118','119')
    groups=[[n for n in params if not any(k in n for k in tags+('120',))]]
    groups.extend([[n for n in params if k in n] for k in tags])
    opt=torch.optim.AdamW([params[n] for n in groups[0]],lr=.0001)
    for names in groups[1:]:opt.add_param_group({'params':[params[n] for n in names]})
    opt.load_state_dict(ck['optimizer119'])
    expected=[5888,5120,3584,3072,2560,1792,384,256,384,512,512,384]
    for names,s in zip(groups,expected):
        assert all(int(opt.state[params[n]]['step'])==s for n in names)
        for n in names:
            for k in ('exp_avg','exp_avg_sq'):assert opt.state[params[n]][k].shape==params[n].shape
    old=copy.deepcopy(opt.state_dict());fresh=[p for n,p in params.items() if '120' in n]
    opt.add_param_group({'params':fresh,'lr':.001,'weight_decay':.01})
    panels={k:recover_pairs(v['final']) for k,v in m['reports'].items()}
    heldout=set().union(*(values(v) for v in panels.values()))
    base=vary(pairs116(12011,32,False)+query_pairs(12012,16,False)+build_pairs(12013,12,False),12014,heldout,False)
    train=base+swapped_pairs(base)
    panels['fresh_swap120']=vary(pairs116(12007,8,True),12008,heldout|values(train),True)
    assert not values(train)&(heldout|values(panels['fresh_swap120']))
    rt,dev,manifest=load_data(a.data);assert manifest['sha256']==ck['data_sha256']
    natural_train=natural(rt,12021,192);natural_dev=natural(dev,12022,64)
    prior_dev=natural(dev,11922,64)
    assert not {r[2] for r in natural_train}&{r[2] for r in natural_dev+prior_dev}
    human=[r for r in dev if b'\nUser: ' not in r[0]][:128];assert len(human)==128
    def parity():
        with torch.no_grad():
            for i in range(0,len(human),8):
                x,y,p=batch(human[i:i+8]);assert torch.equal(model(x,p),parent(x,p))
    parity()
    rows=[r for pair in train for r in pair];opposites=[r for a,b in train for r in (b,a)]
    rp=cache120(parent,free,rows,True,opposites)
    npack=cache120(parent,free,natural_train,False)
    for p in fresh:p.requires_grad_(True)
    model.scale120=1.
    rng=np.random.default_rng(12015);trace=[]
    for i in range(a.steps):
        chosen=rng.integers(0,len(train),size=8)
        ri=torch.tensor(np.stack((2*chosen,2*chosen+1),-1).reshape(-1))
        ni=torch.tensor(rng.integers(0,len(npack['y']),size=8))
        ce,src,opp,admit,reg,pr=objective(model,rp,ri,True)
        nc,_,_,na,nreg,pn=objective(model,npack,ni,False)
        loss=ce+.7*src+.7*opp+.6*admit+.9*nc+.8*na+.002*(reg+nreg)
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(fresh,1.,error_if_nonfinite=True);opt.step()
        if i in (0,a.steps-1) or (i+1)%128==0:
            t=dict(step=i+1,retrieval_ce=float(ce.detach()),source=float(src.detach()),opposed=float(opp.detach()),
                   human_ce=float(nc.detach()),retrieval_entry=float(pr.detach()),human_entry=float(pn.detach()))
            trace.append(t);print('SELECT120_TRACE '+json.dumps(t),flush=True)
    model.eval().requires_grad_(False);parity()
    with torch.no_grad():
        for r in rows[:8]+natural_train[:4]:
            x,y,p=batch([r]);law=model(x,p).double().softmax(-1)
            state,anchor,q=model.prefill(r[0])
            for j,b in enumerate(r[1]):
                np.testing.assert_allclose(q,law[0,len(r[0])-1+j].numpy(),rtol=1e-4,atol=1e-6)
                state,q=model.advance(state,anchor,b)
    final=opt.state_dict();assert final['param_groups'][:12]==old['param_groups']
    for pid,st in old['state'].items():
        for k,v in st.items():
            vv=final['state'][pid][k];assert torch.equal(v,vv) if torch.is_tensor(v) else v==vv
    assert all(torch.equal(w,model.state_dict()[n]) for n,w in parent.state_dict().items())
    assert all(int(opt.state[p]['step'])==a.steps for p in fresh)
    reports={}
    for label,rr in panels.items():
        before=evaluate(parent,rr);after=evaluate(model,rr)
        if label!='fresh_swap120':assert [r['response_hex'] for r in before['responses']]==[r['response_hex'] for r in m['reports'][label]['final']['responses']]
        model.scale120=0.;disabled=evaluate(model,rr);model.scale120=1.;assert disabled==before
        reports[label]={'baseline':before,'final':after}
        print('SELECT120_PANEL '+json.dumps({'panel':label,'baseline':before['overall'],'final':after['overall']},allow_nan=False),flush=True)
    natural_reports={}
    for label,rr in [('matched',prior_dev),('fresh',natural_dev)]:
        b=human_eval(parent,rr);f=human_eval(model,rr);ref=human_eval(free,rr)
        natural_reports[label]={'v118_free':ref,'baseline':b,'final':f}
        print('SELECT120_HUMAN '+json.dumps({'panel':label,**{k:{j:v for j,v in x.items() if j!='responses'} for k,x in natural_reports[label].items()}}),flush=True)
    assert digest(a.parent)==sha
    checks={k:v['final']['overall']['exact']>=v['baseline']['overall']['exact'] for k,v in reports.items()}
    checks.update(fresh_pair_improved=reports['fresh_swap120']['final']['overall']['both_pair_exact']>reports['fresh_swap120']['baseline']['overall']['both_pair_exact'],
        natural_matched_nonregression=natural_reports['matched']['final']['bpb']<=natural_reports['matched']['v118_free']['bpb']+1e-5,
        natural_fresh_nonregression=natural_reports['fresh']['final']['bpb']<=natural_reports['fresh']['v118_free']['bpb']+1e-5,
        human_parity=True,optimizer_history_exact=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'chat120':model.state_dict(),'optimizer120':final,'parent_sha256':sha,'additional_steps':a.steps,
        'data_sha256':manifest['sha256'],'selected_chat_gain':ck['selected_chat_gain'],
        **{'scale'+str(v):1. for v in (115,116,117,118,119,120)},'inherited_steps':expected},a.out.with_suffix('.pt'))
    out=dict(report_stage='final',parent_sha256=sha,train_pairs=len(train),unique_base_pairs=len(base),human_train=len(natural_train),
        trace=trace,reports=reports,natural=natural_reports,checks=checks,optimizer_groups=len(opt.param_groups),promotion=False,
        scope='synthetic memory and constructed Dolly histories; fresh values on existing heldout templates; no claim of general natural dialogue competence')
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
    print('SELECT120_FINAL '+json.dumps(dict(checks=checks,train_pairs=len(train),groups=len(opt.param_groups))),flush=True)
if __name__=='__main__':main()
