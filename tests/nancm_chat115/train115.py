"""Train only v115 coupling on fresh TRAIN-partition synthetic examples.
Freeze the exact v112 checkpoint, retain its seven optimizer groups and
append the eighth group. No held-out fitting or scalar selection.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import batch,EOT,load_data
from field112 import Chat112
from field115 import Chat115,bundle115,selftest,STRENGTHS
from memory111 import build_pairs,inspect
from query112 import query_pairs

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def values(pairs):return {r[1][:-1].decode() for pp in pairs for r in pp}
def archived(rows):
    rr=[(r['prompt'].encode(),r['target'].encode()+bytes([EOT]),hashlib.sha256(r['prompt'].encode()).hexdigest(),r['category']) for r in rows]
    assert len(rr)%2==0
    return list(zip(rr[::2],rr[1::2]))

@torch.no_grad()
def cache(parent,pairs):
    features=[];laws=[];bases=[];bs=[];gates=[];corrections=[];targets=[];negatives=[]
    rows=[(r,o[1][0]) for a,b in pairs for r,o in ((a,b),(b,a))]
    for start in range(0,len(rows),8):
        part=rows[start:start+8]
        rr=[r for r,_ in part];x,_,plen=batch(rr)
        h,_=parent.gru(parent.embed(x));ix=torch.arange(len(rr))
        anchor=h[ix,plen-1];step=anchor[:,None]
        consumed=x[ix,plen-1][:,None]
        mem=parent.memory(h,x,plen)
        base,b,src,g,_=parent.components106(step,step,consumed,anchor,mem,torch.zeros_like(consumed,dtype=torch.bool))
        f,l,active=bundle115(parent,step,anchor,mem,b,src)
        assert (active==1).all()
        corr=parent.correction100((.25*parent.initial100(anchor)).transpose(0,1),anchor)
        for dest,v in zip((features,laws,bases,bs,gates,corrections),(f,l,base,b,g,corr)):
            dest.append(v.squeeze(1).detach())
        targets.extend(r[1][0] for r in rr);negatives.extend(o for _,o in part)
    arrays=[torch.cat(v,0) for v in (features,laws,bases,bs,gates,corrections)]
    return (*arrays,torch.tensor(targets),torch.tensor(negatives))

def prediction(model,pack,ix):
    f,l,base,b,g,c,y,n=[v[ix] for v in pack]
    w=model.weights115(f)
    src=(w[...,None]*l).sum(-2)
    mix=(1-g)*b+g*src
    q=F.log_softmax(base+mix.clamp_min(1e-30).log()-b.clamp_min(1e-30).log()+c,-1)
    old=F.log_softmax(base+((1-g)*b+g*l[:,0]).clamp_min(1e-30).log()-b.clamp_min(1e-30).log()+c,-1)
    good=q.gather(-1,y[:,None]).squeeze(-1);wrong=q.gather(-1,n[:,None]).squeeze(-1)
    return q,old,w,good,wrong

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','parent-metrics','data','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=256);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(11501)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    m=json.loads(a.parent_metrics.read_text())
    assert m['report_stage']=='final' and m['parent_sha256']==ck['parent_sha256']
    parent=Chat112().eval().requires_grad_(False);parent.load_state_dict(ck['chat112'])
    model=Chat115().eval().requires_grad_(False)
    missing=model.load_state_dict(ck['chat112'],strict=False)
    assert set(missing.missing_keys)=={'couple115.weight','couple115.bias'} and not missing.unexpected_keys
    params=dict(model.named_parameters())
    inherited=[[n for n in params if not any(k in n for k in ('97','99','100','103','106','112','115'))]]
    inherited.extend([[n for n in params if k in n] for k in ('97','99','100','103','106','112')])
    opt=torch.optim.AdamW([params[n] for n in inherited[0]],lr=.0001)
    for names in inherited[1:]:opt.add_param_group({'params':[params[n] for n in names]})
    opt.load_state_dict(ck['optimizer112'])
    expected=[5888,5120,3584,3072,2560,1792,384]
    for names,s in zip(inherited,expected):
        assert all(int(opt.state[params[n]]['step'])==s for n in names)
        for n in names:
            for key in ('exp_avg','exp_avg_sq'):assert opt.state[params[n]][key].shape==params[n].shape
    import copy
    old_opt=copy.deepcopy(opt.state_dict())
    opt.add_param_group({'params':list(model.couple115.parameters()),'lr':.002,'weight_decay':.01})
    memory=archived(m['memory_final']['responses']);query=archived(m['query_final']['responses'])
    heldout=values(memory+query)
    prior=values(build_pairs(11101,128,False)+query_pairs(11201,192,False))
    mt=[p for p in build_pairs(11511,24,False) if not values([p])&prior]
    qt=query_pairs(11512,24,False,prior|values(mt))
    train=mt+qt
    assert not values(train)&(heldout|prior)
    fresh=query_pairs(11507,8,True,heldout)
    assert not values(train)&values(fresh) and not heldout&values(fresh)
    real_train,real_dev,manifest=load_data(a.data)
    assert manifest['sha256']==ck['data_sha256']
    # Confirm exact parent prediction on a matched human single-turn panel.
    human=[r for r in real_dev if b'\nUser: ' not in r[0]][:128]
    assert len(human)==128
    def parity():
        with torch.no_grad():
            for i in range(0,len(human),8):
                x,y,p=batch(human[i:i+8])
                assert torch.equal(model(x,p),parent(x,p))
    parity()
    for rr in (memory,query):
        with torch.no_grad():
            x,y,p=batch(list(rr[0]));assert torch.equal(model(x,p),parent(x,p))
    pack=cache(parent,train)
    model.couple115.requires_grad_(True);model.scale115=1.
    rng=np.random.default_rng(11515);trace=[]
    for i in range(a.steps):
        ids=rng.integers(0,len(train),size=16)
        ix=torch.tensor(np.stack((2*ids,2*ids+1),-1).reshape(-1))
        opt.zero_grad(set_to_none=True)
        q,old,w,good,wrong=prediction(model,pack,ix)
        ce=-good.mean()
        contrast=F.softplus(.5+wrong-good).mean()
        kl=(old.exp()*(old-q)).sum(-1).mean()
        loss=ce+.5*contrast+.1*kl
        assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.couple115.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i in (0,a.steps-1) or (i+1)%64==0:
            row=dict(step=i+1,ce=float(ce.detach()),contrast=float(contrast.detach()),kl=float(kl.detach()),
                     weights=w.detach().mean(0).tolist())
            trace.append(row);print('COUPLING115_TRACE '+json.dumps(row),flush=True)
    model.eval().requires_grad_(False)
    parity()
    # Verify cached first-decision law against actual autonomous prefill.
    with torch.no_grad():
        for i in range(12):
            row=train[i//2][i%2]
            q,_,_,_,_=prediction(model,pack,torch.tensor([i]))
            _,_,runtime=model.prefill(row[0])
            np.testing.assert_allclose(q[0].double().exp().numpy(),runtime,rtol=3e-5,atol=5e-7)
    final_opt=opt.state_dict()
    assert final_opt['param_groups'][:7]==old_opt['param_groups']
    for pid,state in old_opt['state'].items():
        for key,v in state.items():
            vv=final_opt['state'][pid][key]
            assert torch.equal(v,vv) if torch.is_tensor(v) else v==vv
    assert all(torch.equal(w,model.state_dict()[n]) for n,w in parent.state_dict().items())
    assert all(int(opt.state[p]['step'])==a.steps for p in model.couple115.parameters())
    reports={}
    for label,rr in [('memory',memory),('query',query),('fresh_values',fresh)]:
        before=inspect(parent,rr);after=inspect(model,rr)
        if label!='fresh_values':
            archived_report=m[label+'_final']
            assert [r['response_hex'] for r in before['responses']]==[r['response_hex'] for r in archived_report['responses']]
        model.scale115=0.;disabled=inspect(model,rr);model.scale115=1.
        assert disabled==before
        reports[label]={'baseline':before,'final':after}
        print('COUPLING115_PANEL '+json.dumps({'panel':label,'baseline':before['overall'],'final':after['overall'],
                    'by_category':after['by_category']},allow_nan=False),flush=True)
    assert digest(a.parent)==sha
    checks={'memory_exact':reports['memory']['final']['overall']['exact']>reports['memory']['baseline']['overall']['exact'],
            'query_exact':reports['query']['final']['overall']['exact']>reports['query']['baseline']['overall']['exact'],
            'fresh_both_exact':reports['fresh_values']['final']['overall']['both_pair_exact']>reports['fresh_values']['baseline']['overall']['both_pair_exact'],
            'human_single_turn_exact_parity':True,'optimizer_history_exact':True}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'chat115':model.state_dict(),'optimizer115':final_opt,'parent_sha256':sha,'additional_steps':a.steps,
                'data_sha256':manifest['sha256'],'selected_chat_gain':ck['selected_chat_gain'],
                'coupling_strengths':STRENGTHS,'scale115':1.,'inherited_steps':expected},a.out.with_suffix('.pt'))
    out={'report_stage':'final','parent_sha256':sha,'train_pairs':len(train),'trace':trace,'reports':reports,'checks':checks,
         'optimizer_groups':len(opt.param_groups),'inherited_parameters_unchanged':True,'human_single_turn_records':len(human),
         'scope':'train-only synthetic coupling; reused memory/query panels and fresh values on existing query templates; no production promotion'}
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
    print('COUPLING115_FINAL '+json.dumps({'checks':checks,'train_pairs':len(train),'groups':len(opt.param_groups)},allow_nan=False),flush=True)
if __name__=='__main__':main()
