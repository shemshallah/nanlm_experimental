"""v117 cached transport-gate learning. Inherited weights and optimizer
moments are preserved exactly. Variable-length training values; no heldout
answers are used by the gate or its training."""
import argparse,copy,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import EOT,batch,load_data
from field116 import Chat116
from field117 import Chat117
from train115 import archived,digest,values
from curriculum116 import pairs116
from query112 import query_pairs

def vary(pairs,seed,exclude,heldout):
    rng=np.random.default_rng(seed);used=set(exclude);out=[]
    def value():
        while True:
            s=''.join(rng.choice(list('abcdefghjkmnpqrstuvwxyz'),int(rng.integers(3,13))))
            if s not in used and (int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%10==0)==heldout:
                used.add(s);return s.encode()
    for a,b in pairs:
        av,bv=a[1][:-1],b[1][:-1]
        # Reject accidental collisions between short new values and the
        # surrounding prose rather than mislabel a source address.
        while True:
            aa,bb=value(),value()
            if aa[0]==bb[0]:continue
            new=[]
            for row,t in ((a,aa),(b,bb)):
                p=row[0].replace(av,b'\x01').replace(bv,b'\x02').replace(b'\x01',aa).replace(b'\x02',bb)
                if p.count(aa)!=1 or p.count(bb)!=1 or len(p)>320:break
                new.append((p,t+bytes([EOT]),hashlib.sha256(p).hexdigest(),row[3]))
            if len(new)==2:break
        out.append(tuple(new))
    return out

@torch.no_grad()
def cache(parent,rows):
    fs=[];qs=[];cs=[];ms=[];ys=[]
    for j in range(0,len(rows),8):
        rr=rows[j:j+8];x,y,p=batch(rr);h,_=parent.gru(parent.embed(x))
        ix=torch.arange(len(rr));anchor=h[ix,p-1];mem=parent.memory(h,x,p)
        # Same source posterior and causal shift as the deployed model.
        path=Chat117.start117(parent,anchor,mem);q=parent(x,p).double().softmax(-1)
        for i in range(x.shape[1]-int(p.min())):
            at=p+i;ok=at<x.shape[1];at=at.clamp_max(x.shape[1]-1)
            nextpath=Chat117.move117(path,mem[2],mem[3],x[ix,at])
            path=torch.where(ok[:,None],nextpath,path)
            prob=q[ix,at];target=y[ix,at]
            c,f,m=Chat117.read117(path,mem[2],prob,h[ix,at])
            use=ok&(target>=0)&(m[:,0]>0)
            for arr,v in zip((fs,qs,cs,ms,ys),(f,prob,c,m,target)):arr.append(v[use])
    return tuple(torch.cat(a,0) for a in (fs,qs,cs,ms,ys))

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','parent-metrics','data','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=512);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(11701)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    m=json.loads(a.parent_metrics.read_text())
    assert m['report_stage']=='final' and m['parent_sha256']==ck['parent_sha256']
    assert ck['scale115']==ck['scale116']==1.
    parent=Chat116().eval().requires_grad_(False);parent.scale116=1.;parent.load_state_dict(ck['chat116'])
    model=Chat117().eval().requires_grad_(False)
    missing=model.load_state_dict(ck['chat116'],strict=False)
    assert not missing.unexpected_keys and all('117' in n for n in missing.missing_keys)
    params=dict(model.named_parameters())
    tags=('97','99','100','103','106','112','115','116')
    groups=[[n for n in params if not any(k in n for k in tags+('117',))]]
    groups.extend([[n for n in params if k in n] for k in tags])
    opt=torch.optim.AdamW([params[n] for n in groups[0]],lr=.0001)
    for names in groups[1:]:opt.add_param_group({'params':[params[n] for n in names]})
    opt.load_state_dict(ck['optimizer116'])
    expected=[5888,5120,3584,3072,2560,1792,384,256,384]
    for names,s in zip(groups,expected):
        assert all(int(opt.state[params[n]]['step'])==s for n in names)
        for n in names:
            for k in ('exp_avg','exp_avg_sq'):assert opt.state[params[n]][k].shape==params[n].shape
    old=copy.deepcopy(opt.state_dict());fresh=list(model.gate117.parameters())
    opt.add_param_group({'params':fresh,'lr':.002,'weight_decay':.01})
    panels={k:archived(v['final']['responses']) for k,v in m['reports'].items()}
    heldout=set().union(*(values(v) for v in panels.values()))
    train=vary(pairs116(11711,32,False)+query_pairs(11712,16,False),11713,heldout,False)
    panels['variable_length']=vary(pairs116(11707,8,True),11708,heldout|values(train),True)
    assert not values(train)&(heldout|values(panels['variable_length']))
    real_train,dev,manifest=load_data(a.data);assert ck['data_sha256']==manifest['sha256']
    human=[r for r in dev if b'\nUser: ' not in r[0]][:128];assert len(human)==128
    def parity():
        with torch.no_grad():
            for i in range(0,len(human),8):
                x,y,p=batch(human[i:i+8]);assert torch.equal(model(x,p),parent(x,p))
    parity()
    rows=[r for p in train for r in p]
    f,q,c,mass,y=cache(parent,rows)
    assert len(y)>100 and int((y==EOT).sum())>0
    model.gate117.requires_grad_(True);model.scale117=1.
    rng=np.random.default_rng(11715);trace=[]
    for step in range(a.steps):
        ix=torch.tensor(rng.integers(0,len(y),size=128))
        z=model.mix117(q[ix],c[ix],f[ix],mass[ix])
        gold=z.gather(-1,y[ix,None]).squeeze(-1).clamp_min(1e-30)
        ce=-gold.log().mean()
        kl=(q[ix]*(q[ix].clamp_min(1e-30).log()-z.clamp_min(1e-30).log())).sum(-1).mean()
        loss=ce+.05*kl
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(fresh,1.,error_if_nonfinite=True);opt.step()
        if step in (0,a.steps-1) or (step+1)%128==0:
            t={'step':step+1,'ce':float(ce.detach()),'kl':float(kl.detach())}
            trace.append(t);print('TRAJECTORY117_TRACE '+json.dumps(t),flush=True)
    model.eval().requires_grad_(False)
    parity()
    # Cross-check full causal batch predictions with transactional runtime.
    with torch.no_grad():
        probe=rows[:8];x,y,p=batch(probe);z=model(x,p).double().softmax(-1)
        for i,(prompt,answer,*_) in enumerate(probe):
            s,a0,r=model.prefill(prompt)
            for j,b in enumerate(answer):
                np.testing.assert_allclose(r,z[i,len(prompt)-1+j].numpy(),rtol=6e-5,atol=8e-7)
                s,r=model.advance(s,a0,b)
    final=opt.state_dict();assert final['param_groups'][:9]==old['param_groups']
    for pid,state in old['state'].items():
        for k,v in state.items():
            vv=final['state'][pid][k];assert torch.equal(v,vv) if torch.is_tensor(v) else v==vv
    assert all(torch.equal(w,model.state_dict()[n]) for n,w in parent.state_dict().items())
    assert all(int(opt.state[p]['step'])==a.steps for p in fresh)

    def evaluate(net,pairs):
        records=[]
        with torch.no_grad():
            for pair in pairs:
                for prompt,target,*_ in pair:
                    s,a0,r=net.prefill(prompt);first=int(np.argmax(r));raw=bytearray()
                    for _ in range(40):
                        b=int(np.argmax(r));raw.append(b)
                        if b==EOT:break
                        s,r=net.advance(s,a0,b)
                    raw=bytes(raw)
                    records.append({'prompt':prompt.decode(),'target':target[:-1].decode(),'response_hex':raw.hex(),
                        'response':raw.removesuffix(bytes([EOT])).decode(errors='replace'),
                        'exact':raw==target,'eot':raw.endswith(bytes([EOT])),'first_correct':first==target[0],
                        'target_present':target[:-1] in raw})
        stats={k:sum(r[k] for r in records) for k in ('exact','eot','first_correct','target_present')}
        stats.update(n=len(records),both_pair_exact=sum(a['exact'] and b['exact'] for a,b in zip(records[::2],records[1::2])))
        return {'overall':stats,'responses':records}
    reports={}
    for label,rr in panels.items():
        before=evaluate(parent,rr);after=evaluate(model,rr)
        # The old audits use a 32-byte generation budget. Compare the shared
        # 32-byte prefix when the 40-byte rollout did not terminate earlier.
        if label!='variable_length':
            assert [r['response_hex'][:64] for r in before['responses']]==[r['response_hex'] for r in m['reports'][label]['final']['responses']]
        model.scale117=0.;disabled=evaluate(model,rr);model.scale117=1.
        assert disabled==before
        assert before['overall']['first_correct']==after['overall']['first_correct']
        reports[label]={'baseline':before,'final':after}
        print('TRAJECTORY117_PANEL '+json.dumps({'panel':label,'baseline':before['overall'],'final':after['overall']},allow_nan=False),flush=True)
    assert digest(a.parent)==sha
    checks={k:v['final']['overall']['exact']>=v['baseline']['overall']['exact'] for k,v in reports.items()}
    checks.update(human_parity=True,optimizer_history_exact=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'chat117':model.state_dict(),'optimizer117':final,'parent_sha256':sha,'additional_steps':a.steps,
        'data_sha256':manifest['sha256'],'selected_chat_gain':ck['selected_chat_gain'],'scale115':1.,'scale116':1.,'scale117':1.,
        'inherited_steps':expected},a.out.with_suffix('.pt'))
    out={'report_stage':'final','parent_sha256':sha,'train_pairs':len(train),'cached_positions':len(y),'cached_eot':int((y==EOT).sum()),
         'trace':trace,'reports':reports,'checks':checks,'optimizer_groups':len(opt.param_groups),'promotion':False}
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
    print('TRAJECTORY117_FINAL '+json.dumps({'checks':checks,'train_pairs':len(train),'cached_positions':len(y),'groups':len(opt.param_groups)}),flush=True)
if __name__=='__main__':main()
