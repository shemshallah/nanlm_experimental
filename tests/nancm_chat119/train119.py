"""Fit the latent mixture and release hazard, preserving all v118 tensors.
Synthetic retrieval and real human-instruction records with unrelated prior
conversation are calibrated separately. Natural histories are constructed,
not claimed to be authentic multi-turn dialogues.
"""
import argparse,copy,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import EOT,batch,load_data
from field118 import Chat118
from field119 import Chat119
from train115 import digest,values
from train118 import recover_pairs
from train117 import vary
from curriculum116 import pairs116
from query112 import query_pairs
from memory111 import build_pairs

def natural(rows,seed,count):
    rng=np.random.default_rng(seed);out=[];seen=set()
    for i in rng.permutation(len(rows)):
        p,y,key,cat=rows[i]
        if len(y)>64 or b'\nUser: ' in p or key in seen:continue
        for j in rng.integers(0,len(rows),size=12):
            pp,yy,k,_=rows[j]
            if i==j or b'\nUser: ' in pp:continue
            history=pp+yy[:-1]+b'\n'
            if len(history+p)>320 or y[:-1] in history:continue
            out.append((history+p,y,key,cat));seen.add(key);break
        if len(out)==count:break
    assert len(out)==count
    return out

@torch.no_grad()
def cache(parent,rows,retrieval):
    maxp=max(len(r[0]) for r in rows);maxy=max(len(r[1]) for r in rows)
    pack={k:[] for k in ('anchor','path','ids','valid','keys','q','y','pos')}
    for i in range(0,len(rows),8):
        rr=rows[i:i+8];x,y,p=batch(rr);h,_=parent.gru(parent.embed(x));ix=torch.arange(len(rr))
        a=h[ix,p-1];mem=parent.memory(h,x,p)
        assert len(mem)==8 and (mem[5][2]==1).all()
        path=parent.start117(a,mem);pad=maxp-mem[2].shape[1]
        prob=parent(x,p).double().softmax(-1)
        at=p[:,None]-1+torch.arange(maxy)[None]
        ok=at<x.shape[1];at=at.clamp_max(x.shape[1]-1)
        target=y[ix[:,None],at].masked_fill(~ok,-100)
        pos=torch.tensor([r[0].find(r[1][:-1]) if retrieval else -1 for r in rr])
        if retrieval:assert (pos>=0).all()
        v=dict(anchor=a,path=F.pad(path,(0,pad)),ids=F.pad(mem[2],(0,pad)),
               valid=F.pad(mem[3],(0,pad),value=False),keys=F.pad(mem[4],(0,0,0,pad)),
               q=prob[ix[:,None],at],y=target,pos=pos)
        for k,t in v.items():pack[k].append(t.detach())
    return {k:torch.cat(v,0) for k,v in pack.items()}

def objective(model,pack,ix,retrieval):
    d={k:v[ix] for k,v in pack.items()}
    ids,valid,q,y=d['ids'],d['valid'],d['q'],d['y']
    path=model.start119(d['anchor'],d['path'],ids,q[:,0])
    hz=model.hazards119(d['keys'],ids,valid)
    nll=[];mask=[];release=[];rm=[]
    for j in range(y.shape[1]):
        target=y[:,j];ok=target>=0
        h=torch.zeros_like(hz) if j==0 else hz
        law=model.law119(q[:,j],path,ids,h)
        prob=law.gather(-1,target.clamp_min(0)[:,None])
        nll.append(-prob[:,0].clamp_min(1e-30).log()*ok)
        mask.append(ok)
        if retrieval and j>0:
            pos=d['pos']+j
            at=pos.clamp_max(ids.shape[1]-1)
            use=ok&(pos<ids.shape[1])&valid.gather(-1,at[:,None])[:,0]
            stop=hz.gather(-1,at[:,None])[:,0].clamp(1e-7,1-1e-7)
            release.append(F.binary_cross_entropy(stop,(target==EOT).double(),reduction='none')*use)
            rm.append(use)
        nxt=model.update119(path,ids,valid,h,target.clamp_min(0),prob)
        path=torch.where(ok[:,None],nxt,path)
    ce=(torch.stack(nll,1).sum(1)/torch.stack(mask,1).sum(1).clamp_min(1)).mean()
    aux=torch.stack(release,1).sum()/torch.stack(rm,1).sum().clamp_min(1) if release else ce*0.
    return ce,aux

def generate(net,prompt,budget=40):
    state,anchor,q=net.prefill(prompt);raw=bytearray();first=int(q.argmax())
    for _ in range(budget):
        b=int(q.argmax());raw.append(b)
        if b==EOT:break
        state,q=net.advance(state,anchor,b)
    return bytes(raw),first

@torch.no_grad()
def evaluate(net,pairs):
    out=[]
    for pair in pairs:
        for r,o in ((pair[0],pair[1]),(pair[1],pair[0])):
            p,y,_,cat=r;raw,first=generate(net,p)
            out.append(dict(prompt=p.decode(),target=y[:-1].decode(),alternative=o[1][:-1].decode(),category=cat,
                response_hex=raw.hex(),response=raw.removesuffix(bytes([EOT])).decode(errors='replace'),
                exact=raw==y,eot=raw.endswith(bytes([EOT])),first_correct=first==y[0],target_present=y[:-1] in raw))
    stats={k:sum(r[k] for r in out) for k in ('exact','eot','first_correct','target_present')}
    stats.update(n=len(out),both_pair_exact=sum(a['exact'] and b['exact'] for a,b in zip(out[::2],out[1::2])))
    return {'overall':stats,'responses':out}

@torch.no_grad()
def human_eval(net,rows):
    bits=0.;n=0;records=[]
    for i in range(0,len(rows),8):
        x,y,p=batch(rows[i:i+8]);z=net(x,p).double()
        bits+=float(F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction='sum'))/math.log(2.)
        n+=int((y>=0).sum())
    for p,y,_,cat in rows[:12]:
        raw,_=generate(net,p,96)
        records.append(dict(prompt=p.decode(),reference=y[:-1].decode(),response=raw.removesuffix(bytes([EOT])).decode(errors='replace'),
                            eot=raw.endswith(bytes([EOT])),response_hex=raw.hex()))
    return {'bpb':bits/n,'bytes':n,'n':len(rows),'responses':records}

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','parent-metrics','data','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=384);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(11901)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    m=json.loads(a.parent_metrics.read_text())
    assert m['report_stage']=='final' and m['parent_sha256']==ck['parent_sha256']
    assert all(ck['scale'+str(v)]==1. for v in (115,116,117,118))
    parent=Chat118().eval().requires_grad_(False);parent.scale118=1.;parent.load_state_dict(ck['chat118'])
    model=Chat119().eval().requires_grad_(False)
    missing=model.load_state_dict(ck['chat118'],strict=False)
    assert not missing.unexpected_keys and all('119' in n for n in missing.missing_keys)
    params=dict(model.named_parameters());tags=('97','99','100','103','106','112','115','116','117','118')
    groups=[[n for n in params if not any(k in n for k in tags+('119',))]]
    groups.extend([[n for n in params if k in n] for k in tags])
    opt=torch.optim.AdamW([params[n] for n in groups[0]],lr=.0001)
    for names in groups[1:]:opt.add_param_group({'params':[params[n] for n in names]})
    opt.load_state_dict(ck['optimizer118'])
    expected=[5888,5120,3584,3072,2560,1792,384,256,384,512,512]
    for names,s in zip(groups,expected):
        assert all(int(opt.state[params[n]]['step'])==s for n in names)
        for n in names:
            for k in ('exp_avg','exp_avg_sq'):assert opt.state[params[n]][k].shape==params[n].shape
    old=copy.deepcopy(opt.state_dict());fresh=[p for n,p in params.items() if '119' in n]
    opt.add_param_group({'params':fresh,'lr':.001,'weight_decay':.01})
    panels={k:recover_pairs(v['final']) for k,v in m['reports'].items()}
    heldout=set().union(*(values(v) for v in panels.values()))
    train=vary(pairs116(11911,32,False)+query_pairs(11912,16,False)+build_pairs(11913,12,False),11914,heldout,False)
    panels['fresh_length119']=vary(pairs116(11907,8,True),11908,heldout|values(train),True)
    assert not values(train)&(heldout|values(panels['fresh_length119']))
    real_train,dev,manifest=load_data(a.data);assert manifest['sha256']==ck['data_sha256']
    natural_train=natural(real_train,11921,128);natural_dev=natural(dev,11922,64)
    assert not {r[2] for r in natural_train}&{r[2] for r in natural_dev}
    human=[r for r in dev if b'\nUser: ' not in r[0]][:128];assert len(human)==128
    def parity():
        with torch.no_grad():
            for i in range(0,len(human),8):
                x,y,p=batch(human[i:i+8]);assert torch.equal(model(x,p),parent(x,p))
    parity()
    rp=cache(parent,[r for pair in train for r in pair],True)
    npack=cache(parent,natural_train,False)
    for p in fresh:p.requires_grad_(True)
    model.scale119=1.
    rng=np.random.default_rng(11915);trace=[]
    for i in range(a.steps):
        ri=torch.tensor(rng.integers(0,len(rp['y']),size=16))
        ni=torch.tensor(rng.integers(0,len(npack['y']),size=8))
        ce,hz=objective(model,rp,ri,True)
        nc,_=objective(model,npack,ni,False)
        loss=ce+.4*hz+.7*nc
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(fresh,1.,error_if_nonfinite=True);opt.step()
        if i in (0,a.steps-1) or (i+1)%96==0:
            t=dict(step=i+1,retrieval_ce=float(ce.detach()),hazard_ce=float(hz.detach()),natural_ce=float(nc.detach()))
            trace.append(t);print('LATENT119_TRACE '+json.dumps(t),flush=True)
    model.eval().requires_grad_(False);parity()
    with torch.no_grad():
        for r in [r for pair in train[:4] for r in pair]+natural_train[:4]:
            x,y,p=batch([r]);law=model(x,p).double().softmax(-1)
            state,anchor,q=model.prefill(r[0])
            for j,b in enumerate(r[1]):
                np.testing.assert_allclose(q,law[0,len(r[0])-1+j].numpy(),rtol=1e-4,atol=1e-6)
                state,q=model.advance(state,anchor,b)
    final=opt.state_dict();assert final['param_groups'][:11]==old['param_groups']
    for pid,st in old['state'].items():
        for k,v in st.items():
            vv=final['state'][pid][k];assert torch.equal(v,vv) if torch.is_tensor(v) else v==vv
    assert all(torch.equal(w,model.state_dict()[n]) for n,w in parent.state_dict().items())
    assert all(int(opt.state[p]['step'])==a.steps for p in fresh)
    reports={}
    for label,rr in panels.items():
        before=evaluate(parent,rr);after=evaluate(model,rr)
        if label!='fresh_length119':assert [r['response_hex'] for r in before['responses']]==[r['response_hex'] for r in m['reports'][label]['final']['responses']]
        model.scale119=0.;disabled=evaluate(model,rr);model.scale119=1.;assert disabled==before
        reports[label]={'baseline':before,'final':after}
        print('LATENT119_PANEL '+json.dumps({'panel':label,'baseline':before['overall'],'final':after['overall']},allow_nan=False),flush=True)
    natural_report={'baseline':human_eval(parent,natural_dev),'final':human_eval(model,natural_dev)}
    print('LATENT119_HUMAN '+json.dumps({k:{j:v for j,v in x.items() if j!='responses'} for k,x in natural_report.items()}),flush=True)
    assert digest(a.parent)==sha
    checks={k:v['final']['overall']['exact']>=v['baseline']['overall']['exact'] for k,v in reports.items()}
    checks.update(fresh_pair_improved=reports['fresh_length119']['final']['overall']['both_pair_exact']>reports['fresh_length119']['baseline']['overall']['both_pair_exact'],
                  natural_bpb_nonregression=natural_report['final']['bpb']<=natural_report['baseline']['bpb']+1e-5,
                  human_parity=True,optimizer_history_exact=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'chat119':model.state_dict(),'optimizer119':final,'parent_sha256':sha,'additional_steps':a.steps,
       'data_sha256':manifest['sha256'],'selected_chat_gain':ck['selected_chat_gain'],'scale115':1.,'scale116':1.,'scale117':1.,'scale118':1.,'scale119':1.,
       'inherited_steps':expected},a.out.with_suffix('.pt'))
    out=dict(report_stage='final',parent_sha256=sha,train_pairs=len(train),human_train=len(natural_train),
       trace=trace,reports=reports,natural=natural_report,checks=checks,optimizer_groups=len(opt.param_groups),promotion=False,
       scope='synthetic retrieval and constructed multi-turn human instruction histories; no independent natural multi-turn claim')
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
    print('LATENT119_FINAL '+json.dumps(dict(checks=checks,train_pairs=len(train),groups=len(opt.param_groups))),flush=True)
if __name__=='__main__':main()
