"""Matched six-bank fresh-weight operator experiments; CPU reference."""
import argparse,hashlib,json,math,time,os
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from train_morph import gaps,depthmix,combine
from morphology import Context,Suffix
from multiscale_bits import MultiLattice
from model import detach
from reciprocal294 import SymbioticLattice,Joint,Trajectory,future_loss
from symbiotic293 import Fusion
from projection294 import ProjectedLattice
from conditional294 import Conditional
from directional294 import Directional
from ridge294 import RidgeLattice
from constitute295 import ConstitutedLattice
from predictive_operators import Operators,Sparse,NeuralOperator

def stats(arr,mode):
    rows=[]
    for b in arr:
        if mode=='suffix':r=Suffix().run(b)
        elif mode.startswith('mix_'):r=Operators(mode[4:]).run(b)
        else:
            r=Context(32).run(b)
            if mode=='joint_sparse':r=np.concatenate((r,Sparse().run(b),Sparse(True).run(b)),1)
        rows.append(r)
    return torch.tensor(np.stack(rows))

def predict(n,b,c,mode,state):
    if mode=='depth32':return depthmix(n,c,b,state)
    if mode in ('suffix','mix_literal','mix_sparse'):return combine(n,c,b,state)
    if state is None:state=[NeuralOperator(c.shape[-2]) for _ in range(b.shape[0])]
    l=(n[...,1]-n[...,0]).clamp(-8,8)
    a=np.stack([op.run(bb,cc,ll) for op,bb,cc,ll in zip(state,b.detach().cpu().numpy(),c.detach().cpu().numpy(),l.detach().cpu().numpy())]);a=torch.as_tensor(a,device=n.device)
    z=(a[...,0]+a[...,1]*l).clamp(-16,16);return torch.stack((F.logsigmoid(-z),F.logsigmoid(z)),-1),state

def make_fusion(mode,legacy,capacity):
    if mode.startswith('delta_'):return Directional(capacity,episodic=mode.endswith('_full'))
    if mode.startswith('conditional_'):
        return Conditional(legacy,capacity,{'conditional_global':0,'conditional_raw':1,'conditional_neural':2,'conditional_random':3,'conditional_full':1}[mode])
    return Joint(legacy,capacity)

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['compose_wide','compose_widebiased','compose_wideblock','compose_wide_last','compose_wide_full','compose_shared_full','compose_shared_last','compose_shared','compose_residual','compose_residualreverse','compose_residualdetached','compose_residualwrong','compose_residual_last','compose_residual_full','compose_parallel','compose_local','compose_fixed','compose_mean','compose_dynamic','compose_cross','compose_dynamic_last','compose_dynamic_full','base','frozen','learned','scrambled','learned_full','frozen_full','legacy_full','project_base','project_frozen','project_isolated','project_joint','project_scrambled','project_full','conditional_global','conditional_raw','conditional_neural','conditional_random','conditional_full','delta_frozen','delta_learned','delta_full','delta_project','delta_project_full','ridge','ridge_local','ridge_decay','ridge_diagonal','ridge_full','ridge_first','ridge_last','ridge_alternate','ridge_last_full','credit_full','credit_shuffle_full','credit_neural_full','refresh_learned','refresh_frozen','refresh_scrambled'],default='base');p.add_argument('--seed',type=int,default=29301);p.add_argument('--width',type=int,default=48);p.add_argument('--steps',type=int,default=60);p.add_argument('--batch',type=int,default=4);p.add_argument('--chunk',type=int,default=128);p.add_argument('--eval-bits',type=int,default=2048);p.add_argument('--capacity',type=int,default=256);p.add_argument('--rank',type=int,default=4);p.add_argument('--dev',default='corpus/fresh291.bin');p.add_argument('--train',default='corpus/train.bin');p.add_argument('--out',required=True);p.add_argument('--horizon',type=int,default=4);p.add_argument('--aux',type=float,default=.5);a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);B,T=a.batch,a.chunk
    raw=[Path(f).read_bytes() for f in (a.train,a.dev)];tr,dv=[np.unpackbits(np.frombuffer(r,np.uint8)) for r in raw];starts=np.arange(B)*(len(tr)//B)+rng.integers(0,8,B);assert starts[-1]+a.steps*T<=len(tr);arr=np.stack([gaps(tr,i,a.steps*T,rng) for i in starts]);x=torch.tensor(arr).long();t0=time.monotonic();c=stats(arr,'joint_literal');model=SymbioticLattice(a.width,a.rank,learn_keys=a.mode.startswith('learned') or a.mode in ('scrambled','delta_learned','delta_full','refresh_learned','refresh_scrambled'));
    if a.mode.startswith('compose_'):
        torch.manual_seed(a.seed);model=ConstitutedLattice(a.width,a.rank,policy=a.mode.split('_')[1],where='last' if a.mode.endswith('_last') else 'all')
    if a.mode.startswith('ridge'):
        torch.manual_seed(a.seed);model=RidgeLattice(a.width,a.rank,mode='ridge' if a.mode=='ridge_full' else a.mode)
    if a.mode.startswith('project_') or a.mode.startswith('delta_project'):model=ProjectedLattice(a.width,a.rank,policy='joint' if a.mode=='project_joint' else 'frozen' if a.mode in ('project_base','project_frozen') else 'isolated');
    opt=torch.optim.AdamW(model.parameters(),lr=.001);s=None;credit_base=Fusion("base",a.capacity);legacy="full" if a.mode.endswith("_full") else "base";fusion=make_fusion(a.mode,legacy,a.capacity);mem=Trajectory(a.horizon,a.capacity,scrambled=a.mode in ("scrambled","project_scrambled","refresh_scrambled"));hist=[];prev_b=None;prev_s=None
    if a.mode.startswith("refresh_"):assert a.capacity==T
    for i in range(a.steps):
        b=x[:,i*T:(i+1)*T];cc=c[:,i*T:(i+1)*T]
        if a.mode.startswith('refresh_') and prev_b is not None:
            # Re-encode previous observed block using the current parameters.
            # The saved incoming state predates that block; no future observations.
            with torch.no_grad():_,_,_,fresh=model(prev_b,prev_s)
            mem.state=(fresh.detach(),prev_b)
        prev_s=detach(s);prev_b=b
        n,s,e,k=model(b,s);extra,law=mem.run(k,b) if a.mode not in ('base','legacy_full','project_base') and not a.mode.startswith(('conditional_','delta_','ridge','credit_','compose_')) else (None,None)
        lp=fusion.forward(n,b,cc,k,extra);nl=-n.gather(-1,b[...,None]).squeeze(-1)
        if a.mode.startswith('credit_'):
            ref=credit_base.forward(n.detach(),b,cc,k.detach())
            # Redistribute the same mean supervised weight toward observations
            # where prior experiential computation proved more useful.
            advantage=(lp.detach()-ref).gather(-1,b[...,None]).squeeze(-1)
            if a.mode=='credit_neural_full':advantage=(lp.detach()-n.detach()).gather(-1,b[...,None]).squeeze(-1)
            weight=(1.+2.*advantage.clamp(-1.,1.).tanh()).clamp(.25,3.)
            if a.mode=='credit_shuffle_full':weight=weight.roll(17,dims=1)
            weight=weight/weight.mean();nl=nl*weight
        loss=-lp.gather(-1,b[...,None]).mean()+nl.mean()-.25*e[1].gather(-1,b[:,None,:,None].expand(-1,8,-1,-1)).mean();loss=loss+(a.aux*future_loss(law,b,a.horizon) if law is not None else 0);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();s=detach(s);hist.append(float(-lp.detach().gather(-1,b[...,None]).mean()/math.log(2)))
        if (i+1)%20==0:print(a.mode,i+1,np.mean(hist[-20:]),flush=True)
    results={};model.eval()
    with torch.no_grad():
        for noise in (False,True):
            rows=[]
            for j,off in enumerate([3,32773,65537,98311]):
                L=a.eval_bits;b0=gaps(dv,off,L,np.random.default_rng(99100+j)) if noise else dv[off:off+L];b=torch.tensor(b0)[None].long();c=stats(b0[None],'joint_literal');s=None;f=make_fusion(a.mode,legacy,a.capacity);mem=Trajectory(a.horizon,a.capacity,scrambled=a.mode in ("scrambled","project_scrambled","refresh_scrambled"));parent=Fusion('base');ll=nl=acc=ab=0.
                for i in range(0,L,T):
                    v=b[:,i:i+T];cc=c[:,i:i+T];n,s,e,k=model(v,s);extra,law=mem.run(k,v) if a.mode not in ("base","legacy_full","project_base") and not a.mode.startswith(("conditional_","delta_","ridge","credit_","compose_")) else (None,None);lp=f.forward(n,v,cc,k,extra);q=parent.forward(n,v,cc,k);ll+=float(-lp.gather(-1,v[...,None]).sum()/math.log(2));nl+=float(-n.gather(-1,v[...,None]).sum()/math.log(2));ab+=float(-q.gather(-1,v[...,None]).sum()/math.log(2));acc+=int((lp.argmax(-1)==v).sum())
                rows.append(dict(offset=off,bits=L,bpb=ll/L,neural_bpb=nl/L,ablation_bpb=ab/L,accuracy=acc/L))
            results['noise' if noise else 'clean']=dict(rows=rows,**{k:float(np.mean([r[k] for r in rows])) for k in ('bpb','neural_bpb','ablation_bpb','accuracy')})
    res=dict(args=vars(a),parameters=sum(p.numel() for p in model.parameters()),bits=B*T*a.steps,starts=starts.tolist(),train_sha256=hashlib.sha256(raw[0]).hexdigest(),dev_sha256=hashlib.sha256(raw[1]).hexdigest(),seconds=time.monotonic()-t0,results=results,history=hist);Path(a.out).write_text(json.dumps(res,indent=2));print('DONE',[(k,v['bpb'],v['neural_bpb'],v['accuracy']) for k,v in results.items()],res['seconds'],flush=True)
if __name__=='__main__':main()
