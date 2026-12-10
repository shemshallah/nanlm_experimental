"""Function-preserving address growth for resonance banks (four heads).
No target lookahead. Newly added key rows start at zero; seeded memory can
supply nonzero gradients without any initial change in the predictive law.
"""
import torch
from torch import nn
from resonance309 import ModeBank

@torch.no_grad()
def widen_address(bank,state,target,opt=None,policy='seeded',gain=.25):
    assert isinstance(bank,ModeBank) and bank.policy=='resonance_local'
    old=bank.qkv; a=bank.address//4; d=old.in_features; n=target//4; extra=n-a
    assert target%4==0 and extra>0 and old.bias is None
    # qkv layout: head-major key rows followed by unchanged value rows.
    idx=torch.cat((torch.arange(a,device=old.weight.device)[None,:]+torch.arange(4,device=old.weight.device)[:,None]*n,)).flatten()
    idx=torch.cat((idx,torch.arange(d,device=idx.device)+target))
    new=nn.Linear(d,target+d,bias=False,device=old.weight.device,dtype=old.weight.dtype)
    if policy not in ('fixed','key_random'):new.weight.zero_()
    elif policy=='key_random':new.weight.mul_(gain)
    new.weight[idx]=old.weight
    paired=policy in ('duplicate','paired_memory','paired_noise')
    if paired:
        assert extra==a
        z=old.weight[:4*a].reshape(4,a,d)*(.5**.5)
        new.weight[:target].reshape(4,n,d)[:,:a]=z
        new.weight[:target].reshape(4,n,d)[:,a:]=z
    if opt is not None:
        group=next(g for g in opt.param_groups if any(p is old.weight for p in g['params']))
        group['params']=[new.weight if p is old.weight else p for p in group['params']]
        prior=opt.state.pop(old.weight,{})
        if prior:
            out={}
            for k,v in prior.items():
                if torch.is_tensor(v) and v.shape==old.weight.shape:
                    z=torch.zeros_like(new.weight);z[idx]=v
                    if paired:
                        f=.5 if k in ('exp_avg_sq','max_exp_avg_sq') else .5**.5
                        z[:target].reshape(4,n,d)[:,:a]=v[:4*a].reshape(4,a,d)*f
                        z[:target].reshape(4,n,d)[:,a:]=v[:4*a].reshape(4,a,d)*f
                    out[k]=z
                else:out[k]=v
            opt.state[new.weight]=out
    bank.qkv=new;bank.address=target
    if state is None:return None
    pk,pv,m,modal=state
    def pad(x):
        if x is None:return None
        if paired:return torch.cat((x,x),-1)*(.5**.5)
        return torch.nn.functional.pad(x,(0,extra))
    if m is not None:
        # Seed rows from completed experience. The new query coordinates are
        # zero, so the seeded rows are initially unobservable, even to writes.
        if paired:
            if policy=='paired_memory':
                seed=m.roll(1,-2)*gain
            elif policy=='paired_noise':
                seed=torch.randn_like(m)*m.square().mean((-1,-2),keepdim=True).sqrt()*gain
            else:seed=torch.zeros_like(m)
            m=torch.cat((m*(.5**.5)+seed,m*(.5**.5)-seed),-2)
        elif policy=='seeded':
            ids=torch.arange(extra,device=m.device)%a
            sign=torch.where(torch.arange(extra,device=m.device)%2==0,1.,-1.).to(m.dtype)
            seed=m[...,ids,:]*sign[:,None]*gain
        elif policy=='noise':
            rms=m.square().mean((-1,-2),keepdim=True).sqrt()
            seed=torch.randn(*m.shape[:-2],extra,m.shape[-1],device=m.device,dtype=m.dtype)*rms*gain
        else:seed=m.new_zeros(*m.shape[:-2],extra,m.shape[-1])
        if not paired:m=torch.cat((m,seed),-2)
    return (pad(pk),pv,m,None if modal is None else tuple(pad(x) for x in modal))

@torch.no_grad()
def expand_addresses(model,s,target,opt=None,policy='seeded',gain=.25,selected=None):
    # ObjectField wraps SharedPhaseLattice state; latter wraps InternalCore.
    ss,os,prev=(None,None,None) if s is None else s
    bs=None if ss is None else ss[2]
    states=[None]*6 if bs is None else bs[1]
    selection=set(range(6) if selected is None else selected)
    states=[widen_address(b,st,target,opt,policy,gain) if i in selection else st for i,(b,st) in enumerate(zip(model.core.banks,states))]
    model.addresses=[b.address for b in model.core.banks]
    if s is None:return None
    ss=(*ss[:2],(bs[0],states),*ss[3:])
    return ss,os,prev
