"""v3.27: active hereditary splitting with exact initial function preservation."""
import torch
from structural325 import Evidence, grow as paired_grow
from differentiate321 import widen_ff
from associative322 import expand_addresses

@torch.no_grad()
def split_ff(ff, parents, opt):
    k=ff[1].out_features
    d=ff[1].weight.device
    parents=parents.to(d)
    assert isinstance(ff[2],torch.nn.GELU)
    n=parents.numel()
    a=ff[1].weight[parents].clone()
    b=ff[1].bias[parents].clone()
    counts=torch.bincount(parents,minlength=k)
    assert n>0
    # Retain half of an experienced neuron's contribution, divide the
    # remaining half among its descendants with unequal coefficients.
    base=ff[3].weight.clone()
    shape=torch.arange(n,device=d)
    relative=torch.where(shape%2==0,.75,1.25).to(base.dtype)
    mass=base.new_zeros(k).scatter_add_(0,parents,relative)
    coeff=.5*relative/mass[parents]
    offspring=base[:,parents]*coeff[None,:]
    retained=base*torch.where(counts>0,.5,1.).to(base.dtype)[None,:]
    widen_ff(ff,k+n,"random",opt,True,1.)
    ff[1].weight[k:].copy_(a)
    ff[1].bias[k:].copy_(b)
    ff[3].weight[:,:k].copy_(retained)
    ff[3].weight[:,k:].copy_(offspring)
    # The old outgoing coordinates have changed scale. Map their first
    # and second optimizer moments by the actual retained fraction.
    # This is a heuristic; AdamW update trajectories are not invariant.
    state=opt.state[ff[3].weight]
    fraction=torch.where(counts>0,.5,1.).to(base.dtype)[None,:]
    for name,power in (("exp_avg",1),("exp_avg_sq",2),("max_exp_avg_sq",2)):
        if name in state:state[name][:,:k].mul_(fraction.pow(power))
    # New moments remain zero. Verify coefficient conservation for each
    # parent independently rather than only aggregate output parity.
    check=base.new_zeros(k).scatter_add_(0,parents,coeff)
    assert float((check+fraction.squeeze(0)-1).abs().max())<1e-5
    return dict(unique_parents=int((counts>0).sum()),
                max_descendants=int(counts.max()),
                min_coefficient=float(coeff.min()),
                max_coefficient=float(coeff.max()))

@torch.no_grad()
def grow(model,state,opt,evidence,mode):
    if mode in ("seeded","adaptive"):
        return paired_grow(model,state,opt,evidence,mode)
    assert mode in ("split_uniform","split_adaptive")
    before=sum(p.numel() for p in model.parameters())
    assert before==50209389
    policy="uniform" if mode=="split_uniform" else "adaptive"
    pairs,scores=evidence.allocation(policy,(8000-2104)*6//2)
    state=expand_addresses(model,state,1056,opt,"paired_memory",.25)
    details=[]
    for i,(bank,n) in enumerate(zip(model.core.banks,pairs)):
        k=bank.ff[1].out_features
        # Uniformly cycle over the top quarter, using only prior gradient
        # evidence. The same parent selection applies to both split arms.
        top=evidence.energy[i].argsort(descending=True)[:k//4]
        parents=top[torch.arange(2*n)%len(top)]
        details.append(split_ff(bank.ff,parents,opt))
    after=sum(p.numel() for p in model.parameters())
    assert after==128008605
    assert {id(p) for g in opt.param_groups for p in g["params"]}=={id(p) for p in model.parameters()}
    return state,dict(before=before,after=after,widths=[b.ff[1].out_features for b in model.core.banks],
                      addresses=model.addresses,pairs=pairs,gradient_scores=scores,
                      observations=evidence.count,split_details=details)
