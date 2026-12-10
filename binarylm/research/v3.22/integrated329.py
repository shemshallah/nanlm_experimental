"""v3.29: routed hereditary growth, corrected sibling asymmetry."""
import torch
from structural325 import Evidence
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
    unique=int((counts>0).sum())
    assert n>=2*unique and torch.equal(parents[:unique],parents[unique:2*unique])
    relative=torch.where((shape//unique)%2==0,.75,1.25).to(base.dtype)
    mass=base.new_zeros(k).scatter_add_(0,parents,relative)
    coeff=.5*relative/mass[parents]
    ratio=coeff[unique:2*unique]/coeff[:unique]
    assert float((ratio-5/3).abs().max())<1e-5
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
    return dict(sibling_coefficient_ratio=float(ratio.mean()),unique_parents=int((counts>0).sum()),
                max_descendants=int(counts.max()),
                min_coefficient=float(coeff.min()),
                max_coefficient=float(coeff.max()))


@torch.no_grad()
def grow(model,state,opt,evidence,mode,routing):
    assert mode in ("uniform","gradient","joint")
    before=sum(p.numel() for p in model.parameters())
    assert before==50215701
    total=(8000-2104)*6//2
    scores=torch.stack([v.square().mean().sqrt() for v in evidence.energy])
    z=(scores+1e-20).log()
    z=((z-z.mean())/(z.std(unbiased=False)+1e-6)).clamp(-2,2)
    g=z.softmax(0)
    route=routing.double().clamp_min(0)
    route=route/route.sum()
    if mode=="uniform":weights=torch.ones(6,dtype=torch.double)/6
    elif mode=="gradient":weights=.5/6+.5*g.double()
    else:weights=.5/6+.25*g.double()+.25*route
    exact=weights/weights.sum()*total
    pairs=exact.floor().long()
    pairs[(exact-pairs).argsort(descending=True)[:total-int(pairs.sum())]]+=1
    assert int(pairs.sum())==total
    state=expand_addresses(model,state,1056,opt,"paired_memory",.25)
    details=[]
    for i,(bank,n) in enumerate(zip(model.core.banks,pairs.tolist())):
        k=bank.ff[1].out_features
        top=evidence.energy[i].argsort(descending=True)[:k//4]
        parents=top[torch.arange(2*n)%len(top)]
        details.append(split_ff(bank.ff,parents,opt))
    after=sum(p.numel() for p in model.parameters())
    assert after==128014917,(before,after)
    assert {id(p) for g in opt.param_groups for p in g["params"]}=={id(p) for p in model.parameters()}
    return state,dict(before=before,after=after,widths=[b.ff[1].out_features for b in model.core.banks],
                      addresses=model.addresses,pairs=pairs.tolist(),gradient_scores=scores.tolist(),
                      routing=route.tolist(),allocation=weights.tolist(),observations=evidence.count,split_details=details)

@torch.no_grad()
def sibling_diversity(model):
    values=[]
    for bank in model.core.banks:
        w=bank.ff[1].weight
        k=2104; u=k//4
        a=w[k:k+u].float(); b=w[k+u:k+2*u].float()
        relative=(a-b).norm(dim=-1)/(a.norm(dim=-1)+b.norm(dim=-1)).clamp_min(1e-12)
        values.append(dict(mean_relative_distance=float(relative.mean()),
                           fraction_distinct=float((relative>1e-6).float().mean())))
    return values
