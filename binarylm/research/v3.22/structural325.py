"""v3.25: evidence-directed, function-preserving allocation of wide FF capacity."""
import math
import torch
from field320 import GrowthField
from differentiate321 import widen_ff
from associative322 import expand_addresses

class Evidence:
    def __init__(self, model, decay=.9):
        self.decay=decay
        self.energy=[torch.zeros(b.ff[1].out_features) for b in model.core.banks]
        self.count=0

    @torch.no_grad()
    def observe(self,model):
        for i,b in enumerate(model.core.banks):
            a,c=b.ff[1],b.ff[3]
            # First-order loss sensitivity of the existing neuron parameters.
            # Not a direct estimate of the utility of future capacity.
            g=(a.weight.grad.float().square().mean(1)+
               c.weight.grad.float().square().mean(0)+
               a.bias.grad.float().square()).sqrt().cpu()
            self.energy[i].lerp_(g,1-self.decay)
        self.count+=1

    def allocation(self,mode,total_pairs):
        scores=torch.stack([v.square().mean().sqrt() for v in self.energy])
        if mode=="uniform":
            weights=torch.ones(6)/6
        else:
            z=(scores+1e-20).log()
            z=((z-z.mean())/(z.std(unbiased=False)+1e-6)).clamp(-2,2)
            weights=.5/6+.5*z.softmax(0)
        exact=weights.double()/weights.double().sum()*total_pairs
        n=exact.floor().long()
        n[(exact-n).argsort(descending=True)[:total_pairs-int(n.sum())]]+=1
        assert int(n.sum())==total_pairs
        return n.tolist(),scores.tolist()

@torch.no_grad()
def grow(model,state,opt,evidence,mode):
    assert mode in ("uniform","adaptive","seeded")
    assert evidence.count>0
    old_count=sum(p.numel() for p in model.parameters())
    banks=model.core.banks
    old_widths=[b.ff[1].out_features for b in banks]
    assert old_widths==[2104]*6
    pairs,scores=evidence.allocation(mode,(8000-2104)*6//2)
    state=expand_addresses(model,state,1056,opt,"paired_memory",.25)
    for i,(b,n) in enumerate(zip(banks,pairs)):
        ff=b.ff
        k=old_widths[i]
        target=k+2*n
        if mode=="seeded":
            # Rank by accumulated strict-past gradient evidence, then
            # perturb repeated high-sensitivity parents. Identical incoming
            # pairs with opposite outgoing columns preserve the old function.
            ids=evidence.energy[i].argsort(descending=True)
            ids=ids[torch.arange(n)%max(1,k//4)]
            A=ff[1].weight[ids].clone()
            bias=ff[1].bias[ids].clone()
            W=ff[3].weight[:,ids].clone()
            A+=torch.randn_like(A)*(.02*A.square().mean(1,keepdim=True).sqrt())
            bias+=torch.randn_like(bias)*(.02*bias.square().mean().sqrt())
            W*=.5
        widen_ff(ff,target,"paired",opt,True,.25)
        if mode=="seeded":
            ff[1].weight[k::2].copy_(A)
            ff[1].weight[k+1::2].copy_(A)
            ff[1].bias[k::2].copy_(bias)
            ff[1].bias[k+1::2].copy_(bias)
            ff[3].weight[:,k::2].copy_(W)
            ff[3].weight[:,k+1::2].copy_(-W)
    new_count=sum(p.numel() for p in model.parameters())
    assert old_count==50209389 and new_count==128008605,(old_count,new_count)
    assert {id(p) for g in opt.param_groups for p in g["params"]}=={id(p) for p in model.parameters()}
    return state,dict(before=old_count,after=new_count,old_widths=old_widths,
                      widths=[b.ff[1].out_features for b in banks],addresses=model.addresses,
                      pairs=pairs,gradient_scores=scores,observations=evidence.count)
