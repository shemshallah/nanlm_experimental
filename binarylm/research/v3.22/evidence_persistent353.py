"""v3.43: persistent collision-checked semantic predictive assimilation.

Sufficient statistics for a nonnegative linear semantic kernel are acquired
online in exact tagged slots. Raw context tags never share statistics after
a collision. The acquired quantity can be either a posterior observation
law or a local correction to the native forecast.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from nangenesis341 import NaNGenesis
from backend342 import configure

def acquire(tag,slot,valid,write,old=None,slots=4096,write_valid=None):
    if write_valid is None:write_valid=valid
    # tag,slot,valid: [B,H,T]; write: [B,H,T,C].
    # Query t reads only valid acquisitions j<t, after the latest conflict.
    B,H,T=tag.shape;C=write.shape[-1];dev=tag.device
    if old is None:
        oldtag=tag.new_zeros(B,H,slots)
        table=write.new_zeros(B,H,slots,C)
    else:oldtag,table=old
    j=torch.arange(T,device=dev)
    past=j[None,:]<j[:,None]
    same_slot=slot[...,None]==slot[...,None,:]
    same_tag=tag[...,None]==tag[...,None,:]
    available=past&write_valid[...,None,:]&same_slot
    conflict=available&~same_tag
    last_conflict=torch.where(conflict,j,-1).amax(-1)
    eligible=available&same_tag&(j>last_conflict[...,None])
    seen=table.gather(2,slot[...,None].expand(-1,-1,-1,C))
    previous_tag=oldtag.gather(2,slot)
    keep=(previous_tag==tag)&(last_conflict<0)
    prior=seen*keep[...,None]+eligible.to(write.dtype)@write
    prior=prior*valid[...,None]
    # Exact causal eviction: write the last valid event of each slot.
    # Its prior already excludes all statistics preceding a collision.
    with torch.no_grad():
        last=tag.new_full((B,H,slots),-1)
        last.scatter_reduce_(2,slot,torch.where(write_valid,j,-1),reduce="amax",include_self=True)
        safe=last.clamp_min(0)
        post=(prior.detach()+write.detach()).gather(2,safe[...,None].expand(-1,-1,-1,C))
        newtable=torch.where(last[...,None]>=0,post,table)
        newtag=torch.where(last>=0,tag.gather(2,safe),oldtag)
    return prior,(newtag,newtable)

class EvidencePersistent(nn.Module):
    lengths=(4,8,12,16,24,32)
    slots=4096
    semantic_dim=4
    def __init__(self,scale,mode):
        super().__init__()
        assert mode in ("posterior","residual")
        self.mode=mode
        self.trunk=configure(NaNGenesis(scale),"cached")
        self.trunk.requires_grad_(False)
        self.trunk.eval()
        K=12*self.trunk.rank+2
        self.coordinates=nn.Linear(K,6*self.semantic_dim,bias=False)
        self.semantic=nn.Parameter(torch.zeros(6))
        self.router=nn.Linear(K+12,6)
        nn.init.zeros_(self.router.weight);nn.init.zeros_(self.router.bias)
        self.gain=nn.Parameter(torch.tensor(0.))
        self.disabled=False
        self.raw_only=False
        self.last_base=None
        self.last_support=None
        self.last_routes=None
        self.last_correction=None
    def train(self,mode=True):
        super().train(mode)
        self.trunk.eval()
        return self
    def forward(self,x,s=None):
        base,mem=(None,None) if s is None else s
        with torch.no_grad():
            n,base,e,k,ob=self.trunk(x,base)
        return self.predict_from_trunk(x,n,base,k,mem)

    def predict_from_trunk(self,x,n,base,k,mem,trusted=True):
        self.last_base=n
        self.last_support=self.last_routes=self.last_correction=None
        if self.disabled:return n,(base,None)
        B,T=x.shape;D=self.semantic_dim
        z=(n[...,1]-n[...,0]).detach()
        p=n[...,1].detach().exp()
        features=torch.cat((k.float(),z.clamp(-8,8)[...,None]/8),-1)
        q=F.normalize(self.coordinates(features).reshape(B,T,6,D).transpose(1,2).float(),dim=-1)
        if mem is None:
            tail=x.new_zeros(B,32)
            old=None;clock=0;run=0
        else:tail,old,clock,run=mem
        joined=torch.cat((tail,x),1)
        raw=joined.unfold(1,32,1)[:,:T]
        tags=torch.stack([(raw[...,-L:]*(1<<torch.arange(L-1,-1,-1,device=x.device))).sum(-1) for L in self.lengths],1)
        # For short contexts this is injective; longer contexts have bounded
        # direct-mapped capacity, but complete tags enforce exact identity.
        slot=((tags^(tags>>12)^(tags>>24))*65599)&(self.slots-1)
        pos=torch.arange(T,device=x.device)+clock
        valid=(pos[None,None,:]>=x.new_tensor(self.lengths)[None,:,None]).expand(B,-1,-1)
        write_valid=((torch.arange(T,device=x.device)+run)[None,None,:]>=x.new_tensor(self.lengths)[None,:,None]).expand(B,-1,-1) if trusted else torch.zeros_like(valid)
        v=torch.stack((torch.ones_like(p),x.float(),p,p*(1-p)),-1)
        v=v[:,None].expand(-1,6,-1,-1)
        write=torch.cat((v,(v[...,None]*q[...,None,:]).flatten(-2)),-1)*write_valid[...,None]
        prior,new=acquire(tags,slot,valid,write,old,self.slots,write_valid)
        # Kernel 1+lambda*q_t dot q_j, lambda in [0,1]. Store its exact
        # sufficient moments, not a list of past episodes.
        lam=torch.zeros_like(self.semantic) if self.raw_only else self.semantic.sigmoid()
        weighted=prior[...,:4]+lam[None,:,None,None]*(prior[...,4:].reshape(B,6,T,4,D)*q[...,None,:]).sum(-1)
        count,ones,expected,fisher=weighted.unbind(-1)
        count=count.clamp_min(0)
        ones=ones.clamp_min(0).minimum(count)
        expected=expected.clamp_min(0).minimum(count)
        fisher=fisher.clamp_min(0)
        if self.mode=="posterior":
            post=((ones+8*p[:,None])/(count+8)).clamp(1e-6,1-1e-6)
            innovation=(torch.logit(post)-z[:,None]).clamp(-4,4)
        else:
            # Local regularized diagonal-Fisher log-odds correction.
            innovation=((ones-expected)/(fisher+2.)).clamp(-4,4)
        # No evidence => exactly zero correction, independent of rounding.
        innovation=torch.where(count>0,innovation,0.)
        evidence=count.log1p().transpose(1,2)
        delta=innovation.transpose(1,2)
        score=self.router(torch.cat((features,evidence,delta),-1))+evidence
        weights=score.softmax(-1)
        correction=self.gain.tanh()*(weights*delta).sum(-1)
        newz=z+correction
        lp=torch.stack((F.logsigmoid(-newz),F.logsigmoid(newz)),-1)
        # At gain=0 the native law is preserved to rounding tolerance.
        self.last_support=count.detach().mean((0,2))
        self.last_routes=weights.detach().mean((0,1))
        self.last_correction=correction.detach().square().mean().sqrt()
        return lp,(base,(joined[:,-32:].clone(),new,clock+T,run+T if trusted else 0))

def test_eviction():
    # A deliberately adversarial collision stream, not a model trial.
    tag=torch.tensor([[[7,7,9,7,7,9,9]]])
    slot=torch.zeros_like(tag);valid=torch.ones_like(tag,dtype=torch.bool)
    write=torch.ones((*tag.shape,1))
    allprior,allstate=acquire(tag,slot,valid,write,slots=1)
    assert allprior.flatten().tolist()==[0,1,0,0,1,0,1]
    for cut in range(1,tag.shape[-1]):
        a,st=acquire(tag[:,:,:cut],slot[:,:,:cut],valid[:,:,:cut],write[:,:,:cut],slots=1)
        b,st=acquire(tag[:,:,cut:],slot[:,:,cut:],valid[:,:,cut:],write[:,:,cut:],st,slots=1)
        assert torch.equal(torch.cat((a,b),2),allprior)
        assert all(torch.equal(x,y) for x,y in zip(st,allstate))
    return True
