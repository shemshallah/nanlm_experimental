"""v3.44: cross-context predictive equivalence on promoted persistent memory.

Two learned soft partitions of native phase/forecast features acquire
residual moments. The strict transfer arm subtracts all observations
with the current exact 8-bit history, including carried observations.
No labels, no test data, no changes to the underlying trained weights.
"""
import torch
from torch import nn
import torch.nn.functional as F
from persistent343 import PersistentField

def exclusive(tag,write,valid,table=None,cross=True):
    # tag B,T (injective raw 8-bit history); write B,H,T,C.
    B,H,T,C=write.shape
    if table is None:table=write.new_zeros(B,H,256,C)
    index=tag[:,None,:,None].expand(B,H,T,C)
    write=write*valid[:,None,:,None]
    # Strict prefix; zero at t=0. State is immutable to caller.
    global_prior=table.sum(2)[:,:,None]+torch.cat((write[:,:,:1]*0,write[:,:,:-1].cumsum(2)),2)
    if cross:
        j=torch.arange(T,device=tag.device)
        same=(tag[:,:,None]==tag[:,None,:])&(j[:,None]>j[None,:])
        same_prior=table.gather(2,index)+same[:,None].to(write.dtype)@write
        prior=global_prior-same_prior
    else:prior=global_prior
    with torch.no_grad():
        new=table.clone().scatter_add_(2,index,write.detach())
    return prior*valid[:,None,:,None],new

def test_exclusion():
    tag=torch.tensor([[1,2,1,3,2,1]])
    value=torch.tensor([[[[2.],[3.],[5.],[7.],[11.],[13.]]]])
    valid=torch.ones_like(tag,dtype=torch.bool)
    p,st=exclusive(tag,value,valid,cross=True)
    assert p.flatten().tolist()==[0.,2.,3.,10.,14.,21.],p
    for cut in range(1,6):
        a,s=exclusive(tag[:,:cut],value[:,:,:cut],valid[:,:cut],cross=True)
        b,s=exclusive(tag[:,cut:],value[:,:,cut:],valid[:,cut:],s,cross=True)
        assert torch.equal(torch.cat((a,b),2),p)
        assert torch.equal(s,st)
    return True

class EquivalenceField(nn.Module):
    heads=2
    classes=32
    def __init__(self,scale,mode):
        super().__init__()
        assert mode in ("all","cross")
        self.mode=mode
        self.parent=PersistentField(scale,"residual")
        self.parent.requires_grad_(False)
        self.parent.eval()
        K=12*self.parent.trunk.rank+2
        self.project=nn.Linear(K,self.heads*self.classes,bias=False)
        self.router=nn.Linear(K+2*self.heads,self.heads)
        nn.init.zeros_(self.router.weight);nn.init.zeros_(self.router.bias)
        self.gain=nn.Parameter(torch.zeros(()))
        self.raw_only=False # uniform semantic partition intervention
        self.disabled=False
        self.last_base=self.last_support=self.last_routes=None
        self.last_entropy=None
    def train(self,mode=True):
        super().train(mode)
        self.parent.eval()
        return self
    def forward(self,x,s=None):
        base,mem=(None,None) if s is None else s
        captured=[]
        handle=self.parent.trunk.register_forward_hook(lambda m,args,out:captured.append(out[3]))
        try:
            with torch.no_grad():
                n,base=self.parent(x,base)
        finally:handle.remove()
        assert len(captured)==1
        k=captured[0].detach()
        self.last_base=n
        self.last_support=self.last_routes=self.last_entropy=None
        if self.disabled:return n,(base,None)
        B,T=x.shape;H=self.heads;K=self.classes
        z=(n[...,1]-n[...,0]).detach()
        p=n[...,1].detach().exp()
        f=torch.cat((k.float(),z.clamp(-8,8)[...,None]/8),-1)
        h=self.project(f).reshape(B,T,H,K).transpose(1,2).float()
        h=F.normalize(h,dim=-1)*K**.5
        sharp=h.new_tensor([1.,2.])[None,:,None,None]
        a=(h*sharp).softmax(-1)
        if self.raw_only:a=torch.full_like(a,1./K)
        if mem is None:
            tail=x.new_zeros(B,8);table=None;clock=0
        else:tail,table,clock=mem
        joined=torch.cat((tail,x),1)
        raw=joined.unfold(1,8,1)[:,:T]
        tag=(raw*(1<<torch.arange(7,-1,-1,device=x.device))).sum(-1)
        valid=(torch.arange(T,device=x.device)[None]+clock>=8).expand(B,-1)
        v=torch.stack((torch.ones_like(p),x.float()-p,p*(1-p)),-1)
        write=(a[...,None]*v[:,None,:,None,:]).flatten(-2)
        prior,new=exclusive(tag,write,valid,table,cross=self.mode=="cross")
        weighted=K*(prior.reshape(B,H,T,K,3)*a[...,None]).sum(-2)
        count,residual,fisher=weighted.unbind(-1)
        count=count.clamp_min(0);fisher=fisher.clamp_min(0)
        delta=(residual/(fisher+4.)).clamp(-3,3)
        delta=torch.where(count>1e-5,delta,0.).transpose(1,2)
        support=count.log1p().transpose(1,2)
        weights=self.router(torch.cat((f,support,delta),-1)).softmax(-1)
        correction=self.gain.tanh()*(weights*delta).sum(-1)
        newz=z+correction
        lp=torch.stack((F.logsigmoid(-newz),F.logsigmoid(newz)),-1)
        self.last_support=count.detach().mean((0,2))
        self.last_routes=weights.detach().mean((0,1))
        self.last_entropy=-(a.detach()*a.detach().clamp_min(1e-12).log()).sum(-1).mean((0,2))
        return lp,(base,(joined[:,-8:].clone(),new,clock+T))
