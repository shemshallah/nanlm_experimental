"""Separate trainable address geometry using all coordinates of six banks."""
import torch
from torch import nn
import torch.nn.functional as F
from internal292 import InternalLattice
class ProjectedLattice(InternalLattice):
    def __init__(self,width=48,rank=8,policy='isolated'):
        super().__init__(width,'base');self.rank=rank;self.policy=policy
        # Parameter-matched for every projection arm, initialized identically.
        self.proj=nn.ModuleList([nn.Linear(width,rank,bias=False) for _ in range(6)])
        for p in self.proj:nn.init.orthogonal_(p.weight)
    def forward(self,x,s=None):
        ns,last=(None,None) if s is None else s;levels=[]
        hooks=[b.register_forward_hook(lambda m,i,o:levels.append(o[0])) for b in self.core.banks]
        try:n,ns,e=super().forward(x,ns)
        finally:
            for h in hooks:h.remove()
        B,T=x.shape;D=x.device;r=self.rank
        p=torch.arange(8,device=D)[:,None];t=torch.arange(T,device=D)[None,:];gi=(t-p+7)//8
        feats=[];new=[]
        for i,h in enumerate(levels):
            h=F.layer_norm(h.float(),(h.shape[-1],))
            if self.policy!='joint':h=h.detach()
            h=self.proj[i](h).reshape(B,8,T//8,r)
            prev=h.new_zeros(B,8,1,r) if last is None else last[i];cat=torch.cat((prev,h),2)
            z=cat[torch.arange(B,device=D)[:,None,None],torch.arange(8,device=D)[None,:,None],gi[None]]
            w=e[0].exp() if self.policy=='joint' else e[0].detach().exp()
            feats.append((z*w[...,None]).sum(1));new.append(h[:,:,-1:].clone())
        a=torch.cat(feats,-1);b=a*a.roll(r,-1)
        k=F.normalize(torch.cat((F.normalize(a,dim=-1),F.normalize(b,dim=-1),torch.ones_like(a[...,:1])*.5),-1),dim=-1)
        if self.policy=='frozen':k=k.detach()
        return n,(ns,new),e,k
