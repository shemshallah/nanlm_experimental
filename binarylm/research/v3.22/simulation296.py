"""Causal, exact short-horizon binary rollout on six-bank address geometry."""
import torch
from torch import nn
import torch.nn.functional as F
from symbiotic294_base import SymbioticLattice
class Simulator(nn.Module):
    def __init__(self, dim, hidden=32, horizon=4, state_head=True):
        super().__init__(); assert 2<=horizon<=8
        self.horizon=horizon
        self.encode=nn.Linear(dim,hidden); self.transition=nn.Linear(hidden,hidden)
        self.action=nn.Parameter(torch.randn(2,hidden)*.1)
        self.read=nn.Linear(hidden,2); self.potential=nn.Linear(hidden,1,bias=False); self.decode=nn.Linear(hidden,dim) if state_head else None
        nn.init.zeros_(self.potential.weight)
    def forward(self,k,n,mode):
        h=self.encode(k).tanh().unsqueeze(-2)
        action=self.action if mode!='direct' else self.action.mean(0,keepdim=True).expand_as(self.action)
        def step(h):
            z=self.transition(h).unsqueeze(-2)+action
            return (h.unsqueeze(-2)+z.tanh()).flatten(-3,-2)/2**.5
        h=step(h);root=n
        if mode=='feedback':
            root=F.log_softmax(n+self.potential(h).squeeze(-1),-1)
        law=root
        for i in range(1,self.horizon):
            cond=F.log_softmax(self.read(h),-1)
            law=(law.unsqueeze(-1)+cond).flatten(-2)
            if i+1<self.horizon:h=step(h)
        return root,law,self.decode(h) if mode in ('state','state_wrong') else None

def rollout_loss(law,root,b,H):
    if b.shape[1]<H:return law.sum()*0
    ix=(b.unfold(1,H,1)*2**torch.arange(H-1,-1,-1,device=b.device)).sum(-1)
    L=ix.shape[1]
    return -(law[:,:L].gather(-1,ix[...,None])-root[:,:L].gather(-1,b[:,:L,None])).mean()/(H-1)
class DevelopmentalLattice(SymbioticLattice):
    def __init__(self,width=48,rank=8,mode='base',hidden=32,horizon=4,state_head=True):
        super().__init__(width,rank,learn_keys=True)
        self.mode296=mode;self.sim=Simulator(12*rank+1,hidden,horizon,state_head)
    def forward(self,b,s=None):
        n,s,e,k=super().forward(b,s)
        if self.mode296=='base':return n,s,e,k,None
        n,law,self.future_state=self.sim(k,n,self.mode296)
        return n,s,e,k,law

def state_loss(pred,k,b,H,wrong=False):
    # Last retained branch state is conditioned on H-1 hypothetical bits.
    # Target address is at t+H-1, based only on those H-1 actual bits.
    h=H-1
    if b.shape[1]<=h:return pred.sum()*0
    ix=(b.unfold(1,h,1)*2**torch.arange(h-1,-1,-1,device=b.device)).sum(-1)[:,:-1]
    selected=pred[:,:ix.shape[1]].gather(-2,ix[...,None,None].expand(-1,-1,1,pred.shape[-1])).squeeze(-2)
    target=k[:,h:].detach()
    if wrong:target=target.roll(13,dims=1)
    return (1-F.cosine_similarity(selected,target,dim=-1)).mean()
