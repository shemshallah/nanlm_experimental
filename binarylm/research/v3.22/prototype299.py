"""Relational prototype factorization, same single sweep and parameter budget."""
import torch
from torch import nn
import torch.nn.functional as F
from internal292 import InternalCore
from relational299 import RelationalLattice

MODES=('proto_base','proto_in','proto_out','proto_both','proto_wrong','proto_bothstrong','proto_learned')

def maps(x,wrong=False):
    if wrong:x=(x*73+19)%256
    return [(x^((x<<s)|(x>>(8-s))))&255 for s in (1,2,4)]

class PrototypeCore(InternalCore):
    def forward(self,x,s=None,features=None):
        assert features is None
        E=self.out[1].weight
        idx=torch.arange(256,device=E.device)
        rel=maps(idx,self.policy=='proto_wrong')
        # Factorized prototype law. No separate embedding or output table.
        f=torch.stack([E[m] for m in rel]).mean(0)
        if self.policy=='proto_learned':a=self.relation_gate.tanh()
        else:a=1.0 if self.policy=='proto_bothstrong' else .5
        E2=(E+a*f)/(1+a*a/3)**.5
        Ein=E2 if self.policy in ('proto_in','proto_both','proto_wrong','proto_bothstrong','proto_learned') else E
        Eout=E2 if self.policy in ('proto_out','proto_both','proto_wrong','proto_bothstrong','proto_learned') else E
        z=self.inp(((x[...,None]>>torch.arange(8,device=x.device))&1).float()*2-1)+F.embedding(x,Ein)*E.shape[1]**.5
        old,bs=(None,[None]*6) if s is None else s
        old=z.new_zeros(z.shape[0],4,z.shape[-1]) if old is None else old
        cat=torch.cat((old,z),1);h=z+self.local(cat.transpose(1,2)).transpose(1,2);states=[]
        for b,t in zip(self.banks,bs):h,t=b(h,t,self.mode);states.append(t)
        return F.linear(self.out[0](h),Eout,self.out[1].bias),(cat[:,-4:],states)

class PrototypeLattice(RelationalLattice):
    def __init__(self,width=48,mode='proto_base'):
        super().__init__(width,'relative1');assert mode in MODES
        # Identical parent parameters and initial RNG state.
        old=self.shared.core
        with torch.random.fork_rng(devices=[]):core=PrototypeCore(width,'base')
        core.load_state_dict(old.state_dict());core.policy=mode
        # Register a scalar in all arms for an exactly matched budget; ignored in fixed modes.
        core.relation_gate=nn.Parameter(torch.tensor(.0))
        self.shared.core=core
