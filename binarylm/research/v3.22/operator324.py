"""v3.24: composable acquired associative operators.

Prior-bank read functions represent causal prefix-specific memories, not final
chunk memories. Transport evaluates the prior operator at the same completed
group and the current bank's raw query. No persistent cross-bank state.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from field320 import GrowthField
from resonance309 import ModeBank, scan
from algebra306 import solve
from differentiate321 import expand_field
from associative322 import expand_addresses

class OperatorBus:
    def __init__(self, mode):
        self.mode=mode
        self.previous=None

class OperatorBank(ModeBank):
    def __init__(self, old, bus, index):
        super().__init__(old,old.policy)
        assert self.policy=="resonance_local"
        self.bus=bus
        self.index=index
        # Per-head conditional signed mixture: intercept, raw/modal
        # alignment and local/alternative read agreement.
        self.transport_gate=nn.Parameter(torch.zeros(4,3))

    def forward(self,x,s,mode="corrective"):
        B,T,D=x.shape
        H=4; A=self.address//H; K=D//H
        h=self.norm(x)
        k,v=self.qkv(h).split((self.address,D),-1)
        raw=F.normalize(k.reshape(B,T,H,A).transpose(1,2).float(),dim=-1)
        v=v.reshape(B,T,H,K).transpose(1,2).float()
        pk,_,m,prev=(None,)*4 if s is None else s
        radius=.999*self.radius_raw.float().sigmoid()
        angle=math.pi*self.phase_raw.float().tanh()
        real,imag=scan(raw[:,:,None].expand(-1,-1,radius.shape[1],-1,-1),prev,radius,angle)
        q=F.normalize(F.normalize(real,dim=-1).mean(2)+raw,dim=-1)
        wk=torch.cat((torch.zeros_like(q[:,:,:1]) if pk is None else pk,q[:,:,:-1]),2)
        valid=(wk.square().sum(-1,keepdim=True)>0).float()
        read,_,m=solve(wk,v,m,valid,beta=1.)
        r=read(q)
        if self.bus.mode!="parent":
            if self.bus.mode=="cross" and self.index>0:
                assert self.bus.previous is not None
                alt=self.bus.previous(raw)
            else:
                alt=read(raw)
            a=(q*raw).sum(-1)
            b=F.cosine_similarity(r,alt,dim=-1,eps=1e-6)
            features=torch.stack((torch.ones_like(a),a,b),-1)
            gate=(features*self.transport_gate.float()[None,:,None,:]).sum(-1).tanh()
            r=r+gate[...,None]*(alt-r)
        # Save the prefix-specific operator, never a completed-chunk matrix
        # applied retrospectively to earlier group queries.
        self.bus.previous=read if self.bus.mode=="cross" else None
        y=x+torch.sigmoid(self.g(h))*self.o(r.transpose(1,2).reshape(B,T,D).to(x.dtype))
        return y+self.ff(y),(q[:,:,-1:],None,m,(real[...,-1:,:],imag[...,-1:,:]))

class OperatorField(GrowthField):
    def __init__(self,scale,mode="parent"):
        super().__init__(1052,mode="resonance_local",kind="base")
        assert scale in (50,128)
        if scale==128:
            expand_addresses(self,None,1056,policy="fixed")
            expand_field(self,8000,policy="random")
        self.bus=OperatorBus(mode)
        for i,bank in enumerate(self.core.banks):
            self.core.banks[i]=OperatorBank(bank,self.bus,i)

    def forward(self,x,s=None):
        self.bus.previous=None
        try:
            return super().forward(x,s)
        finally:
            self.bus.previous=None

    def factor_gates(self):
        return [b.transport_gate for b in self.core.banks]
