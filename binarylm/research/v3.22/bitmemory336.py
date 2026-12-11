"""v3.36: native bit-level residual associative memory.

A prediction at bit t is paired with its actual outcome only after t has
been consumed. The next bit can retrieve the resulting associative update.
No statistical context counts enter this neural pathway.
"""
import torch
from torch import nn
import torch.nn.functional as F
from delayed335 import DelayedField
from algebra306 import solve

class BitMemoryField(DelayedField):
    def __init__(self,scale,mode):
        assert mode in ("control","memory")
        super().__init__(scale,"aligned")
        self.bit_mode=mode
        self.bit_disabled=False
        self.bit_dim=64
        # Existing phase key is 12*rank+1; append current base log odds.
        self.bit_address=nn.Linear(12*self.rank+2,4*self.bit_dim,bias=False)
        self.bit_gain=nn.Parameter(torch.zeros(4))
        self.last_bit_correction=None

    def forward(self,x,s=None):
        base,bit=(None,None) if s is None else s
        n,base,e,k,ob=super().forward(x,base)
        self.last_bit_correction=None
        if self.bit_mode=="control" or self.bit_disabled:
            return n,(base,None),e,k,ob
        B,T=x.shape
        assert k.shape==(B,T,12*self.rank+1)
        z=(n[...,1]-n[...,0]).float()
        features=torch.cat((k.float(),(z.detach().clamp(-8,8)/8)[...,None]),-1)
        q=F.normalize(self.bit_address(features).reshape(B,T,4,self.bit_dim).transpose(1,2).float(),dim=-1)
        p=n[...,1].detach().exp()
        # Bounded diagonal-Fisher approximation to a logit residual.
        target=((x.float()-p)/p.mul(1-p).clamp_min(.125)).clamp(-4,4)
        target=target[:,None,:,None].expand(-1,4,-1,-1)
        if bit is None:
            oldq=q.new_zeros(B,4,1,self.bit_dim)
            oldr=q.new_zeros(B,4,1,1)
            m=None
        else:oldq,oldr,m=bit
        wk=torch.cat((oldq,q[:,:,:-1]),2)
        v=torch.cat((oldr,target[:,:,:-1]),2)
        valid=(wk.square().sum(-1,keepdim=True)>0).float()
        read,_,new=solve(wk,v,m,valid,beta=.5)
        raw=read(q).squeeze(-1)
        # Four existing retention clocks; bounded, trainable signed gains.
        correction=(raw.tanh()*self.bit_gain.tanh()[None,:,None]).sum(1)
        self.last_bit_correction=correction.detach().square().mean().sqrt()
        z=z+correction
        lp=torch.stack((F.logsigmoid(-z),F.logsigmoid(z)),-1)
        return lp,(base,(q[:,:,-1:].clone(),target[:,:,-1:].clone(),new)),e,k,ob
