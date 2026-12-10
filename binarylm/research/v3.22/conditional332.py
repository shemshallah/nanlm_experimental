"""v3.32: conditional-depth predictive innovation and calibration."""
import torch
from torch import nn
import torch.nn.functional as F
from field320 import GrowthField
from differentiate321 import expand_field
from associative322 import expand_addresses

class ConditionalField(GrowthField):
    def __init__(self,scale,mode="parent"):
        super().__init__(1052,mode="resonance_local",kind="base")
        assert scale in (50,128)
        if scale==128:
            expand_addresses(self,None,1056,policy="fixed")
            expand_field(self,8000,policy="random")
        self.depth_mode=mode
        self.router=nn.Linear(1052,48,bias=False)
        nn.init.zeros_(self.router.weight)
        self.register_buffer("depth_prior",torch.tensor([.1,.1,.1,.1,.1,.5]).log())
        self.last_routing=None
        self.last_gate_abs=None
        self.last_gate_negative=None

    def forward(self,x,s=None):
        self.last_temp=None
        self.last_gate_abs=None
        self.last_gate_negative=None
        if self.depth_mode=="parent":
            self.last_routing=None
            return super().forward(x,s)
        levels=[]
        def capture(m,args,out):
            levels.append(out[0])
        def emit(m,args,out):
            assert len(levels)==6
            assert levels[-1].shape==args[0].shape
            # Reuse the exact tied decoder at each bank. These are predictions
            # of a subsequent group, not observations of its target.
            laws=torch.stack([F.log_softmax(m[1](m[0](h)).float(),-1)
                              for h in levels[:-1]]+
                             [F.log_softmax(out.float(),-1)],-2)
            h=F.layer_norm(levels[-1].float(),(levels[-1].shape[-1],))
            raw=self.router(h).float()
            if self.depth_mode=="calibrated":
                weights=F.log_softmax(self.depth_prior+raw[...,:6],-1)
                law=torch.logsumexp(laws+weights[...,None],-2)
                # Allow confidence correction without any signed composition.
                temperature=1.+.5*raw[...,6:7].tanh()
                self.last_routing=weights.detach().exp().mean((0,1))
                self.last_temp=temperature.detach().mean().expand(8)
                return F.log_softmax(law*temperature,-1)
            assert self.depth_mode in ("global","conditional","conditional_neutral")
            if self.depth_mode=="global":
                gate=.5+1.5*raw[...,:5].tanh()
                temp=1.+.5*raw[...,5:6].tanh()
                delta=laws[...,1:,:]-laws[...,:-1,:]
                z=(laws[...,0,:]+(gate[...,None]*delta).sum(-2))*temp
                self.last_routing=torch.cat((gate,temp),-1).detach().mean((0,1))
                self.last_gate_abs=gate.detach().abs().mean((0,1))
                self.last_gate_negative=(gate.detach()<0).float().mean((0,1))
                self.last_temp=temp.detach().mean().expand(8)
                return F.log_softmax(z,-1)
            # Each depth consists of every possible prefix of length d.
            # All branches are generated before observing the next group.
            # The inherited lattice selects the observed prefix causally.
            raw=raw.reshape(*raw.shape[:-1],8,6)
            gate=.5+1.5*raw[...,:5].tanh()
            temp=1.+.5*raw[...,5:6].tanh()
            if self.depth_mode=="conditional_neutral":
                gate=torch.full_like(gate,.5)
                temp=torch.ones_like(temp)
            joint=laws.new_zeros(*laws.shape[:-2],1)
            for d in range(8):
                nodes=2**d
                branch=F.log_softmax(laws.reshape(*laws.shape[:-1],nodes,2,2**(7-d)).logsumexp(-1),-1)
                diff=branch[...,1:,:,:]-branch[...,:-1,:,:]
                z=branch[...,0,:,:]+(diff*gate[...,d,:,None,None]).sum(-3)
                cond=F.log_softmax(z*temp[...,d,:,None],-1)
                joint=(joint.unsqueeze(-1)+cond).flatten(-2)
            self.last_routing=torch.cat((gate,temp),-1).detach().mean((0,1,2))
            self.last_gate_abs=gate.detach().abs().mean((0,1,2))
            self.last_gate_negative=(gate.detach()<0).float().mean((0,1,2))
            self.last_temp=temp.detach().mean((0,1)).squeeze(-1)
            return joint
        handles=[b.register_forward_hook(capture) for b in self.core.banks]
        handles.append(self.core.out.register_forward_hook(emit))
        try:
            return super().forward(x,s)
        finally:
            for h in handles:h.remove()
