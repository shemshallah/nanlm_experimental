"""v3.33: factorial integration of signed prediction and causal error transport."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from depth326 import DepthField
from field320 import GrowthField

class SymbioticField(DepthField):
    def __init__(self,scale,mode="adaptive"):
        super().__init__(scale,mode)
        self.feedback_gate=nn.Parameter(torch.zeros(5))
        self.last_feedback_rms=None
        self.last_temperature=None
        self.last_negative=None
        self.feedback_disabled=False

    def forward(self,x,s=None):
        self.last_temperature=None
        self.last_negative=None
        base,carry=(None,None) if s is None else s
        self.last_feedback_rms=None
        if self.depth_mode=="parent":
            self.last_routing=None
            n,base,e,k,ob=GrowthField.forward(self,x,base)
            return n,(base,None),e,k,ob
        assert self.depth_mode in ("adaptive","error","signed","joint","signed_neutral","joint_neutral")
        active=self.depth_mode in ("error","joint","joint_neutral") and not self.feedback_disabled
        groups=[]
        levels=[]
        laws=[]
        magnitudes=[]
        decoder=self.core.out
        prototype=decoder[1].weight
        def input_hook(m,args):
            groups.append(args[0])
        def capture(index):
            def hook(m,args,out):
                h=out[0]
                levels.append(h)
                if index<5:
                    laws.append(F.log_softmax(decoder[1](decoder[0](h)).float(),-1))
            return hook
        def inject(index):
            def hook(m,args):
                h=args[0]
                assert len(laws)==index and len(groups)==1
                actual=F.embedding(groups[0],prototype).float()
                law=laws[-1]
                assert actual.shape==h.shape and law.shape[:-1]==h.shape[:-1]
                previous=law.new_full((law.shape[0],1,256),-math.log(256)) if carry is None else carry[index-1]
                prior=torch.cat((previous,law[:,:-1]),1)
                expected=prior.exp()@prototype.float()
                delta=(actual-expected)*math.sqrt(h.shape[-1])
                gate=.5*self.feedback_gate[index-1].sigmoid()
                update=delta*gate
                magnitudes.append(update.detach().square().mean().sqrt())
                return (h+update.to(h.dtype),*args[1:])
            return hook
        def emit(m,args,out):
            assert len(levels)==6 and len(laws)==5
            all_laws=torch.stack(laws+[F.log_softmax(out.float(),-1)],-2)
            h=F.layer_norm(levels[-1].float(),(levels[-1].shape[-1],))
            raw=self.router(h).float()
            if self.depth_mode in ("adaptive","error"):
                weights=F.log_softmax(self.depth_prior+raw,-1)
                self.last_routing=weights.detach().exp().mean((0,1))
                return torch.logsumexp(all_laws+weights[...,None],-2)
            if self.depth_mode.endswith("_neutral"):
                gate=torch.full_like(raw[...,:5],.5)
                temp=torch.ones_like(raw[...,5:6])
            else:
                gate=.5+1.5*raw[...,:5].tanh()
                temp=1.+.5*raw[...,5:6].tanh()
            delta=all_laws[...,1:,:]-all_laws[...,:-1,:]
            z=(all_laws[...,0,:]+(gate[...,None]*delta).sum(-2))*temp
            self.last_routing=torch.cat((gate,temp),-1).detach().mean((0,1))
            self.last_temperature=temp.detach().mean()
            self.last_negative=(gate.detach()<0).float().mean((0,1))
            return F.log_softmax(z,-1)
        handles=[self.core.register_forward_pre_hook(input_hook)]
        for i,b in enumerate(self.core.banks):
            if i and active:handles.append(b.register_forward_pre_hook(inject(i)))
            handles.append(b.register_forward_hook(capture(i)))
        handles.append(decoder.register_forward_hook(emit))
        try:
            n,base,e,k,ob=GrowthField.forward(self,x,base)
        finally:
            for handle in handles:handle.remove()
        if active:
            self.last_feedback_rms=torch.stack(magnitudes)
        return n,(base,tuple(law[:,-1:].clone() for law in laws) if active else None),e,k,ob
