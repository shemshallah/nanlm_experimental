"""v3.31: causal interbank sensory prediction error.

At completed sensory group t, bank i's law from t-1 predicts t.
The discrepancy in tied prototype space is delivered to bank i+1 at t.
The ordinary six-depth forecast remains active. No external symbols.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from depth326 import DepthField
from field320 import GrowthField

class ErrorField(DepthField):
    def __init__(self,scale,mode="adaptive"):
        super().__init__(scale,mode)
        self.feedback_gate=nn.Parameter(torch.zeros(5))
        self.last_feedback_rms=None

    def forward(self,x,s=None):
        base,carry=(None,None) if s is None else s
        self.last_feedback_rms=None
        if self.depth_mode=="parent":
            self.last_routing=None
            n,base,e,k,ob=GrowthField.forward(self,x,base)
            return n,(base,None),e,k,ob
        assert self.depth_mode in ("adaptive","sensory","error")
        active=self.depth_mode!="adaptive"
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
                if self.depth_mode=="error":
                    expected=prior.exp()@prototype.float()
                else:
                    # Observation-only control: center in the same prototype
                    # space but never use context-dependent predicted content.
                    expected=prototype.float().mean(0)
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
            weights=F.log_softmax(self.depth_prior+self.router(h).float(),-1)
            self.last_routing=weights.detach().exp().mean((0,1))
            return torch.logsumexp(all_laws+weights[...,None],-2)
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
