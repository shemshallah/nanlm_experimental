"""v3.35: correctly delayed prediction error and native residual associative memory."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from depth326 import DepthField
from field320 import GrowthField
from algebra306 import solve

class DelayedField(DepthField):
    def __init__(self,scale,mode="aligned"):
        super().__init__(scale,"joint")
        assert mode in ("adjacent","aligned","native")
        self.memory_mode=mode
        self.memory_disabled=False
        self.residual_gain=nn.Parameter(torch.tensor(0.))
        self.last_residual_rms=None
        self.last_feedback_surprise=None
        self.delay=1 if mode=="adjacent" else 8//self.g
        assert self.g in (1,2,4,8)
        self.feedback_gate=nn.Parameter(torch.zeros(5))
        self.last_feedback_rms=None
        self.last_temperature=None
        self.last_negative=None
        self.feedback_disabled=False

    def forward(self,x,s=None):
        self.last_temperature=None
        self.last_negative=None
        self.last_residual_rms=None
        self.last_feedback_surprise=None
        base,carry,mem=(None,None,None) if s is None else s
        self.last_feedback_rms=None
        if self.depth_mode=="parent":
            self.last_routing=None
            n,base,e,k,ob=GrowthField.forward(self,x,base)
            return n,(base,None,None),e,k,ob
        assert self.depth_mode in ("adaptive","error","signed","joint","signed_neutral","joint_neutral")
        active=self.depth_mode in ("error","joint","joint_neutral") and not self.feedback_disabled
        groups=[]
        levels=[]
        laws=[]
        magnitudes=[]
        surprises=[]
        feedback_carry=[]
        memory_carry=[]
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
                # Forecast emitted at t-J predicts the group completed at t.
                # SharedPhaseLattice uses J=8/g; legacy adjacent is the control.
                J=self.delay
                previous=law.new_full((law.shape[0],J,256),-math.log(256)) if carry is None else carry[index-1]
                joined=torch.cat((previous,law),1)
                prior=joined[:,:law.shape[1]]
                feedback_carry.append(joined[:,-J:].clone())
                surprises.append(-prior.detach().gather(-1,groups[0][...,None]).mean())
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
            base_law=F.log_softmax(z,-1)
            if self.memory_mode!="native" or self.memory_disabled or not active:
                return base_law
            # Native, direct outcome-space association. Write a completed
            # prediction residual to the address which made that forecast.
            # Read using the current address to correct the subsequent group.
            B,T,D=h.shape
            assert D%4==0 and base_law.shape==(B,T,256)
            q=F.normalize(h.reshape(B,T,4,D//4).transpose(1,2).float(),dim=-1)
            J=8//self.g
            if mem is None:
                oldq=q.new_zeros(B,4,J,D//4)
                oldlaw=base_law.new_full((B,J,256),-math.log(256))
                m=None
            else:
                oldq,oldlaw,m=mem
            qs=torch.cat((oldq,q),2)
            ls=torch.cat((oldlaw,base_law.detach()),1)
            wk=qs[:,:,:T]
            valid=(wk.square().sum(-1,keepdim=True)>0).float()
            observed=F.one_hot(groups[0],256).float()
            target=observed-ls[:,:T].exp()
            values=target[:,None].expand(-1,4,-1,-1)
            read,_,new=getattr(self,'solve_operator',solve)(wk,values,m,valid,beta=.5)
            residual=read(q).mean(1)
            # Subtract residual common mode and bound logit corrections.
            residual=residual-residual.mean(-1,keepdim=True)
            correction=4.*self.residual_gain.sigmoid()*residual.tanh()
            self.last_residual_rms=correction.detach().square().mean().sqrt()
            memory_carry.append((qs[:,:,-J:].clone(),ls[:,-J:].clone(),new))
            return F.log_softmax(base_law+correction,-1)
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
            self.last_feedback_surprise=torch.stack(surprises)
            assert len(feedback_carry)==5
        return n,(base,tuple(feedback_carry) if active else None,memory_carry[0] if memory_carry else None),e,k,ob
