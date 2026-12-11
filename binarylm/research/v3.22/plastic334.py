"""v3.34: predictive surprise regulates associative acquisition."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from depth326 import DepthField
from field320 import GrowthField
from resonance309 import ModeBank,scan
from algebra306 import solve

class PlasticBank(ModeBank):
    def __init__(self,old):
        super().__init__(old,old.policy)
        self.write_beta=None
    def forward(self,x,s,mode='corrective'):
        B,T,D=x.shape;H=4;A=self.address//4;K=D//4
        h=self.norm(x);k,v=self.qkv(h).split((self.address,D),-1)
        q=F.normalize(k.reshape(B,T,H,A).transpose(1,2).float(),dim=-1);v=v.reshape(B,T,H,K).transpose(1,2).float()
        pk,_,m,prev=(None,)*4 if s is None else s
        radius=.999*self.radius_raw.float().sigmoid();angle=math.pi*self.phase_raw.float().tanh()
        real,imag=scan(q[:,:,None].expand(-1,-1,radius.shape[1],-1,-1),prev,radius,angle)
        # Average normalized modal states, preventing fastest mode dominating solely by amplitude.
        z=F.normalize(real,dim=-1).mean(2)
        if self.policy in ('resonance_local','ema_local','ema_slow_local'):z=z+q
        q=F.normalize(z,dim=-1)
        wk=torch.cat((torch.zeros_like(q[:,:,:1]) if pk is None else pk,q[:,:,:-1]),2)
        valid=(wk.square().sum(-1,keepdim=True)>0).float()
        read,_,m=solve(wk,v,m,valid,beta=1. if self.write_beta is None else self.write_beta)
        y=x+torch.sigmoid(self.g(h))*self.o(read(q).transpose(1,2).reshape(B,T,D).to(x.dtype))
        return y+self.ff(y),(q[:,:,-1:],None,m,(real[...,-1:,:],imag[...,-1:,:]))



class PlasticField(DepthField):
    def __init__(self,scale,mode="fixed"):
        super().__init__(scale,"joint")
        assert mode in ("fixed","constant","surprise","reverse")
        self.plastic_mode=mode
        self.plastic_disabled=False
        self.core.banks=nn.ModuleList(PlasticBank(b) for b in self.core.banks)
        self.last_rates=None
        self.feedback_gate=nn.Parameter(torch.zeros(5))
        self.last_feedback_rms=None
        self.last_temperature=None
        self.last_negative=None
        self.feedback_disabled=False

    def forward(self,x,s=None):
        self.last_rates=None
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
        rate_stats=[]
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
                # Completed observation scores the immediately previous law.
                # Detach the surprise controller: avoid rewarding artificially
                # surprising predictions through the write-rate path.
                surprise=-prior.detach().gather(-1,groups[0][...,None]).squeeze(-1)
                if self.plastic_disabled or self.plastic_mode=='fixed':
                    rate=torch.ones_like(surprise)
                elif self.plastic_mode=='constant':
                    rate=torch.full_like(surprise,.75)
                else:
                    sign=1. if self.plastic_mode=='surprise' else -1.
                    rate=.5+.5*torch.sigmoid(sign*(surprise-math.log(256))/2.)
                self.core.banks[index].write_beta=rate[:,None,:,None]
                rate_stats.append(torch.stack((rate.mean(),rate.square().mean())).detach())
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
            for bank in self.core.banks:bank.write_beta=None
        if active:
            self.last_rates=torch.stack(rate_stats)
        if active:
            self.last_feedback_rms=torch.stack(magnitudes)
        return n,(base,tuple(law[:,-1:].clone() for law in laws) if active else None),e,k,ob
