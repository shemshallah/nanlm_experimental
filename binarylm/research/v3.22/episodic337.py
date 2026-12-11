"""v3.37: native causal multiscale episodic induction, no context sidecar.

Store strict-past raw context and learned phase address, then associate
the observed subsequent bit. Query matching experiences before observing
the current bit. A differentiable router combines the resulting laws.
"""
import torch
from torch import nn
import torch.nn.functional as F
from delayed335 import DelayedField

class EpisodicField(DelayedField):
    def __init__(self,scale,mode):
        assert mode in ("control","episodic")
        super().__init__(scale,"native")
        self.episode_mode=mode
        self.episode_disabled=False
        self.episode_raw_only=False
        self.window_bits=1024
        self.lengths=(4,8,12,16,32,64)
        K=12*self.rank+1
        self.address=nn.Linear(K+1,6*16,bias=False)
        self.raw_penalty=nn.Parameter(torch.zeros(6))
        self.semantic_gain=nn.Parameter(torch.zeros(6))
        self.episode_router=nn.Linear(K+1+6,7)
        nn.init.zeros_(self.episode_router.weight)
        nn.init.zeros_(self.episode_router.bias)
        self.last_episode_mass=None
        self.last_episode_route=None
        self.last_episode_shift=None

    def forward(self,x,s=None):
        base,episode=(None,None) if s is None else s
        n,base,e,k,ob=super().forward(x,base)
        self.last_episode_mass=self.last_episode_route=self.last_episode_shift=None
        if self.episode_mode=="control" or self.episode_disabled or self.depth_mode=="parent":
            return n,(base,None),e,k,ob
        B,T=x.shape
        assert k.shape==(B,T,12*self.rank+1)
        z=(n[...,1]-n[...,0]).detach().clamp(-8,8)/8
        features=torch.cat((k.float(),z[...,None]),-1)
        q=F.normalize(self.address(features).reshape(B,T,6,16).transpose(1,2).float(),dim=-1)
        signed=x.float()*2-1
        if episode is None:
            tail=signed.new_zeros(B,64)
            oldraw=signed.new_empty(B,0,64)
            oldq=q[:,:,:0]
            oldy=x[:,:0]
            clock=0
        else:
            tail,oldraw,oldq,oldy,clock=episode
        joined=torch.cat((tail,signed),1)
        # Context at t excludes x[t]. Raw padding is invalid for a head
        # until that head has seen its required number of preceding bits.
        raw=joined.unfold(1,64,1)[:,:T]
        rawkeys=torch.cat((oldraw,raw),1)
        keys=torch.cat((oldq,q),2)
        values=torch.cat((oldy,x),1).float()
        H=oldy.shape[1]
        query_pos=torch.arange(T,device=x.device)+clock
        key_pos=torch.arange(-H,T,device=x.device)+clock
        lag=query_pos[:,None]-key_pos[None,:]
        causal=(lag>0)&(lag<=self.window_bits)
        penalty=1.+3.*self.raw_penalty.sigmoid()
        semantic=2.*self.semantic_gain.sigmoid()
        masses=[]; laws=[]
        for i,L in enumerate(self.lengths):
            # Hamming kernel, independent of byte or token boundaries.
            dot=raw[...,-L:]@rawkeys[...,-L:].transpose(1,2)
            score=.5*penalty[i]*(dot-L)
            if not self.episode_raw_only:
                sim=q[:,i]@keys[:,i].transpose(1,2)
                score=score+semantic[i]*(sim-1.)
            valid=causal&(query_pos[:,None]>=L)&(key_pos[None,:]>=L)
            weight=score.clamp_max(0).masked_fill(~valid,-torch.inf).exp()
            mass=weight.sum(-1)
            ones=(weight@values[...,None]).squeeze(-1)
            # symmetric Beta(1/2,1/2) prior
            p=(ones+.5)/(mass+1.)
            p=p.clamp(1e-6,1-1e-6)
            laws.append(torch.stack((torch.log1p(-p),p.log()),-1))
            masses.append(mass)
        mass=torch.stack(masses,-1)
        # Native network learns how to use retrieval evidence. Evidence
        # mass supplies a causal prior; unavailable heads carry no weight.
        router_input=torch.cat((features,mass.log1p()),-1)
        logits=self.episode_router(router_input).float()
        logits=torch.cat((logits[...,:1],logits[...,1:]+mass.clamp_min(1e-12).log()-2.),-1)
        weights=F.log_softmax(logits,-1)
        all_laws=torch.stack([n,*laws],-2)
        lp=torch.logsumexp(all_laws+weights[...,None],-2)
        self.last_episode_mass=mass.detach().mean((0,1))
        self.last_episode_route=weights.detach().exp().mean((0,1))
        self.last_episode_shift=(lp.detach()-n.detach()).abs().mean()
        W=self.window_bits
        new=(joined[:,-64:].clone(),rawkeys[:,-W:].clone(),keys[:,:,-W:].clone(),
             torch.cat((oldy,x),1)[:,-W:].clone(),clock+T)
        return lp,(base,new),e,k,ob
