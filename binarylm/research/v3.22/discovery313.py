"""Causal switching associative operators. Target evidence updates past responsibility,
never supplies the identity of the next transition. Sequential reference implementation."""
import math,torch
from torch import nn
import torch.nn.functional as F
from resonance309 import ModeBank,scan
from superposition312 import Superposed,MODES as PARENT
NEW=('discover_single','discover_duplicate','discover_uniform','discover_context','discover_error','discover_scrambled','discover_deep','discover_sticky','discover_adaptive','discover_half')
MODES=(*PARENT,*NEW)

def switching(q,v,state=None,policy='discover_error',beta=1.):
    B,H,T,A=q.shape;K=v.shape[-1];E=1 if policy in ('discover_single','discover_half') else 2
    adaptive=policy=='discover_adaptive'
    if policy=='discover_half':beta=.5
    if state is None:
        pk=q.new_zeros(B,H,A);m=q.new_zeros(B,H,E,A,K);prior=q.new_full((B,H,E),1/E)
    else:pk,m,prior=state[:3]
    if adaptive:
        if state is None:
            counts=q.new_full((B,H,E,E),2.);previous=q.new_full((B,H,E),.5);transition=q.new_full((B,H,E,E),.5)
        else:counts,previous,transition=state[3:]
    retention=q.new_tensor([.90,.99,.999,.9999]).view(1,H,1,1,1)
    reads=[];respons=[]
    for t in range(T):
        a=q[:,:,t];y=v[:,:,t];m=m*retention
        # Each expert predicts the just-completed observation using the previous address.
        err=y.unsqueeze(-2)-(pk[:,:,None,None,:]@m).squeeze(-2)
        if E==1:post=prior
        else:
            score=err.square().mean(-1)/(y.square().mean(-1,keepdim=True)+.1)
            if policy=='discover_scrambled':score=score.flip(-1)
            if policy in ('discover_error','discover_scrambled','discover_sticky','discover_deep','discover_adaptive'):
                post=(prior.clamp_min(1e-6).log()-3*score).softmax(-1)
            else:post=prior
        valid=(pk.square().sum(-1)>0).to(q.dtype)
        rate=post*beta*(2 if policy=='discover_duplicate' else 1)
        m=m+pk[:,:,None,:,None]*err[...,None,:]*(rate*valid[...,None])[...,None,None]
        # Only completed sensory evidence is used to infer the next transition.
        if E==1:prior=post
        elif policy in ('discover_uniform','discover_duplicate'):prior=torch.full_like(post,.5)
        else:
            p=(3*a.mean(-1)*math.sqrt(A)).sigmoid();ctx=torch.stack((p,1-p),-1)
            if adaptive:
                likelihood=(-3*(score-score.amin(-1,keepdim=True))).exp()
                joint=previous[..., :,None]*transition*likelihood[...,None,:]
                joint=joint/joint.sum((-1,-2),keepdim=True).clamp_min(1e-9)
                counts=.999*counts+joint*valid[...,None,None]
                trans=counts/counts.sum(-1,keepdim=True)
                transition=.8*trans+.2*ctx[...,None,:]
                prior=(post[...,None,:]@transition).squeeze(-2);previous=post
            else:prior=ctx if policy=='discover_context' else (.9 if policy=='discover_sticky' else .5)*post+(.1 if policy=='discover_sticky' else .5)*ctx
        reads.append(((a[:,:,None,None,:]@m).squeeze(-2)*prior[...,None]).sum(-2));respons.append(post)
        pk=a
    return torch.stack(reads,2),(pk,m,prior,counts,previous,transition) if adaptive else (pk,m,prior),torch.stack(respons,2)

class DiscoveryBank(ModeBank):
    def __init__(self,old,policy):super().__init__(old,'resonance_local');self.discovery=policy
    def forward(self,x,s,mode='corrective'):
        B,T,D=x.shape;H=4;A=self.address//4;K=D//4
        h=self.norm(x);k,v=self.qkv(h).split((self.address,D),-1)
        q=F.normalize(k.reshape(B,T,H,A).transpose(1,2).float(),dim=-1);v=v.reshape(B,T,H,K).transpose(1,2).float()
        state,prev=(None,None) if s is None else s
        real,imag=scan(q[:,:,None].expand(-1,-1,2,-1,-1),prev,.999*self.radius_raw.float().sigmoid(),math.pi*self.phase_raw.float().tanh())
        q=F.normalize(F.normalize(real,dim=-1).mean(2)+q,dim=-1)
        r,state,_=switching(q,v,state,self.discovery)
        y=x+torch.sigmoid(self.g(h))*self.o(r.transpose(1,2).reshape(B,T,D).to(x.dtype))
        return y+self.ff(y),(state,(real[...,-1:,:],imag[...,-1:,:]))
class Discovered(Superposed):
    def __init__(self,width=64,mode='resonance_local',rank=4,window=128):
        super().__init__(width,'resonance_local' if mode in NEW else mode,rank,window)
        if mode in NEW:self.core.banks=nn.ModuleList(DiscoveryBank(b,mode) if mode!='discover_deep' or i>=4 else b for i,b in enumerate(self.core.banks))
