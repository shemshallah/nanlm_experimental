"""Causal elastic subspace addressing, same square storage, optional sparse gates.
Historical addresses are stored in the geometry in which they were acquired.
No claim of physical rank compression: masks modulate address coordinates only.
"""
import torch
from torch import nn
import torch.nn.functional as F
from elastic302 import Elastic, RectBank, MODES as PARENT_MODES

MODES=('base','rect_half','rect_budget_half','fixed_half','learned','sparse','novelty','salience','history','anti','tied','tied_half','partial','partial_half','collapsed_half')

def sparsemax(x):
    z=x-x.max(-1,keepdim=True).values
    s=z.sort(-1,descending=True).values
    r=torch.arange(1,z.shape[-1]+1,device=z.device,dtype=z.dtype)
    c=s.cumsum(-1)-1
    n=(s*r>c).sum(-1,keepdim=True).clamp_min(1)
    return (z-c.gather(-1,n-1)/n).clamp_min(0)

class RankBank(RectBank):
    def __init__(self,d,policy):
        super().__init__(d,d);assert d%16==0
        self.policy=policy
        self.selector=nn.Linear(d,16,bias=False)
        nn.init.zeros_(self.selector.weight)
    def forward(self,x,s,mode='corrective'):
        B,T,D=x.shape;H=4;A=D//H;G=4
        h=self.norm(x);q,k,v=self.qkv(h).split(D,-1)
        q,k,v=[u.reshape(B,T,H,A).transpose(1,2).float() for u in (q,k,v)]
        pk,pv,m,n=(None,)*4 if s is None else s
        prev_sum,prev_count=(k.new_zeros(B,H,1,G),k.new_zeros(B,1,1,1)) if n is None else n
        # Strictly past energy statistics, independent of how the stream is chunked.
        energy=k.reshape(B,H,T,G,A//G).square().mean(-1)
        cumulative=energy.cumsum(2)+prev_sum
        prior=torch.cat((prev_sum,cumulative[:,:,:-1]),2)
        count=prev_count+torch.arange(T,device=x.device)[None,None,:,None]
        avg=(prior+.1)/(count+1)
        loge=(energy+1e-5).log();logavg=(avg+1e-5).log()
        score=self.selector(h).reshape(B,T,H,G).transpose(1,2).float()
        if self.policy=='fixed_half':
            weights=score*0+score.new_tensor([.5,.5,0,0])
        elif self.policy=='learned':weights=score.softmax(-1)
        elif self.policy=='sparse':weights=sparsemax(score)
        elif self.policy=='salience':weights=(score+loge).softmax(-1)
        elif self.policy=='novelty':weights=(score+loge-logavg).softmax(-1)
        elif self.policy=='history':weights=(score-logavg).softmax(-1)
        elif self.policy=='anti':weights=(score-loge+logavg).softmax(-1)
        else:raise ValueError(self.policy)
        gate=torch.where(weights>0,weights.clamp_min(1e-12).sqrt(),torch.zeros_like(weights)).unsqueeze(-1)
        # Same gate for current write key and query; keep stored keys unchanged.
        q=F.normalize((q.reshape(B,H,T,G,A//G)*gate).flatten(-2),dim=-1)
        k=(k.reshape(B,H,T,G,A//G)*gate).flatten(-2)
        self.last_rank=float((1/weights.detach().square().sum(-1)).mean())
        self.last_active=float((weights.detach()>1e-5).float().mean())
        wk=torch.cat((torch.zeros_like(k[:,:,:1]) if pk is None else pk,k[:,:,:-1]),2)
        valid=q.new_ones(B,1,T,1)
        if pk is None:valid[:,:,0]=0
        wk=F.normalize(wk,dim=-1)*valid
        decay=q.new_tensor([.90,.99,.999,.9999]);cs=decay.log()[None,:,None].expand(B,H,T).cumsum(-1)
        p=cs.exp();w=(cs.unsqueeze(-1)-cs.unsqueeze(-2)).clamp_max(0).exp()
        dt=torch.arange(T,device=x.device)[:,None]-torch.arange(T,device=x.device)[None,:]
        if m is None:m=q.new_zeros(B,H,A,A)
        L=torch.eye(T,device=x.device)+.5*((wk@wk.transpose(-1,-2))*w).tril(-1)
        rhs=.5*(v-(wk@m)*p[...,None])*valid
        err=torch.linalg.solve_triangular(L,rhs,upper=False,unitriangular=True)
        r=((q@wk.transpose(-1,-2))*w*(dt>=0))@err+(q@m)*p[...,None]
        tail=(cs[:,:,-1:]-cs).exp();m=m*p[:,:,-1,None,None]+wk.transpose(-1,-2)@(err*tail[...,None])
        y=x+torch.sigmoid(self.g(h))*self.o(r.transpose(1,2).reshape(B,T,D).to(x.dtype))
        return y+self.ff(y),(k[:,:,-1:],v[:,:,-1:],m,(cumulative[:,:,-1:].clone(),prev_count+T))

class CoupledBank(RectBank):
    def __init__(self,d,a,policy):
        super().__init__(d,a);self.policy=policy
    def forward(self,x,s,mode='corrective'):
        B,T,D=x.shape;H=4;K=D//H;A=self.address//H
        h=self.norm(x)
        if self.policy=='collapsed_half':
            q,v=self.qkv(h).split((4*A,D),-1);k=q
        else:
            q,k,v=self.qkv(h).split((4*A,4*A,D),-1)
            if self.policy.startswith('tied'):
                q=k=(q+k)*.7071067811865476
            else:
                q,k=(q+.5*k)/1.11803398875,(k+.5*q)/1.11803398875
        q=F.normalize(q.reshape(B,T,H,A).transpose(1,2).float(),dim=-1)
        k=k.reshape(B,T,H,A).transpose(1,2).float();v=v.reshape(B,T,H,K).transpose(1,2).float()
        pk,pv,m,n=(None,)*4 if s is None else s
        wk=torch.cat((torch.zeros_like(k[:,:,:1]) if pk is None else pk,k[:,:,:-1]),2)
        valid=q.new_ones(B,1,T,1)
        if pk is None:valid[:,:,0]=0
        wk=F.normalize(wk,dim=-1)*valid
        q=F.normalize(q,dim=-1)
        decay=q.new_tensor([.90,.99,.999,.9999]);cs=decay.log()[None,:,None].expand(B,H,T).cumsum(-1)
        p=cs.exp();w=(cs.unsqueeze(-1)-cs.unsqueeze(-2)).clamp_max(0).exp()
        dt=torch.arange(T,device=x.device)[:,None]-torch.arange(T,device=x.device)[None,:]
        if m is None:m=q.new_zeros(B,H,A,K)
        L=torch.eye(T,device=x.device)+.5*((wk@wk.transpose(-1,-2))*w).tril(-1)
        rhs=.5*(v-(wk@m)*p[...,None])*valid
        err=torch.linalg.solve_triangular(L,rhs,upper=False,unitriangular=True)
        r=((q@wk.transpose(-1,-2))*w*(dt>=0))@err+(q@m)*p[...,None]
        tail=(cs[:,:,-1:]-cs).exp();m=m*p[:,:,-1,None,None]+wk.transpose(-1,-2)@(err*tail[...,None])
        y=x+torch.sigmoid(self.g(h))*self.o(r.transpose(1,2).reshape(B,T,D).to(x.dtype))
        return y+self.ff(y),(k[:,:,-1:],v[:,:,-1:],m,None)


class ElasticRank(Elastic):
    def __init__(self,width=64,mode='base',rank=4,window=128):
        coupled=mode.startswith(('tied','partial','collapsed'));parent='rect_half' if coupled and mode.endswith('half') else 'base'
        super().__init__(width,mode if mode in PARENT_MODES else parent,rank,window)
        if mode not in PARENT_MODES:
            # Copy parent initialization exactly except for zero-initialized gate.
            for i,old in enumerate(self.core.banks):
                new=CoupledBank(width,self.addresses[i],mode) if coupled else RankBank(width,mode);new.load_state_dict(old.state_dict(),strict=False)
                if mode=='collapsed_half':
                    a=self.addresses[i];wq,wk,wv=new.qkv.weight.detach().split((a,a,width),0)
                    weight=torch.cat(((wq+wk)*.7071067811865476,wv),0)
                    new.qkv=nn.Linear(width,a+width,bias=False)
                    with torch.no_grad():new.qkv.weight.copy_(weight)
                self.core.banks[i]=new
