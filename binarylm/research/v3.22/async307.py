"""Causal asynchronous acquisition; dense reads remain available every step.
Clock event masks use only completed bank inputs. No skipped compute claim.
"""
import torch
from torch import nn
import torch.nn.functional as F
from algebra306 import Algebra, MODES as PARENT
NEW=('clock_exact','clock2','clock4','clock_hierarchy','clock_hierarchy_fast','clock_hierarchy_raw','clock_hierarchy_average','clock_hierarchy_eventdecay','clock_novelty','clock_repeat','clock_soft','rate_control','clock_hierarchy_delay','clock_hierarchy_lag4','clock_hierarchy_lag4_fast','clock_hierarchy_lag4_eventdecay','clock_compact')
MODES=(*PARENT,*NEW)

def events(q,previous,last,t0,period,mode):
    B,H,T,A=q.shape
    prior=torch.cat((previous,q[:,:,:-1]),2)
    sim=(prior*q).sum(-1)
    ticks=torch.arange(T,device=q.device)[None,None,:]+t0
    if mode in ('clock_novelty','clock_repeat'):
        gate=(sim<.2) if mode=='clock_novelty' else (sim>=.2)
        gate=gate | (ticks%8==0)
    else:gate=(ticks%period==0).expand(B,H,T)
    # Previous event indices, excluding the current event. Index zero = persisted key.
    ix=torch.where(gate,torch.arange(1,T+1,device=q.device),0).cummax(-1).values
    prev_ix=torch.cat((torch.zeros_like(ix[:,:,:1]),ix[:,:,:-1]),-1)
    bank=torch.cat((last,q),2)
    wk=bank.gather(2,prev_ix[...,None].expand(-1,-1,-1,A))
    end=bank.gather(2,ix[:,:,-1:,None].expand(-1,-1,-1,A))
    return gate,wk,end,prev_ix,ix,sim

class AsyncBank(nn.Module):
    def __init__(self,old,mode,index):
        super().__init__();self.policy=mode;self.address=old.address
        for name in ('norm','qkv','o','g','ff'):setattr(self,name,getattr(old,name))
        self.period={'clock2':2,'clock4':4}.get(mode,[1,1,2,2,4,8][index] if 'hierarchy' in mode or mode in ('rate_control','clock_compact') else 1)
    def forward(self,x,s,mode='corrective'):
        B,T,D=x.shape;H=4;A=self.address//H;K=D//H
        h=self.norm(x);k,v=self.qkv(h).split((self.address,D),-1)
        q=F.normalize(k.reshape(B,T,H,A).transpose(1,2).float(),dim=-1);v=v.reshape(B,T,H,K).transpose(1,2).float()
        if s is None:
            prev=q.new_zeros(B,H,1,A);last=prev;m=q.new_zeros(B,H,A,K);t0=0;acc=v.new_zeros(B,H,1,K);cnt=v.new_zeros(B,H,1,1)
        else:prev,last,m,(t0,acc,cnt,*extra)=s
        history=None
        if "lag4" in self.policy:
            history=torch.cat((q.new_zeros(B,H,4,A) if s is None else extra[0],q),2)
            q=history[:,:,:T]
        gate,wk,end,ix,cur,sim=events(q,prev,last,t0,self.period,self.policy)
        raw=torch.cat((prev,q[:,:,:-1]),2)
        if self.policy in ('clock_hierarchy_raw','rate_control','clock_soft'):wk=raw
        # Accumulate values since previous event (inclusive current value, exclusive previous event).
        cv=torch.cat((acc,acc+v.cumsum(2)),2)
        cc=torch.cat((cnt,cnt+torch.arange(1,T+1,device=x.device)[None,None,:,None].expand(B,H,-1,-1)),2)
        basev=cv.gather(2,ix[...,None].expand(-1,-1,-1,K));basec=cc.gather(2,ix[...,None])
        basev=torch.where(ix[...,None]==0,torch.zeros_like(basev),basev);basec=torch.where(ix[...,None]==0,torch.zeros_like(basec),basec)
        av=(cv[:,:,1:]-basev)/(cc[:,:,1:]-basec).clamp_min(1)
        if self.policy=='clock_hierarchy_average':v=av
        if self.policy=='clock_hierarchy_delay':
            # Read using previous completed event, not the immediate group.
            query=wk
        else:query=q
        beta=gate[...,None].float()*(1. if self.policy in ('clock_hierarchy_fast','clock_hierarchy_lag4_fast') else .5)
        if self.policy=='rate_control':beta=torch.ones_like(beta)*(.5/self.period)
        if self.policy=='clock_soft':beta=.25*(1-sim[...,None]).clamp(0,2)
        beta=beta*(wk.square().sum(-1,keepdim=True)>0)
        decay=q.new_tensor([.90,.99,.999,.9999]).log()[None,:,None].expand(B,H,T)
        if self.policy in ('clock_hierarchy_eventdecay','clock_hierarchy_lag4_eventdecay'):decay=decay*gate
        cs=decay.cumsum(-1);p=cs.exp()
        if self.policy!='clock_compact':w=(cs.unsqueeze(-1)-cs.unsqueeze(-2)).clamp_max(0).exp()
        if self.policy=='clock_compact':
            # Deterministic clock, host-side integer phase: no device synchronization.
            ids=torch.arange((-t0)%self.period,T,self.period,device=x.device) if (-t0)%self.period<T else torch.empty(0,dtype=torch.long,device=x.device)
            E=ids.numel()
            if E:
                ek=wk.index_select(2,ids);ev=v.index_select(2,ids);eb=beta.index_select(2,ids);ec=cs.index_select(2,ids);ep=ec.exp()
                ew=(ec.unsqueeze(-1)-ec.unsqueeze(-2)).clamp_max(0).exp()
                L=torch.eye(E,device=x.device)+eb*((ek@ek.transpose(-1,-2))*ew).tril(-1)
                err=torch.linalg.solve_triangular(L,eb*(ev-(ek@m)*ep[...,None]),upper=False,unitriangular=True)
                cross=(cs.unsqueeze(-1)-ec.unsqueeze(-2)).clamp_max(0).exp()
                causal=torch.arange(T,device=x.device)[:,None]>=ids[None,:]
                r=((query@ek.transpose(-1,-2))*cross*causal)@err+(query@m)*p[...,None]
                m=m*p[:,:,-1,None,None]+ek.transpose(-1,-2)@(err*(cs[:,:,-1:]-ec).exp()[...,None])
            else:r=(query@m)*p[...,None];m=m*p[:,:,-1,None,None]
        else:
            L=torch.eye(T,device=x.device)+beta*((wk@wk.transpose(-1,-2))*w).tril(-1)
            err=torch.linalg.solve_triangular(L,beta*(v-(wk@m)*p[...,None]),upper=False,unitriangular=True)
            r=((query@wk.transpose(-1,-2))*w*torch.ones(T,T,device=x.device,dtype=torch.bool).tril())@err+(query@m)*p[...,None]
            m=m*p[:,:,-1,None,None]+wk.transpose(-1,-2)@(err*(cs[:,:,-1:]-cs).exp()[...,None])
        y=x+torch.sigmoid(self.g(h))*self.o(r.transpose(1,2).reshape(B,T,D).to(x.dtype))
        lastix=cur[:,:,-1:,None];av0=cv.gather(2,lastix.expand(-1,-1,-1,K));ac0=cc.gather(2,lastix)
        acc=cv[:,:,-1:]-torch.where(lastix==0,0,av0);cnt=cc[:,:,-1:]-torch.where(lastix==0,0,ac0)
        self.last_active=float(gate.detach().float().mean());return y+self.ff(y),(q[:,:,-1:],end,m,(t0+T,acc,cnt) if history is None else (t0+T,acc,cnt,history[:,:,-4:]))

class Asynchronous(Algebra):
    def __init__(self,width=64,mode='collapsed_half',rank=4,window=128):
        super().__init__(width,'collapsed_half' if mode in NEW else mode,rank,window)
        if mode in NEW:self.core.banks=nn.ModuleList(AsyncBank(b,mode,i) for i,b in enumerate(self.core.banks))
