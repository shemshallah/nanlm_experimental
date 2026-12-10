"""Causal variable-duration event compression inside rectangular associative banks.
Events use completed sensory representations only; partial events are readable.
Dense bank execution; no sparse compute or learned tokenizer claim.
"""
import torch
from torch import nn
import torch.nn.functional as F
from async307 import Asynchronous, MODES as PARENT
from algebra306 import solve
NEW=('event_exact','event_fixed','event_raw_query','event_held_query','event_novel','event_repeat','event_novel_raw','event_novel_fast','event_fixed_fast','event_fixed_lag','event_fixed_all','event_novel_all','event_pos','event_pos_raw','event_pos_fast','event_pos_novel','event_mixed','event_mixed_pos','event_hybrid_slow','event_hybrid_fast','event_hybrid_one','event_hybrid_pos','event_hybrid_clock','event_hybrid_slow_fast','event_hybrid_query')
FILTER=('filter_uniform','filter_uniform_fast','filter_learned','filter_delay4','filter_delay4_learned','filter_signed')
MODES=(*PARENT,*NEW,*FILTER)

def pool(z,acc,count,prev_ix):
    B,H,T,D=z.shape
    c=torch.cat((acc,acc+z.cumsum(2)),2)
    n=torch.cat((count,count+torch.arange(1,T+1,device=z.device,dtype=z.dtype)[None,None,:,None].expand(B,count.shape[1],-1,-1)),2)
    base=c.gather(2,prev_ix.expand(B,H,T,D));bn=n.gather(2,prev_ix)
    base=torch.where(prev_ix==0,0,base);bn=torch.where(prev_ix==0,0,bn)
    return (c[:,:,1:]-base)/(n[:,:,1:]-bn).clamp_min(1),c,n

class EventBank(nn.Module):
    def __init__(self,old,policy,index):
        super().__init__();self.policy=policy;self.address=old.address
        for name in ('norm','qkv','o','g','ff'):setattr(self,name,getattr(old,name))
        self.period=1 if policy=='event_exact' else (2 if 'all' in policy else (1,1,2,2,4,8)[index])
    def forward(self,x,s,mode='corrective'):
        B,T,D=x.shape;H=4;A=self.address//4;K=D//4
        h=self.norm(x);k,v=self.qkv(h).split((self.address,D),-1)
        k=k.reshape(B,T,H,A).transpose(1,2).float();v=v.reshape(B,T,H,K).transpose(1,2).float();raw=F.normalize(k,dim=-1)
        if s is None:
            prev=raw.new_zeros(B,H,1,A);last=prev;m=raw.new_zeros(B,H,A,K);t0=0;ak=prev;av=v.new_zeros(B,H,1,K);cnt=v.new_zeros(B,H,1,1)
        else:prev,last,m,(t0,ak,av,cnt)=s
        ticks=torch.arange(T,device=x.device)[None,None,:,None]+t0
        sim=(raw*torch.cat((prev,raw[:,:,:-1]),2)).sum(-1).mean(1,keepdim=True)[...,None]
        if ('novel' in self.policy or 'repeat' in self.policy) and self.period>1:
            # shared bank boundaries; opposite-similarity control. Periodic safety bound.
            event=(ticks%(2*self.period)==0)|((sim<.2 if 'novel' in self.policy else sim>=.2)&(ticks%2==0))
        else:event=(ticks%self.period==0).expand(B,1,T,1)
        event=event.expand(B,H,T,1)
        if 'hybrid' in self.policy:
            heads=torch.arange(H,device=x.device)[None,:,None,None]
            synchronous=(heads>=2 if self.policy=='event_hybrid_fast' else heads<3 if self.policy=='event_hybrid_one' else heads<2)
            event=event|synchronous
        ids=torch.arange(1,T+1,device=x.device)[None,None,:,None]
        ix=torch.where(event,ids,0).cummax(2).values
        pi=torch.cat((torch.zeros_like(ix[:,:,:1]),ix[:,:,:-1]),2)
        if 'pos' in self.policy:
            # Bind each position to a cyclic coordinate permutation before pooling.
            # The phase is relative to the last event, including any carried prefix.
            pos=torch.where(pi==0,ids+cnt.long()-1,ids-pi-1)
            def bind(z):
                dim=z.shape[-1];idx=(torch.arange(dim,device=z.device)[None,None,None,:]+pos)%dim
                return z.gather(-1,idx.expand(B,H,T,dim))
            k,v=bind(k),bind(v)
        pooled,ck,cc=pool(k,ak,cnt,pi);vv,cv,_=pool(v,av,cnt,pi)
        if 'clock' in self.policy:pooled=k;vv=v
        if 'mixed' in self.policy:
            pooled=pooled+k;vv=(vv+v)*.5
        q=F.normalize(pooled,dim=-1)
        bank=torch.cat((last,q),2);wk=bank.gather(2,pi.expand(B,H,T,A));end=bank.gather(2,ix[:,:,-1:].expand(B,H,1,A))
        if 'raw' in self.policy or self.policy in ('event_hybrid_clock','event_hybrid_query'):query=raw
        elif 'held' in self.policy or 'lag' in self.policy:query=wk
        else:query=q
        beta=event.float()*(1. if ('fast' in self.policy and self.policy!='event_hybrid_fast') else .5)
        beta=beta*(wk.square().sum(-1,keepdim=True)>0)
        cs=q.new_tensor([.90,.99,.999,.9999]).log()[None,:,None].expand(B,H,T).cumsum(-1);p=cs.exp();w=(cs.unsqueeze(-1)-cs.unsqueeze(-2)).clamp_max(0).exp()
        L=torch.eye(T,device=x.device)+beta*((wk@wk.transpose(-1,-2))*w).tril(-1)
        err=torch.linalg.solve_triangular(L,beta*(vv-(wk@m)*p[...,None]),upper=False,unitriangular=True)
        r=((query@wk.transpose(-1,-2))*w*torch.ones(T,T,device=x.device,dtype=torch.bool).tril())@err+(query@m)*p[...,None]
        m=m*p[:,:,-1,None,None]+wk.transpose(-1,-2)@(err*(cs[:,:,-1:]-cs).exp()[...,None])
        y=x+torch.sigmoid(self.g(h))*self.o(r.transpose(1,2).reshape(B,T,D).to(x.dtype))
        lastix=ix[:,:,-1:]
        ak=ck[:,:,-1:]-torch.where(lastix==0,0,ck.gather(2,lastix.expand(B,H,1,A)))
        av=cv[:,:,-1:]-torch.where(lastix==0,0,cv.gather(2,lastix.expand(B,H,1,K)))
        cnt=cc[:,:,-1:]-torch.where(lastix==0,0,cc.gather(2,lastix))
        self.last_active=float(event.detach().float().mean())
        return y+self.ff(y),(raw[:,:,-1:],end,m,(t0+T,ak,av,cnt))

class FilterBank(nn.Module):
    """Causal temporal coordinate filters, applied to both read and write keys."""
    def __init__(self,old,policy):
        super().__init__();self.policy=policy;self.address=old.address
        for name in ('norm','qkv','o','g','ff'):setattr(self,name,getattr(old,name))
        self.lags=(0,1,2,4,8,16)
        logits=torch.zeros(4,6)
        if 'delay4' in policy:logits[:,3]=4
        if 'signed' in policy:logits[:,0]=1;logits[:,1]=-1
        if 'learned' in policy or 'signed' in policy:self.weights=nn.Parameter(logits)
        else:self.register_buffer('weights',logits)
    def forward(self,x,s,mode='corrective'):
        B,T,D=x.shape;H=4;A=self.address//4;K=D//4
        h=self.norm(x);k,v=self.qkv(h).split((self.address,D),-1)
        q=F.normalize(k.reshape(B,T,H,A).transpose(1,2).float(),dim=-1);v=v.reshape(B,T,H,K).transpose(1,2).float()
        pk,_,m,history=(None,)*4 if s is None else s
        seq=torch.cat((q.new_zeros(B,H,16,A) if history is None else history,q),2)
        weights=self.weights.float()
        weights=weights/(weights.abs().sum(-1,keepdim=True).clamp_min(1)) if 'signed' in self.policy else weights.softmax(-1)
        combined=sum(seq[:,:,16-lag:16-lag+T]*weights[None,:,i,None,None] for i,lag in enumerate(self.lags))
        q=F.normalize(combined,dim=-1)
        wk=torch.cat((torch.zeros_like(q[:,:,:1]) if pk is None else pk,q[:,:,:-1]),2)
        valid=(wk.square().sum(-1,keepdim=True)>0).float()
        read,_,m=solve(wk,v,m,valid,beta=1. if 'fast' in self.policy or 'delay4' in self.policy else .5)
        r=read(q);y=x+torch.sigmoid(self.g(h))*self.o(r.transpose(1,2).reshape(B,T,D).to(x.dtype))
        return y+self.ff(y),(q[:,:,-1:],None,m,seq[:,:,-16:])

class Compressed(Asynchronous):
    def __init__(self,width=64,mode='collapsed_half',rank=4,window=128):
        super().__init__(width,'collapsed_half' if mode in (*NEW,*FILTER) else mode,rank,window)
        if mode in NEW:self.core.banks=nn.ModuleList(EventBank(b,mode,i) for i,b in enumerate(self.core.banks))

        if mode in FILTER:self.core.banks=nn.ModuleList(FilterBank(b,mode) for b in self.core.banks)
