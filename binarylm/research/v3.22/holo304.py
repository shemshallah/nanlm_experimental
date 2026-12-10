"""Cross-bank shared acquisition coordinates and chronological associative field.
A shared anchor gives six value spaces one common causal address trajectory.
No future observations, no per-token device synchronization.
"""
import torch
from torch import nn
import torch.nn.functional as F
from rank303 import ElasticRank
from internal292 import InternalCore

MODES=('collapsed_half','base','basis','anchor','blend','scrambled','consolidated')

class FieldBank(nn.Module):
    def __init__(self,old,mode,i):
        super().__init__(); self.mode=mode;self.i=i;self.address=old.address
        self.norm=old.norm;self.o=old.o;self.g=old.g;self.ff=old.ff
        d=old.qkv.in_features;a=self.address
        self.value=nn.Linear(d,d,bias=False)
        with torch.no_grad():self.value.weight.copy_(old.qkv.weight[a:])
    def forward(self,x,s,mode,*,basis,anchor=None,previous=None):
        B,T,D=x.shape;H=4;A=self.address//H;K=D//H
        h=self.norm(x)
        v=self.value(h).reshape(B,T,H,K).transpose(1,2).float()
        if self.mode in ('anchor','scrambled','consolidated') and anchor is not None:
            k=anchor
            if self.mode=='scrambled':k=k.roll(self.i,-1)*torch.where(torch.arange(A,device=x.device)%2==0,1.,-1.)
        else:
            k=basis(h).reshape(B,T,H,A).transpose(1,2).float()
            if self.mode=='blend' and anchor is not None:k=(F.normalize(k,dim=-1)+F.normalize(anchor,dim=-1))*.7071067811865476
        q=F.normalize(k,dim=-1)
        pk,pv,m,n=(None,)*4 if s is None else s
        wk=torch.cat((torch.zeros_like(k[:,:,:1]) if pk is None else pk,k[:,:,:-1]),2)
        valid=q.new_ones(B,1,T,1)
        if pk is None:valid[:,:,0]=0
        wk=F.normalize(wk,dim=-1)*valid
        decay=q.new_tensor([.90,.99,.999,.9999]);cs=decay.log()[None,:,None].expand(B,H,T).cumsum(-1)
        p=cs.exp();w=(cs.unsqueeze(-1)-cs.unsqueeze(-2)).clamp_max(0).exp()
        dt=torch.arange(T,device=x.device)[:,None]-torch.arange(T,device=x.device)[None,:]
        if m is None:m=q.new_zeros(B,H,A,K)
        # Nonlinear predictive consolidation: the previous bank's acquired read
        # is itself part of the current value target, without a future-time dependency.
        if self.mode=='consolidated' and previous is not None:v=v+.5*previous.tanh()
        L=torch.eye(T,device=x.device)+.5*((wk@wk.transpose(-1,-2))*w).tril(-1)
        rhs=.5*(v-(wk@m)*p[...,None])*valid
        err=torch.linalg.solve_triangular(L,rhs,upper=False,unitriangular=True)
        r=((q@wk.transpose(-1,-2))*w*(dt>=0))@err+(q@m)*p[...,None]
        tail=(cs[:,:,-1:]-cs).exp();m=m*p[:,:,-1,None,None]+wk.transpose(-1,-2)@(err*tail[...,None])
        y=x+torch.sigmoid(self.g(h))*self.o(r.transpose(1,2).reshape(B,T,D).to(x.dtype))
        return y+self.ff(y),(k[:,:,-1:],v[:,:,-1:],m,None),k,r

class FieldCore(InternalCore):
    def forward(self,x,s=None,features=None):
        z=self.inp(((x[...,None]>>torch.arange(8,device=x.device))&1).float()*2-1)
        z=z+F.embedding(x,self.out[1].weight)*self.out[1].in_features**.5
        old,bs=(None,[None]*6) if s is None else s
        old=z.new_zeros(z.shape[0],4,z.shape[-1]) if old is None else old
        cat=torch.cat((old,z),1);h=z+self.local(cat.transpose(1,2)).transpose(1,2)
        states=[];anchor=None;previous=None
        for b,t in zip(self.banks,bs):
            h,t,k,previous=b(h,t,self.mode,basis=self.basis,anchor=anchor,previous=previous)
            if anchor is None:anchor=k
            states.append(t)
        return self.out(h),(cat[:,-4:],states)

class Holographic(ElasticRank):
    def __init__(self,width=64,mode='collapsed_half',rank=4,window=128):
        super().__init__(width,mode if mode in ('collapsed_half','base') else 'collapsed_half',rank,window)
        if mode in ('collapsed_half','base'):return
        z=self.core;z.__class__=FieldCore
        a=self.addresses[0];z.basis=nn.Linear(width,a,bias=False)
        with torch.no_grad():z.basis.weight.copy_(z.banks[0].qkv.weight[:a])
        z.banks=nn.ModuleList(FieldBank(b,mode,i) for i,b in enumerate(z.banks))

# Sharing across retention timescales, rather than between representational banks.
MODES=MODES+('clock_basis','clock_full','clock_full_narrow','clock_full_mix')
class ClockBank(nn.Module):
    def __init__(self,old,mode):
        super().__init__();self.mode=mode;d=old.qkv.in_features;a=old.address//4
        self.norm=old.norm;self.o=old.o;self.g=old.g;self.ff=old.ff
        self.address=old.address
        self.a=max(1,a//4) if mode=='clock_full_narrow' else a
        self.key=nn.Linear(d,self.a,bias=False);self.value=nn.Linear(d,d,bias=False)
        with torch.no_grad():
            self.key.weight.copy_(old.qkv.weight[:self.a]);self.value.weight.copy_(old.qkv.weight[old.address:])
        if mode=='clock_full_mix':
            self.mix=nn.Linear(d,4,bias=False);nn.init.zeros_(self.mix.weight)
    def forward(self,x,s,mode='corrective'):
        B,T,D=x.shape;H=4;A=self.a;K=D//4 if self.mode=='clock_basis' else D
        h=self.norm(x);k=self.key(h).float()[:,None].expand(-1,H,-1,-1);q=F.normalize(k,dim=-1)
        v=self.value(h).float()
        v=v.reshape(B,T,H,K).transpose(1,2) if self.mode=='clock_basis' else v[:,None].expand(-1,H,-1,-1)
        pk,pv,m,n=(None,)*4 if s is None else s
        wk=torch.cat((torch.zeros_like(k[:,:,:1]) if pk is None else pk,k[:,:,:-1]),2)
        valid=q.new_ones(B,1,T,1)
        if pk is None:valid[:,:,0]=0
        wk=F.normalize(wk,dim=-1)*valid
        decay=q.new_tensor([.90,.99,.999,.9999]);cs=decay.log()[None,:,None].expand(B,H,T).cumsum(-1)
        p=cs.exp();w=(cs.unsqueeze(-1)-cs.unsqueeze(-2)).clamp_max(0).exp()
        dt=torch.arange(T,device=x.device)[:,None]-torch.arange(T,device=x.device)[None,:]
        if m is None:m=q.new_zeros(B,H,A,K)
        L=torch.eye(T,device=x.device)+.5*((wk@wk.transpose(-1,-2))*w).tril(-1)
        rhs=.5*(v-(wk@m)*p[...,None])*valid
        err=torch.linalg.solve_triangular(L,rhs,upper=False,unitriangular=True)
        r=((q@wk.transpose(-1,-2))*w*(dt>=0))@err+(q@m)*p[...,None]
        tail=(cs[:,:,-1:]-cs).exp();m=m*p[:,:,-1,None,None]+wk.transpose(-1,-2)@(err*tail[...,None])
        if self.mode=='clock_basis':r=r.transpose(1,2).reshape(B,T,D)
        elif self.mode=='clock_full_mix':r=(r*self.mix(h).float().softmax(-1).transpose(1,2)[...,None]).sum(1)
        else:r=r.mean(1)
        y=x+torch.sigmoid(self.g(h))*self.o(r.to(x.dtype))
        return y+self.ff(y),(k[:,:,-1:],v[:,:,-1:],m,None)

_Interbank=Holographic
class Holographic(_Interbank):
    def __init__(self,width=64,mode='collapsed_half',rank=4,window=128):
        super().__init__(width,'collapsed_half' if mode.startswith('clock_') else mode,rank,window)
        if mode.startswith('clock_'):
            self.core.banks=nn.ModuleList(ClockBank(b,mode) for b in self.core.banks)

# Learn when and how much to acquire, not only the address geometry.
MODES=MODES+('plastic_rate','plastic_decay','plastic_joint','rate_quarter','rate_eighth','rate_threequarter','rate_nine','rate_one','plastic_strong')
class PlasticBank(nn.Module):
    def __init__(self,old,mode):
        super().__init__();self.mode=mode;self.address=old.address
        for name in ('norm','qkv','o','g','ff'):setattr(self,name,getattr(old,name))
        d=old.qkv.in_features
        if mode in ('plastic_rate','plastic_joint','plastic_strong'):
            self.rate=nn.Linear(d,4,bias=False);nn.init.zeros_(self.rate.weight)
        if mode in ('plastic_decay','plastic_joint','plastic_strong'):
            self.decay=nn.Linear(d,4,bias=False);nn.init.zeros_(self.decay.weight)
    def forward(self,x,s,mode='corrective'):
        B,T,D=x.shape;H=4;A=self.address//H;K=D//H
        h=self.norm(x);k,v=self.qkv(h).split((self.address,D),-1)
        k=k.reshape(B,T,H,A).transpose(1,2).float();v=v.reshape(B,T,H,K).transpose(1,2).float();q=F.normalize(k,dim=-1)
        pk,pv,m,n=(None,)*4 if s is None else s
        wk=torch.cat((torch.zeros_like(k[:,:,:1]) if pk is None else pk,k[:,:,:-1]),2)
        valid=q.new_ones(B,1,T,1)
        if pk is None:valid[:,:,0]=0
        wk=F.normalize(wk,dim=-1)*valid
        logdec=q.new_tensor([.90,.99,.999,.9999]).log()[None,:,None].expand(B,H,T)
        if hasattr(self,'decay'):logdec=logdec*torch.exp(2*self.decay(h).float().transpose(1,2).tanh())
        beta=q.new_full((B,H,T,1),{'rate_quarter':.25,'rate_eighth':.125,'rate_threequarter':.75,'rate_nine':.9,'rate_one':1.}.get(self.mode,.5))
        if hasattr(self,'rate'):beta=(self.rate(h).float().transpose(1,2).unsqueeze(-1)+(1.0986122886681098 if self.mode=='plastic_strong' else 0.)).sigmoid()
        cs=logdec.cumsum(-1);p=cs.exp();w=(cs.unsqueeze(-1)-cs.unsqueeze(-2)).clamp_max(0).exp()
        dt=torch.arange(T,device=x.device)[:,None]-torch.arange(T,device=x.device)[None,:]
        if m is None:m=q.new_zeros(B,H,A,K)
        L=torch.eye(T,device=x.device)+beta*((wk@wk.transpose(-1,-2))*w).tril(-1)
        rhs=beta*(v-(wk@m)*p[...,None])*valid
        err=torch.linalg.solve_triangular(L,rhs,upper=False,unitriangular=True)
        r=((q@wk.transpose(-1,-2))*w*(dt>=0))@err+(q@m)*p[...,None]
        tail=(cs[:,:,-1:]-cs).exp();m=m*p[:,:,-1,None,None]+wk.transpose(-1,-2)@(err*tail[...,None])
        y=x+torch.sigmoid(self.g(h))*self.o(r.transpose(1,2).reshape(B,T,D).to(x.dtype))
        return y+self.ff(y),(k[:,:,-1:],v[:,:,-1:],m,None)
_Clock=Holographic
class Holographic(_Clock):
    def __init__(self,width=64,mode='collapsed_half',rank=4,window=128):
        plastic=mode.startswith(('plastic_','rate_'))
        super().__init__(width,'collapsed_half' if plastic else mode,rank,window)
        if plastic:self.core.banks=nn.ModuleList(PlasticBank(b,mode) for b in self.core.banks)
