"""Causal bidirectional corrective operators, with matched direct-history controls.
Reverse relationships are acquired only after the current sensory group is complete.
All memory updates use exact triangular solves, no per-step device synchronization.
"""
import torch
from torch import nn
import torch.nn.functional as F
from holo304 import Holographic, MODES as PARENT

NEW=('reverse','reverse_scramble','direct_history','transpose','innovation','persistence','reverse_strong','reverse_deep','reverse_noread','innovation_only','local_only','local_half','local_strong','error_feedback','error_feedback_half','error_feedback_negative','error_feedback_deep','value_rms','read_rms','both_rms','read_soft','read_global','value_soft','read_tanh','key_pair','key_product','key_difference','key_mix','key_lag','key_product_only','key_lag2','key_lag4','key_lag_fast','key_lag_query','key_lag_write','key_lag8','key_lag16','key_lag4_fast')
MODES=tuple(dict.fromkeys((*PARENT,*NEW)))

def solve(wk,v,m,valid,beta=.5):
    B,H,T,A=wk.shape;K=v.shape[-1]
    cs=wk.new_tensor([.90,.99,.999,.9999]).log()[None,:,None].expand(B,H,T).cumsum(-1)
    p=cs.exp();w=(cs.unsqueeze(-1)-cs.unsqueeze(-2)).clamp_max(0).exp()
    mask=torch.ones(T,T,device=wk.device,dtype=torch.bool).tril()
    if m is None:m=wk.new_zeros(B,H,A,K)
    wk=F.normalize(wk,dim=-1)*valid
    L=torch.eye(T,device=wk.device)+beta*((wk@wk.transpose(-1,-2))*w).tril(-1)
    err=torch.linalg.solve_triangular(L,beta*(v-(wk@m)*p[...,None])*valid,upper=False,unitriangular=True)
    tail=(cs[:,:,-1:]-cs).exp();new=m*p[:,:,-1,None,None]+wk.transpose(-1,-2)@(err*tail[...,None])
    def read(q):return ((q@wk.transpose(-1,-2))*w*mask)@err+(q@m)*p[...,None]
    def transpose_read(q):return ((q@err.transpose(-1,-2))*w*mask)@wk+(q@m.transpose(-1,-2))*p[...,None]
    return read,transpose_read,new

class AlgebraBank(nn.Module):
    def __init__(self,old,policy):
        super().__init__();self.policy=policy;self.address=old.address
        self.norm=old.norm;self.qkv=old.qkv;self.o=old.o;self.g=old.g;self.ff=old.ff
    def forward(self,x,s,mode='corrective'):
        B,T,D=x.shape;H=4;A=self.address//H;K=D//H
        h=self.norm(x);k,v=self.qkv(h).split((self.address,D),-1)
        k=k.reshape(B,T,H,A).transpose(1,2).float();v=v.reshape(B,T,H,K).transpose(1,2).float();q=F.normalize(k,dim=-1)
        pk,pv,m,rev=(None,)*4 if s is None else s
        if self.policy.startswith('key_'):
            prior=rev
            raw=k
            kn=F.normalize(raw,dim=-1)
            lag={'key_lag2':2,'key_lag4':4,'key_lag4_fast':4,'key_lag8':8,'key_lag16':16}.get(self.policy,1)
            history=torch.cat((kn.new_zeros(B,H,lag,A) if prior is None else prior,kn),2)
            prev=history[:,:,:T]
            product=F.normalize(kn*prev,dim=-1)
            if self.policy=='key_pair':k=kn+prev
            elif self.policy=='key_product':k=kn+product
            elif self.policy=='key_difference':k=kn-prev
            elif self.policy=='key_mix':k=kn+.5*prev+.5*product
            elif self.policy in ('key_lag','key_lag2','key_lag4','key_lag_fast','key_lag_query','key_lag_write','key_lag8','key_lag16','key_lag4_fast'):k=prev
            elif self.policy=='key_product_only':k=product
            q=F.normalize(k,dim=-1);rev=history[:,:,-lag:].clone()
            if self.policy=='key_lag_query':k=kn
            if self.policy=='key_lag_write':q=kn
        wk=torch.cat((torch.zeros_like(k[:,:,:1]) if pk is None else pk,k[:,:,:-1]),2)
        vp=torch.cat((torch.zeros_like(v[:,:,:1]) if pv is None else pv,v[:,:,:-1]),2)
        valid=q.new_ones(B,1,T,1)
        if pk is None:valid[:,:,0]=0
        target=v-vp if self.policy in ('innovation','innovation_only') else v
        if self.policy in ('value_rms','both_rms'):target=.5*v/(v.square().mean(-1,keepdim=True)+1e-5).sqrt()
        if self.policy=='value_soft':target=v/(1+v.square().mean(-1,keepdim=True)).sqrt()
        read,tr,new=solve(wk,target,m,valid,beta=1. if self.policy in ('key_lag_fast','key_lag4_fast') else .5)
        if self.policy in ('reverse','reverse_strong','reverse_scramble','reverse_noread'):
            # Completed pair: current value -> previous address. This is a learned
            # reverse association, not a guaranteed algebraic matrix inverse.
            rv=F.normalize(v,dim=-1)
            dest=F.normalize(wk,dim=-1)
            if self.policy=='reverse_scramble':dest=dest.roll(1,-1)*torch.where(torch.arange(A,device=x.device)%2==0,1.,-1.)
            inv,_,rev=solve(rv,dest,rev,valid)
            a=inv(rv)
            if self.policy!='reverse_noread':q=F.normalize(q+(.75 if self.policy=='reverse_strong' else .25)*a,dim=-1)
        elif self.policy=='direct_history':q=F.normalize(q+.25*F.normalize(wk,dim=-1),dim=-1)
        elif self.policy=='transpose':q=F.normalize(q+.25*tr(F.normalize(v,dim=-1)),dim=-1)
        r=read(q)
        if self.policy in ('read_rms','both_rms'):r=.5*r/(r.square().mean(-1,keepdim=True)+.01).sqrt()
        if self.policy=='read_soft':r=r/(r.square().mean(-1,keepdim=True)+.25).sqrt()
        if self.policy=='read_global':r=.5*r/(r.square().mean((1,3),keepdim=True)+.01).sqrt()
        if self.policy=='read_tanh':r=.5*(2*r).tanh()
        if self.policy in ('innovation','persistence'):r=r+v
        if self.policy=='local_only':r=v
        if self.policy=='local_half':r=r+.5*v
        if self.policy=='local_strong':r=r+2*v
        if self.policy in ('error_feedback','error_feedback_half','error_feedback_negative'):
            error=(v-read(F.normalize(wk,dim=-1)))*valid
            r=r+{'error_feedback':1.,'error_feedback_half':.5,'error_feedback_negative':-1.}[self.policy]*error
        y=x+torch.sigmoid(self.g(h))*self.o(r.transpose(1,2).reshape(B,T,D).to(x.dtype))
        return y+self.ff(y),(k[:,:,-1:],v[:,:,-1:],new,rev)

class Algebra(Holographic):
    def __init__(self,width=64,mode='collapsed_half',rank=4,window=128):
        super().__init__(width,'collapsed_half' if mode in NEW else mode,rank,window)
        if mode in NEW:
            for i,b in enumerate(self.core.banks):
                if mode not in ('reverse_deep','error_feedback_deep') or i>=4:self.core.banks[i]=AlgebraBank(b,{'reverse_deep':'reverse','error_feedback_deep':'error_feedback'}.get(mode,mode))
