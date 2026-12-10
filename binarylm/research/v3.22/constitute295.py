"""Composed experienced operators, with the original parameter layout."""
import torch
import torch.nn.functional as F
from model import Bank
from reciprocal294 import SymbioticLattice

class ConstitutedBank(Bank):
    def forward(self,x,s,mode):
        if self.policy=='base':return super().forward(x,s,mode)
        if self.policy.startswith('residual') or self.policy=='shared':return self.residual(x,s)
        if self.policy.startswith('wide'):return self.wide(x,s)
        B,T,D=x.shape; H,K=4,D//4
        a=self.norm(x); q,k,v=self.qkv(a).reshape(B,T,3,H,K).permute(2,0,3,1,4).unbind(0)
        q=F.normalize(q.float(),dim=-1);k=k.float();v=v.float()
        pk,pv,m,n=(None,)*4 if s is None else s
        wk=F.normalize(torch.cat((torch.zeros_like(k[:,:,:1]) if pk is None else pk,k[:,:,:-1]),2),dim=-1)
        decay=q.new_tensor([.90,.99,.999,.9999]);dt=torch.arange(T,device=x.device)[:,None]-torch.arange(T,device=x.device)[None,:]
        cs=decay.log()[None,:,None].expand(B,H,T).cumsum(-1);p=cs.exp();w=(cs.unsqueeze(-1)-cs.unsqueeze(-2)).clamp_max(0).exp()
        if m is None:m=q.new_zeros(B,H,K,K)
        beta=.5; gram=(wk@wk.transpose(-1,-2))*w
        L=torch.eye(T,device=x.device)+beta*gram.tril(-1)
        err=torch.linalg.solve_triangular(L,beta*(v-(wk@m)*p[...,None]),upper=False,unitriangular=True)
        if pk is None:err=err*torch.cat((err.new_zeros(1),err.new_ones(T-1)))[None,None,:,None]
        def read(query):return ((query@wk.transpose(-1,-2))*w*(dt>=0))@err+(query@m)*p[...,None]
        r=read(q)
        if self.policy=='parallel':out=r
        else:
            source=F.normalize(r,dim=-1); qt=q.transpose(1,2); st=source.transpose(1,2)
            if self.policy=='local':u=source
            elif self.policy=='fixed':u=source.roll(1,1)
            elif self.policy=='mean':u=source.mean(1,keepdim=True).expand_as(source)
            else:
                score=qt@st.transpose(-1,-2)*3
                if self.policy=='cross':score=score.masked_fill(torch.eye(H,device=x.device,dtype=torch.bool),-torch.inf)
                u=(score.softmax(-1)@st).transpose(1,2)
            second=read(F.normalize(q+u,dim=-1));out=r+.5*(second-r)
        tail=(cs[:,:,-1:]-cs).exp();m=m*p[:,:,-1,None,None]+wk.transpose(-1,-2)@(err*tail[...,None])
        y=x+torch.sigmoid(self.g(a))*self.o(out.transpose(1,2).reshape(B,T,D).to(x.dtype));return y+self.ff(y),(k[:,:,-1:],v[:,:,-1:],m,None)

    def residual(self,x,s):
        # Four time scales acquire complementary corrections to a shared target.
        B,T,D=x.shape;H,K=4,D//4;a=self.norm(x)
        q,k,v=self.qkv(a).reshape(B,T,3,H,K).permute(2,0,3,1,4).unbind(0)
        q=F.normalize(q.float(),dim=-1);k=k.float();v=v.float()
        pk,pv,m,n=(None,)*4 if s is None else s
        wk=F.normalize(torch.cat((torch.zeros_like(k[:,:,:1]) if pk is None else pk,k[:,:,:-1]),2),dim=-1)
        valid=q.new_ones(T)
        if pk is None:valid[0]=0
        if m is None:m=q.new_zeros(B,H,K,K)
        target=v.sum(1)/2
        dt=torch.arange(T,device=x.device)[:,None]-torch.arange(T,device=x.device)[None,:]
        decays=[.90,.99,.999,.9999];rs=[None]*H;ms=[None]*H
        order=range(H-1,-1,-1) if self.policy=='residualreverse' else range(H)
        remaining=target
        for i in order:
            key=wk[:,i];query=q[:,i];old=m[:,i];decay=q.new_tensor(decays[i]);w=decay**dt.clamp_min(0);p=decay**torch.arange(1,T+1,device=x.device)
            L=torch.eye(T,device=x.device)+.5*((key@key.transpose(-1,-2))*w).tril(-1)
            desired=target if self.policy=='shared' else remaining
            err=torch.linalg.solve_triangular(L,.5*(desired-(key@old)*p[None,:,None])*valid[None,:,None],upper=False,unitriangular=True)
            rs[i]=((query@key.transpose(-1,-2))*w*(dt>=0))@err+(query@old)*p[None,:,None]
            # Read the old operator at the write address before the new transition is incorporated.
            pred=((key@key.transpose(-1,-2))*w*(dt>0))@err+(key@old)*p[None,:,None]
            if self.policy=='residualdetached':pred=pred.detach()
            if self.policy=='residualwrong':pred=pred.roll(1,-1)
            remaining=remaining-pred
            ms[i]=old*p[-1]+key.transpose(-1,-2)@(err*p.flip(0)[None,:,None]/decay)
        r=torch.stack(rs,1);y=x+torch.sigmoid(self.g(a))*self.o(r.transpose(1,2).reshape(B,T,D).to(x.dtype))
        return y+self.ff(y),(k[:,:,-1:],v[:,:,-1:],torch.stack(ms,1),None)

    def wide(self,x,s):
        # Cross-head keys, independent value subspaces and memory timescales.
        B,T,D=x.shape;H,K=4,D//4;a=self.norm(x)
        q,k,v=self.qkv(a).reshape(B,T,3,H,K).permute(2,0,3,1,4).unbind(0)
        q=F.normalize(q.float(),dim=-1);k=k.float();v=v.float()
        pk,pv,m,n=(None,)*4 if s is None else s
        wk=F.normalize(torch.cat((torch.zeros_like(k[:,:,:1]) if pk is None else pk,k[:,:,:-1]),2),dim=-1)
        valid=q.new_ones(T)
        if pk is None:valid[0]=0
        # Each temporal operator sees the entire address, with its own head emphasized.
        eye=torch.eye(H,device=x.device)
        scale=eye if self.policy=='wideblock' else (eye+.35*(1-eye)) if self.policy=='widebiased' else torch.ones_like(eye)
        def lift(u):return F.normalize((u[:,None]*scale[None,:,:,None,None]).transpose(2,3).flatten(-2),dim=-1)
        key=lift(wk);query=lift(q)
        decay=q.new_tensor([.90,.99,.999,.9999]);dt=torch.arange(T,device=x.device)[:,None]-torch.arange(T,device=x.device)[None,:]
        cs=decay.log()[None,:,None].expand(B,H,T).cumsum(-1);p=cs.exp();w=(cs.unsqueeze(-1)-cs.unsqueeze(-2)).clamp_max(0).exp()
        if m is None:m=q.new_zeros(B,H,D,K)
        L=torch.eye(T,device=x.device)+.5*((key@key.transpose(-1,-2))*w).tril(-1)
        err=torch.linalg.solve_triangular(L,.5*(v-(key@m)*p[...,None])*valid[None,None,:,None],upper=False,unitriangular=True)
        r=((query@key.transpose(-1,-2))*w*(dt>=0))@err+(query@m)*p[...,None]
        tail=(cs[:,:,-1:]-cs).exp();m=m*p[:,:,-1,None,None]+key.transpose(-1,-2)@(err*tail[...,None])
        y=x+torch.sigmoid(self.g(a))*self.o(r.transpose(1,2).reshape(B,T,D).to(x.dtype));return y+self.ff(y),(k[:,:,-1:],v[:,:,-1:],m,None)

class ConstitutedLattice(SymbioticLattice):
    def __init__(self,width=48,rank=4,policy='base',where='all'):
        super().__init__(width,rank)
        for i,b in enumerate(self.core.banks):
            b.__class__=ConstitutedBank;b.policy=policy if where=='all' or i>=4 else 'base'
