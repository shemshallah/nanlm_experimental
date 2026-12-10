"""Six banks with independently sized neural and associative geometries.
Common carrier keeps identity paths across independently sized bank interiors.
Rectangular memory maps key coordinates to value coordinates without padding.
"""
import torch
from torch import nn
import torch.nn.functional as F
from model import Bank
from internal292 import InternalCore
from shared_phase299 import SharedPhaseLattice

class RectBank(Bank):
    def __init__(self,d,a):
        super().__init__(d)
        assert d%4==a%4==0 and a>0
        self.address=a
        if a!=d:self.qkv=nn.Linear(d,2*a+d,bias=False)
    def forward(self,x,s,mode='corrective'):
        B,T,D=x.shape;H=4;K=D//H;A=self.address//H
        h=self.norm(x)
        q,k,v=self.qkv(h).split((4*A,4*A,D),-1)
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

class CarrierBank(nn.Module):
    def __init__(self,carrier,d,a):
        super().__init__();self.bank=Bank(d) if a==d else RectBank(d,a)
        self.in_map=nn.Identity() if carrier==d else nn.Linear(carrier,d,bias=False)
        self.out_map=nn.Identity() if carrier==d else nn.Linear(d,carrier,bias=False)
    def forward(self,x,s,mode):
        u=self.in_map(x);y,s=self.bank(u,s,mode)
        return x+self.out_map(y-u),s

def round4(x):return max(4,4*round(x/4))
def profile(d,mode):
    if mode in ('rect_early','rect_late','rect_alternating'):
        small=round4(d*.5);large=2*d-small
        a=[large]*3+[small]*3 if mode=='rect_early' else [small]*3+[large]*3 if mode=='rect_late' else [small,large]*3
        return [d]*6,a
    if mode in ('rect_budget_half','rect_budget_double'):
        r=.5 if mode.endswith('half') else 2.;w=round4(d*(9/(7+2*r))**.5);return [w]*6,[round4(w*r)]*6
    if mode in ('base','rect_half','rect_double'):return [d]*6,[round4(d*({'base':1,'rect_half':.5,'rect_double':2}[mode]))]*6
    # All three arrangements have identical widths as a multiset, hence identical budgets.
    ratios={'deep':(.65,.75,.95,1.1,1.25,1.3),'early':(1.3,1.25,1.1,.95,.75,.65),'middle':(.65,.95,1.3,1.25,1.1,.75),'uniform_adapter':(1,)*6,'deep_rect':(.65,.75,.95,1.1,1.25,1.3)}[mode]
    # Use an identical carrier for the asymmetric and adapter control arms.
    # Scale the interiors to match the full-width baseline approximately.
    c=round4(d*.5)
    widths=[round4(d*r*.92) for r in ratios]
    if mode=='deep_rect':addresses=[round4(v*.5) for v in widths]
    else:addresses=widths[:]
    return widths,addresses

MODES=('base','rect_half','rect_double','deep','early','middle','uniform_adapter','deep_rect','rect_budget_half','rect_budget_double','rect_early','rect_late','rect_alternating')
class Elastic(SharedPhaseLattice):
    def __init__(self,width=48,mode='base',rank=4,window=128):
        # Avoid constructing and discarding a full-size parent when testing large sizes.
        nn.Module.__init__(self);self.g=1;self.rank=rank;self.window=window
        self.widths,self.addresses=profile(width,mode)
        c=self.widths[0] if mode=='base' or mode.startswith('rect') else round4(width*.5)
        self.carrier=c;self.core=InternalCore.__new__(InternalCore);nn.Module.__init__(self.core)
        z=self.core;z.mode='corrective';z.readout='tied';z.internal='base';z.inp=nn.Linear(8,c);z.local=nn.Conv1d(c,c,5,groups=c)
        z.banks=nn.ModuleList([Bank(d) if mode=='base' else RectBank(d,a) if c==d and mode.startswith('rect') else CarrierBank(c,d,a) for d,a in zip(self.widths,self.addresses)])
        z.out=nn.Sequential(nn.LayerNorm(c),nn.Linear(c,256))
