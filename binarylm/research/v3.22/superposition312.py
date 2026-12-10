"""Causal lifted associative operators, optional second application of learned map."""
import math, torch
from torch import nn
import torch.nn.functional as F
from resonance309 import ModeBank,scan
from algebra306 import solve
from operators311 import Modulated,MODES as PARENT
NEW=('lift_duplicate','lift_product','lift_product_weak','lift_product_only','lift_temporal','lift_signed','lift_compose','lift_compose_local','compose','compose_local','lift_deep','bind_joint','bind_key','bind_value','bind_fixed','bind_anti','route_soft','route_hard','route_local','route_reverse','route_learned')
MODES=(*PARENT,*NEW)
def rotate(x,angle):
    # Orthogonal rotation of each pair of coordinates. Odd tail untouched.
    n=x.shape[-1]//2*2; a,b=x[...,:n:2],x[...,1:n:2]; c,s=angle.cos(),angle.sin()
    return torch.cat((torch.stack((c*a-s*b,s*a+c*b),-1).flatten(-2),x[...,n:]),-1)

def lift(q,mode):
    if mode=='lift_duplicate':return torch.cat((q,q),-1)/math.sqrt(2)
    if mode=='lift_signed':p=q.roll(1,-1)*torch.where(torch.arange(q.shape[-1],device=q.device)%2==0,1.,-1.)
    else:p=F.normalize(q*q.roll(1,-1),dim=-1)
    if mode=='lift_product_only':return p
    a=.25 if mode=='lift_product_weak' else 1.
    return torch.cat((q,a*p),-1)/math.sqrt(1+a*a)
class SuperBank(ModeBank):
    def __init__(self,old,policy):
        super().__init__(old,'resonance_local');self.superpolicy=policy
        if policy=='route_learned':
            self.router=nn.Linear(self.address,4,bias=False);nn.init.normal_(self.router.weight,std=.01)
    def forward(self,x,s,mode='corrective'):
        B,T,D=x.shape;H=4;A=self.address//H;K=D//H;policy=self.superpolicy
        h=self.norm(x);k,v=self.qkv(h).split((self.address,D),-1)
        q=F.normalize(k.reshape(B,T,H,A).transpose(1,2).float(),dim=-1);v=v.reshape(B,T,H,K).transpose(1,2).float()
        pk,pq,m,prev=(None,)*4 if s is None else s
        r=.999*self.radius_raw.float().sigmoid();a=math.pi*self.phase_raw.float().tanh()
        real,imag=scan(q[:,:,None].expand(-1,-1,2,-1,-1),prev,r,a)
        coord=F.normalize(F.normalize(real,dim=-1).mean(2)+q,dim=-1)
        if policy=='lift_temporal':
            earlier=torch.cat((torch.zeros_like(coord[:,:,:1]) if pq is None else pq,coord[:,:,:-1]),2)
            product=F.normalize(coord*earlier,dim=-1)
            f=F.normalize(torch.cat((coord,product),-1),dim=-1)
        elif policy.startswith('route'):
            # Context selects a soft operator basis, shared adaptive matrix stores
            # two address-conditioned transformations. No externally supplied IDs.
            src=q if policy=='route_local' else F.normalize(real[:,:,1],dim=-1)
            if policy=='route_reverse':src=src.roll(1,1)
            logit=3*src.mean(-1,keepdim=True)*math.sqrt(A)
            if policy=='route_learned':logit=logit+self.router(coord.transpose(1,2).reshape(B,T,self.address).to(x.dtype)).transpose(1,2).unsqueeze(-1).float()
            w=logit.sigmoid().clamp(.001,.999)
            if policy=='route_hard':w=(w>.5).float()*.998+.001
            f=torch.cat((coord*w.sqrt(),coord*(1-w).sqrt()),-1)
        elif policy.startswith('bind'):
            # One angle per head, produced by completed sensory group. Orthogonal
            # context frame binds both source and destination; use source's frame
            # on acquisition, and current query's frame on retrieval.
            angle=math.pi*torch.tanh(F.normalize(real[:,:,1],dim=-1).mean(-1,keepdim=True)*math.sqrt(A))
            if policy=='bind_fixed':angle=angle*0+.6
            if policy=='bind_anti':angle=angle.roll(1,1)
            f=coord if policy=='bind_value' else rotate(coord,angle)
            pa=torch.cat((torch.zeros_like(angle[:,:,:1]) if pq is None else pq,angle[:,:,:-1]),2)
            if policy!='bind_key':v=rotate(v,pa)
        elif policy.startswith('compose'):f=coord
        else:f=lift(coord,policy)
        wk=torch.cat((torch.zeros_like(f[:,:,:1]) if pk is None else pk,f[:,:,:-1]),2)
        valid=(wk.square().sum(-1,keepdim=True)>0).float()
        read,_,m=solve(wk,v,m,valid,beta=1.)
        rr=read(f)
        if policy.startswith('bind') and policy!='bind_key':rr=rotate(rr,-angle)
        if 'compose' in policy:
            source=v if policy.endswith('_local') else rr
            z=F.normalize(source[...,:A]+source[...,A:2*A],dim=-1) if K>=2*A else F.normalize(source[...,:A],dim=-1)
            z=F.normalize(coord+.5*z,dim=-1)
            r2=read(z if policy.startswith('compose') else lift(z,policy))
            rr=(rr+r2)*.5
        y=x+torch.sigmoid(self.g(h))*self.o(rr.transpose(1,2).reshape(B,T,D).to(x.dtype))
        return y+self.ff(y),(f[:,:,-1:],coord[:,:,-1:] if policy=='lift_temporal' else angle[:,:,-1:] if policy.startswith('bind') else None,m,(real[...,-1:,:],imag[...,-1:,:]))
class Superposed(Modulated):
    def __init__(self,width=64,mode='resonance_local',rank=4,window=128):
        super().__init__(width,'resonance_local' if mode in NEW else mode,rank,window)
        if mode in NEW:self.core.banks=nn.ModuleList(SuperBank(b,'lift_product' if mode=='lift_deep' else mode) if mode!='lift_deep' or i>=4 else b for i,b in enumerate(self.core.banks))
