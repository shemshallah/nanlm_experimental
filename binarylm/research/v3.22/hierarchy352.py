"""v3.52: learned hierarchical temporal abstraction on raw-bit streams."""
import torch
from torch import nn
from torch.nn import functional as F
from nangenesis341 import NaNGenesis
from backend342 import configure

def affine_scan(a,u,initial):
    # Inclusive diagonal affine recurrence, associative doubling.
    p=a;q=u;d=1
    while d<a.shape[1]:
        q=torch.cat((q[:,:d],q[:,d:]+p[:,d:]*q[:,:-d]),1)
        p=torch.cat((p[:,:d],p[:,d:]*p[:,:-d]),1)
        d*=2
    return q+p*initial[:,None]

def operator_check():
    rng=torch.Generator().manual_seed(35201)
    a=torch.rand(2,79,13,generator=rng,dtype=torch.float64)*.99
    u=torch.randn(2,79,13,generator=rng,dtype=torch.float64)
    s=torch.randn(2,13,generator=rng,dtype=torch.float64)
    p=affine_scan(a,u,s)
    h=s;seq=[]
    for t in range(a.shape[1]):
        h=a[:,t]*h+u[:,t];seq.append(h)
    assert (torch.stack(seq,1)-p).abs().max()<1e-12
    for cut in (1,8,31,64,78):
        left=affine_scan(a[:,:cut],u[:,:cut],s)
        right=affine_scan(a[:,cut:],u[:,cut:],left[:,-1])
        assert (p-torch.cat((left,right),1)).abs().max()<1e-12
    aa=a.clone().requires_grad_();uu=u.clone().requires_grad_()
    affine_scan(aa,uu,s).square().mean().backward()
    assert aa.grad.isfinite().all() and uu.grad.isfinite().all()
    return True

class TemporalField(nn.Module):
    width=128
    def __init__(self,scale,mode):
        super().__init__()
        assert mode in ("local","hierarchical")
        self.mode=mode
        self.trunk=configure(NaNGenesis(scale),"cached")
        self.trunk.requires_grad_(False);self.trunk.eval()
        K=12*self.trunk.rank+2;D=self.width
        self.fast=nn.Linear(K+3,2*D)
        self.slow=nn.Linear(K+3+D,2*D)
        self.fast_clock=nn.Parameter(torch.linspace(-1.5,1.5,D))
        self.slow_clock=nn.Parameter(torch.linspace(-1.5,1.5,D))
        self.decoder=nn.Sequential(nn.Linear(K+2*D,2*D),nn.GELU(),
                                   nn.Linear(2*D,D),nn.GELU(),nn.Linear(D,1))
        nn.init.zeros_(self.decoder[-1].weight);nn.init.zeros_(self.decoder[-1].bias)
        self.last_base=None;self.last_support=None;self.last_routes=None;self.last_clocks=None
        self.disabled=False;self.slow_disabled=False;self.fast_disabled=False
    def train(self,mode=True):
        super().train(mode);self.trunk.eval();return self
    def forward(self,x,s=None):
        base,fast0,slow0=(None,)*3 if s is None else s
        with torch.no_grad():n,base,e,k,ob=self.trunk(x,base)
        self.last_base=n
        z=(n[...,1]-n[...,0]).detach();p=n[...,1].exp()
        f=torch.cat((k.float(),z.clamp(-8,8)[...,None]/8.),-1)
        obs=torch.cat((f,(2*x.float()-1)[...,None],(x-p)[...,None],
              -n.gather(-1,x[...,None]).clamp_min(-12.)/12.),-1)
        B,T=x.shape;D=self.width
        if fast0 is None:fast0=f.new_zeros(B,D);slow0=f.new_zeros(B,D)
        fc,fg=self.fast(obs).chunk(2,-1)
        tau_fast=2.+62.*(self.fast_clock+fg).sigmoid()
        af=torch.exp(-1./tau_fast);uf=(1.-af)*fc.tanh()
        hf=uf if self.mode=="local" else affine_scan(af,uf,fast0)
        sc,sg=self.slow(torch.cat((obs,hf),-1)).chunk(2,-1)
        tau_slow=16.+2032.*(self.slow_clock+sg).sigmoid()
        a_s=torch.exp(-1./tau_slow);us=(1.-a_s)*sc.tanh()
        hs=us if self.mode=="local" else affine_scan(a_s,us,slow0)
        # Strictly previous state; actual bit t is used only for writes.
        prior_f=torch.cat((fast0[:,None],hf[:,:-1]),1)
        prior_s=torch.cat((slow0[:,None],hs[:,:-1]),1)
        if self.fast_disabled:prior_f=prior_f*0
        if self.slow_disabled:prior_s=prior_s*0
        prior_f=F.layer_norm(prior_f,(D,),eps=1e-8)
        prior_s=F.layer_norm(prior_s,(D,),eps=1e-8)
        correction=4.*torch.tanh(self.decoder(torch.cat((f,prior_f,prior_s),-1)).squeeze(-1)/4.)
        lp=torch.stack((F.logsigmoid(-z-correction),F.logsigmoid(z+correction)),-1)
        self.last_support=torch.stack((prior_f.detach().square().mean().sqrt(),prior_s.detach().square().mean().sqrt()))
        self.last_routes=torch.stack((tau_fast.detach().mean(),tau_slow.detach().mean()))
        self.last_clocks=(tau_fast.detach().amin().item(),tau_fast.detach().amax().item(),tau_slow.detach().amin().item(),tau_slow.detach().amax().item())
        return (n if self.disabled else lp),(base,hf[:,-1].clone(),hs[:,-1].clone())
