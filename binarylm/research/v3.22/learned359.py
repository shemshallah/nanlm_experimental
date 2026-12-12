"""v3.59: learn a predictive error geometry, on the consolidated field.

The local control and associative arm share every trainable parameter.
Only the latter reads an acquired, signed, strictly previous residual
field. Learned feature maps are trained by next-bit loss, not by raw
Hamming similarity or prescribed equivalence labels.
"""
import torch
from torch import nn
import torch.nn.functional as F
from consolidated353 import ConsolidatedField,operator_check as parent_check
from backend342 import constants
from symbiotic349 import odds

def residual_field(q,v,m=None,trusted=True,beta=.5):
    B,H,T,D=q.shape
    assert H==4 and v.shape==(B,H,T,1)
    if m is None:m=q.new_zeros(B,H,D,1)
    if not trusted:
        # Hypothetical queries may read but never age or modify evidence.
        return q@m,m
    p,w,_,eye,tail=constants(q.device,q.dtype,T)
    gram=q@q.transpose(-1,-2)
    prior_mask=w*torch.ones(T,T,device=q.device,dtype=q.dtype).tril(-1)
    L=eye+beta*(gram*w).tril(-1)
    err=torch.linalg.solve_triangular(L,beta*(v-(q@m)*p[...,None]),
                                      upper=False,unitriangular=True)
    prior=(gram*prior_mask)@err+(q@m)*p[...,None]
    new=m*p[:,:,-1,None,None]+q.transpose(-1,-2)@(err*tail[...,None])
    return prior,new

def operator_check():
    assert parent_check()
    g=torch.Generator().manual_seed(35901)
    q=F.normalize(torch.randn(2,4,37,11,generator=g,dtype=torch.float64),dim=-1)
    v=torch.randn(2,4,37,1,generator=g,dtype=torch.float64)
    m=torch.randn(2,4,11,1,generator=g,dtype=torch.float64)*.2
    r,s=residual_field(q,v,m)
    h=m;ref=[];d=q.new_tensor([.9,.99,.999,.9999])[None,:,None,None]
    for t in range(q.shape[2]):
        key=q[:,:,t:t+1];h=h*d
        p=key@h;ref.append(p)
        h=h+.5*key.transpose(-1,-2)@(v[:,:,t:t+1]-p)
    assert (r-torch.cat(ref,2)).abs().max()<1e-12
    assert (s-h).abs().max()<1e-12
    a,h=residual_field(q[:,:,:13],v[:,:,:13],m)
    b,h=residual_field(q[:,:,13:],v[:,:,13:],h)
    assert (r-torch.cat((a,b),2)).abs().max()<1e-12 and (s-h).abs().max()<1e-12
    vv=v.clone();vv[:,:,17:]+=1
    rr,_=residual_field(q,vv,m)
    assert (r[:,:,:18]-rr[:,:,:18]).abs().max()<1e-12
    a,h=residual_field(q,v,s,False)
    assert torch.equal(h,s) and torch.equal(a,q@s)
    qq=q.clone().requires_grad_()
    rr,_=residual_field(qq,v,m);rr.square().mean().backward()
    assert qq.grad.isfinite().all() and qq.grad.abs().sum()>0
    print("SIGNED_GEOMETRY_PREFLIGHT_PASS",flush=True)
    return True

class LearnedGeometry(nn.Module):
    def __init__(self,scale,mode):
        super().__init__();assert mode in ("local","associative")
        self.mode=mode;self.parent=ConsolidatedField(scale)
        self.parent.requires_grad_(False)
        self.parent.mode="protected_composed"
        self.parent.eval()
        D=32;K=12*self.parent.residual.trunk.rank+1+4
        self.coordinates=nn.Sequential(nn.Linear(K,128),nn.GELU(),nn.Linear(128,4*D))
        self.prototype=nn.Parameter(torch.randn(4,D)*.05)
        self.router=nn.Linear(K,4)
        nn.init.zeros_(self.router.weight);nn.init.zeros_(self.router.bias)
        self.gain=nn.Parameter(torch.tensor(0.))
        self.generated=False;self.disabled=False;self.no_association=False
        self.last_base=None;self.last_routes=None;self.last_support=None
    def train(self,mode=True):
        super().train(mode);self.parent.eval();return self
    def forward(self,x,s=None):
        base,mem=(None,None) if s is None else s
        captured=[]
        handle=self.parent.residual.trunk.register_forward_hook(lambda m,a,o:captured.append(o[3]))
        self.parent.generated=self.generated
        try:
            with torch.no_grad():p,base=self.parent(x,base)
        finally:handle.remove()
        assert len(captured)==1
        self.last_base=p
        z=odds(p);laws=self.parent.last_laws
        f=torch.cat((captured[0].float(),torch.stack((z,odds(laws["native"]),odds(laws["protected_trajectory"]),
                     odds(laws["protected_context"])),-1).clamp(-8,8)/8.),-1)
        B,T=x.shape
        q=F.normalize(self.coordinates(f).reshape(B,T,4,32).transpose(1,2),dim=-1)
        # Residual target refers to the actual parent forecast made before x.
        v=(x.float()-p[...,1].exp())[:,None,:,None].expand(-1,4,-1,-1)
        r,new=residual_field(q,v,mem,not self.generated)
        local=(q*self.prototype[None,:,None]).sum(-1)
        a=r.squeeze(-1)
        use=self.mode=="associative" and not self.no_association
        candidate=local+(a if use else 0.)
        w=self.router(f).softmax(-1)
        correction=4.*self.gain.tanh()*(w*candidate.transpose(1,2)).sum(-1).tanh()
        out=torch.stack((F.logsigmoid(-z-correction),F.logsigmoid(z+correction)),-1)
        self.last_routes=w.detach().mean((0,1))
        self.last_support=a.detach().square().mean((0,2)).sqrt()
        return (p if self.disabled else out),(base,new)
