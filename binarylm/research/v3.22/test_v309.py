import unittest, torch
from resonance309 import Resonant,NEW,scan
from compress308 import Compressed
from model import detach
class TestResonance(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(309)
 def test_scan(self):
  u=torch.randn(2,4,2,19,6,dtype=torch.double,requires_grad=True);r=torch.rand(4,2,dtype=torch.double,requires_grad=True)*.98;a=torch.randn(4,2,dtype=torch.double,requires_grad=True);p=torch.randn(2,4,2,1,6,dtype=torch.double);q=torch.randn_like(p);x,y=scan(u,(p,q),r,a);xs=[];ys=[];rr=r[None,:,:,None,None];aa=a[None,:,:,None,None];c=rr*aa.cos();s=rr*aa.sin()
  for t in range(u.shape[-2]):
   p,q=c*p-s*q+(1-rr)*u[...,t:t+1,:],s*p+c*q;xs.append(p);ys.append(q)
  xx,yy=torch.cat(xs,-2),torch.cat(ys,-2);torch.testing.assert_close(x,xx);torch.testing.assert_close(y,yy)
  g=torch.autograd.grad((x.square()+y.square()).sum(),(u,r,a),retain_graph=True);gg=torch.autograd.grad((xx.square()+yy.square()).sum(),(u,r,a));[torch.testing.assert_close(i,j) for i,j in zip(g,gg)]
 def test_modes(self):
  x=torch.randint(0,2,(2,64));z=x.clone();z[:,27:]^=1
  for mode in NEW:
   with self.subTest(mode=mode):
    m=Resonant(32,mode);y,*_=m(x);p,*_=m(z);torch.testing.assert_close(y[:,:28],p[:,:28],atol=4e-5,rtol=4e-5);s=None;out=[]
    for a in x.split(8,1):b,s,*_=m(a,detach(s));out.append(b)
    torch.testing.assert_close(y,torch.cat(out,1),atol=4e-5,rtol=4e-5);(-y.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
 def test_parent(self):
  a=Resonant(32);torch.manual_seed(309);b=Compressed(32,'filter_uniform_fast');x=torch.randint(0,2,(2,64));torch.testing.assert_close(a(x)[0],b(x)[0],atol=0,rtol=0)
