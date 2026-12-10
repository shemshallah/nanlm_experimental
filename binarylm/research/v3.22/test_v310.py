import unittest,torch
from coupled310 import affine_scan,transition,NEW
from hybrid310 import Unified as Interacting,HYBRID
from resonance309 import Resonant
from model import detach
class TestCoupling(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(310)
 def test_scan(self):
  a=(torch.randn(2,4,13,4,4,dtype=torch.double)*.2).requires_grad_();b=torch.randn(2,4,13,4,5,dtype=torch.double,requires_grad=True);p=torch.randn(2,4,4,5,dtype=torch.double);z=affine_scan(a,b,p);xs=[]
  for t in range(13):p=a[:,:,t]@p+b[:,:,t];xs.append(p)
  ref=torch.stack(xs,2);torch.testing.assert_close(z,ref);g=torch.autograd.grad(z.square().sum(),(a,b),retain_graph=True);r=torch.autograd.grad(ref.square().sum(),(a,b));[torch.testing.assert_close(x,y) for x,y in zip(g,r)]
 def test_contraction(self):
  r=torch.rand(4,2)*.98;a=torch.randn(4,2);theta=torch.randn(2,4,7);sv=torch.linalg.svdvals(transition(r,a,theta));torch.testing.assert_close(sv[...,0],r.max(-1).values[None,:,None].expand(2,4,7))
 def test_zero(self):
  x=torch.randint(0,2,(2,64));torch.manual_seed(310);a=Interacting(32,'couple_zero');torch.manual_seed(310);b=Resonant(32,'resonance_local');torch.testing.assert_close(a(x)[0],b(x)[0],atol=4e-5,rtol=4e-5)
 def test_modes(self):
  x=torch.randint(0,2,(2,64));alt=x.clone();alt[:,29:]^=1
  for mode in (*NEW,*HYBRID):
   with self.subTest(mode=mode):
    m=Interacting(32,mode);y,*_=m(x);z,*_=m(alt);torch.testing.assert_close(y[:,:30],z[:,:30],atol=4e-5,rtol=4e-5);s=None;out=[]
    for v in x.split(8,1):p,s,*_=m(v,detach(s));out.append(p)
    torch.testing.assert_close(y,torch.cat(out,1),atol=5e-5,rtol=5e-5);(-y.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
 def test_default(self):
  a=Interacting(32);torch.manual_seed(310);b=Resonant(32,'resonance_local');x=torch.randint(0,2,(1,32));torch.testing.assert_close(a(x)[0],b(x)[0],atol=0,rtol=0)
