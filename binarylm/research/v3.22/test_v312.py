import unittest,torch
from superposition312 import Superposed,NEW,rotate,lift
from operators311 import Modulated
from model import detach
class TestSuperposed(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(312)
 def test_parent(self):
  a=Superposed(32);torch.manual_seed(312);b=Modulated(32);x=torch.randint(0,2,(1,32));torch.testing.assert_close(a(x)[0],b(x)[0],atol=0,rtol=0)
 def test_isometries(self):
  q=torch.nn.functional.normalize(torch.randn(2,4,5,8),dim=-1);a=torch.randn(2,4,5,1);torch.testing.assert_close(rotate(rotate(q,a),-a),q,atol=1e-6,rtol=1e-6);p=lift(q,'lift_duplicate');torch.testing.assert_close(p@p.transpose(-1,-2),q@q.transpose(-1,-2),atol=1e-6,rtol=1e-6)
 def test_control(self):
  x=torch.randint(0,2,(1,32));torch.manual_seed(312);a=Superposed(32);y=a(x)[0]
  for mode in ('lift_duplicate','lift_signed','bind_fixed'):
   torch.manual_seed(312);b=Superposed(32,mode);torch.testing.assert_close(y,b(x)[0],atol=2e-6,rtol=2e-6)
 def test_modes(self):
  x=torch.randint(0,2,(2,48));alt=x.clone();alt[:,19:]^=1
  for mode in NEW:
   with self.subTest(mode=mode):
    m=Superposed(32,mode);y,*_=m(x);z,*_=m(alt);torch.testing.assert_close(y[:,:20],z[:,:20],atol=5e-5,rtol=5e-5);s=None;out=[]
    for v in x.split(8,1):p,s,*_=m(v,detach(s));out.append(p)
    torch.testing.assert_close(y,torch.cat(out,1),atol=5e-5,rtol=5e-5);(-y.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
