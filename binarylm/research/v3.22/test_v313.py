import unittest,torch
from discovery313 import Discovered,NEW
from superposition312 import Superposed
from model import detach
class TestDiscovery(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(313)
 def test_exact_controls(self):
  x=torch.randint(0,2,(2,32));torch.manual_seed(313);a=Discovered(32);y=a(x)[0]
  for mode in ('discover_single','discover_duplicate'):
   torch.manual_seed(313);b=Discovered(32,mode);torch.testing.assert_close(y,b(x)[0],atol=3e-6,rtol=3e-6)
 def test_half_control(self):
  x=torch.randint(0,2,(2,32));torch.manual_seed(313);a=Discovered(32,"discover_half");torch.manual_seed(313);b=Discovered(32,"discover_uniform");torch.testing.assert_close(a(x)[0],b(x)[0],atol=3e-6,rtol=3e-6)
 def test_default(self):
  x=torch.randint(0,2,(1,32));torch.manual_seed(313);a=Discovered(32);torch.manual_seed(313);b=Superposed(32);torch.testing.assert_close(a(x)[0],b(x)[0],atol=0,rtol=0)
 def test_modes(self):
  x=torch.randint(0,2,(2,32));alt=x.clone();alt[:,13:]^=1
  for mode in NEW:
   with self.subTest(mode=mode):
    m=Discovered(32,mode);y,*_=m(x);z,*_=m(alt);torch.testing.assert_close(y[:,:14],z[:,:14],atol=5e-5,rtol=5e-5);s=None;out=[]
    for v in x.split(8,1):p,s,*_=m(v,detach(s));out.append(p)
    torch.testing.assert_close(y,torch.cat(out,1),atol=5e-5,rtol=5e-5);(-y.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
