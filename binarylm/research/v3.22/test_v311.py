import unittest,torch
from operators311 import Modulated,NEW
from hybrid310 import Unified
from model import detach
class TestOperators(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(311)
 def test_parent(self):
  a=Modulated(32);torch.manual_seed(311);b=Unified(32,'resonance_local');x=torch.randint(0,2,(1,32));torch.testing.assert_close(a(x)[0],b(x)[0],atol=0,rtol=0)
 def test_zero(self):
  a=Modulated(32,'op_zero');torch.manual_seed(311);b=Unified(32,'resonance_local');x=torch.randint(0,2,(1,32));torch.testing.assert_close(a(x)[0],b(x)[0],atol=0,rtol=0)
 def test_modes(self):
  x=torch.randint(0,2,(2,64));alt=x.clone();alt[:,29:]^=1
  for mode in NEW:
   with self.subTest(mode=mode):
    m=Modulated(32,mode);y,*_=m(x);z,*_=m(alt);torch.testing.assert_close(y[:,:30],z[:,:30],atol=5e-5,rtol=5e-5);s=None;out=[]
    for v in x.split(8,1):p,s,*_=m(v,detach(s));out.append(p)
    torch.testing.assert_close(y,torch.cat(out,1),atol=5e-5,rtol=5e-5);(-y.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
 def test_learned_identity(self):
  a=Modulated(32,'op_learned');torch.manual_seed(311);b=Unified(32,'resonance_local');x=torch.randint(0,2,(1,32));torch.testing.assert_close(a(x)[0],b(x)[0],atol=0,rtol=0)
