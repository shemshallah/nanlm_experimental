import unittest,torch
from prototype299 import PrototypeLattice,MODES,maps
from relational299 import RelationalLattice
from symbiotic293 import Fusion
from train295 import stats

torch.set_num_threads(1)
class TestPrototype299(unittest.TestCase):
 def setUp(self):torch.manual_seed(310);self.b=torch.randint(0,2,(1,64))
 def test_base_and_zero_gate(self):
  torch.manual_seed(311);p=RelationalLattice(32,'relative1');a=p(self.b)[0]
  for mode in ('proto_base','proto_learned'):
   torch.manual_seed(311);m=PrototypeLattice(32,mode);b=m(self.b)[0];torch.testing.assert_close(a,b,atol=0,rtol=0)
 def test_modes(self):
  for mode in MODES:
   m=PrototypeLattice(32,mode).eval();q=self.b.clone();q[:,29:]^=1
   with torch.no_grad():
    n,_,_,k=m(self.b);v,_,_,kk=m(q);a,s,_,_=m(self.b[:,:24]);b,_,_,_=m(self.b[:,24:],s)
   torch.testing.assert_close(n.logsumexp(-1),torch.zeros_like(n[...,0]),atol=2e-6,rtol=0);torch.testing.assert_close(n[:,:30],v[:,:30],atol=5e-5,rtol=5e-5);torch.testing.assert_close(k[:,:30],kk[:,:30],atol=5e-5,rtol=5e-5);torch.testing.assert_close(n,torch.cat((a,b),1),atol=5e-5,rtol=5e-5)
 def test_mapping(self):
  x=torch.arange(256)
  for a,b,c in zip(maps(x),maps(x,True),maps(x^255)):
   self.assertTrue(torch.equal(a,c));self.assertTrue(torch.equal(a.bincount(minlength=256),b.bincount(minlength=256)))
 def test_full_width_grad(self):
  m=PrototypeLattice(428,'proto_learned');b=self.b[:,:32];n,s,e,k=m(b);p=Fusion('full',16).forward(n,b,stats(b.numpy(),'joint_literal'),k);(-p.gather(-1,b[...,None]).mean()-n.gather(-1,b[...,None]).mean()).backward();self.assertEqual(sum(t.numel() for t in m.parameters()),10029581);self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0 for v in [bank.qkv.weight for bank in m.shared.core.banks]+[m.shared.core.relation_gate]))
if __name__=='__main__':unittest.main()
