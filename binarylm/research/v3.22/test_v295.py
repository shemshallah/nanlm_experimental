import unittest, torch
from constitute295 import ConstitutedLattice
from reciprocal294 import SymbioticLattice
from symbiotic293 import Fusion
from train294 import stats

torch.set_num_threads(1)
class Test295(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(295);self.b=torch.randint(0,2,(1,64))
 def test_parent_parity(self):
  m=SymbioticLattice(32);base=m(self.b)[0]
  for p in ('base','parallel','wideblock'):
   n=ConstitutedLattice(32,policy=p);n.load_state_dict(m.state_dict());torch.testing.assert_close(n(self.b)[0],base,atol=4e-6,rtol=4e-6)
 def test_causal_and_split(self):
  for p in ('local','fixed','dynamic','cross','shared','residual','residualreverse','wide','widebiased'):
   with self.subTest(policy=p):
    m=ConstitutedLattice(32,policy=p).eval();v=self.b.clone();v[:,29:]=1-v[:,29:];n,s,e,k=m(self.b);q,_,_,_=m(v);torch.testing.assert_close(n[:,:30],q[:,:30],atol=4e-5,rtol=4e-5);a,s,_,_=m(self.b[:,:24]);b,_,_,_=m(self.b[:,24:],s);torch.testing.assert_close(n,torch.cat((a,b),1),atol=4e-5,rtol=4e-5)
 def test_gradient(self):
  for p in ('dynamic','residual','wide'):
   m=ConstitutedLattice(32,policy=p);n,s,e,k=m(self.b);(-n.gather(-1,self.b[...,None]).mean()).backward();self.assertTrue(all(b.qkv.weight.grad is not None and torch.isfinite(b.qkv.weight.grad).all() and b.qkv.weight.grad.abs().sum()>0 for b in m.core.banks))
 def test_full_width_fusion(self):
  m=ConstitutedLattice(428,policy='wide');b=self.b[:,:16];n,s,e,k=m(b);p=Fusion('full',16).forward(n,b,stats(b.numpy(),'joint_literal'),k);(-p.gather(-1,b[...,None]).mean()-n.gather(-1,b[...,None]).mean()).backward();self.assertEqual(sum(t.numel() for t in m.parameters()),10029580);self.assertTrue(all(torch.isfinite(t.grad).all() for t in m.parameters() if t.grad is not None))
if __name__=='__main__':unittest.main()
