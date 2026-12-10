import unittest,torch
from shared_phase299 import SharedPhaseLattice,MODES
from relational299 import RelationalLattice
from symbiotic293 import Fusion
from train295 import stats
from model import detach

torch.set_num_threads(1)
def size(s):
 if torch.is_tensor(s):return s.numel()*s.element_size()
 if isinstance(s,(tuple,list)):return sum(map(size,s))
 return 0
class TestShared299(unittest.TestCase):
 def setUp(self):torch.manual_seed(320);self.b=torch.randint(0,2,(2,64))
 def test_exact_parent(self):
  torch.manual_seed(321);p=RelationalLattice(32,'relative1');torch.manual_seed(321);m=SharedPhaseLattice(32,'phase8');s=t=None
  for b in (self.b,self.b.flip(1)):
   a,s,e,k=p(b,s);c,t,f,j=m(b,t)
   for x,y in ((a,c),(e[0],f[0]),(e[1],f[1]),(k,j)):torch.testing.assert_close(x,y,atol=0,rtol=0)
 def test_all_modes(self):
  for mode in MODES:
   m=SharedPhaseLattice(32,mode).eval();q=self.b.clone();q[:,29:]^=1
   with torch.no_grad():
    n,s,e,k=m(self.b);v,_,_,kk=m(q);a,s,_,_=m(self.b[:,:24]);b,_,_,_=m(self.b[:,24:],s)
   torch.testing.assert_close(n.logsumexp(-1),torch.zeros_like(n[...,0]),atol=2e-6,rtol=0);torch.testing.assert_close(n[:,:30],v[:,:30],atol=5e-5,rtol=5e-5);torch.testing.assert_close(k[:,:30],kk[:,:30],atol=5e-5,rtol=5e-5);torch.testing.assert_close(n,torch.cat((a,b),1),atol=5e-5,rtol=5e-5)
 def test_full_width(self):
  sizes={}
  for mode in MODES:
   m=SharedPhaseLattice(428,mode);b=self.b[:1,:32];n,s,e,k=m(b);p=Fusion('full',16).forward(n,b,stats(b.numpy(),'joint_literal'),k);(-p.gather(-1,b[...,None]).mean()-n.gather(-1,b[...,None]).mean()).backward();self.assertEqual(sum(t.numel() for t in m.parameters()),10029580);self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0 for v in [bank.qkv.weight for bank in m.core.banks]));sizes[mode]=size(s)
  print('Persistent state bytes',sizes,flush=True);self.assertLess(sizes['phase1'],sizes['phase2']);self.assertLess(sizes['phase2'],sizes['phase4']);self.assertLess(sizes['phase4'],sizes['phase8'])
if __name__=='__main__':unittest.main()
