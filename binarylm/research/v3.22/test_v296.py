import unittest,torch
from simulation296 import DevelopmentalLattice,Simulator,rollout_loss,state_loss
from symbiotic294_base import SymbioticLattice
from model import detach

torch.set_num_threads(1)
class Test296(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(296);self.b=torch.randint(0,2,(1,64))
 def test_parent(self):
  torch.manual_seed(296);a=SymbioticLattice(32,8);torch.manual_seed(296);b=DevelopmentalLattice(32,mode='base');torch.testing.assert_close(a(self.b)[0],b(self.b)[0],atol=0,rtol=0)
 def test_law(self):
  for mode in ('direct','branch','feedback'):
   m=DevelopmentalLattice(32,mode=mode);n,_,_,_,law=m(self.b);torch.testing.assert_close(law.exp().sum(-1),torch.ones_like(n[...,0]),atol=2e-6,rtol=0);torch.testing.assert_close(law.reshape(1,64,2,8).logsumexp(-1),n,atol=2e-6,rtol=0)
 def test_causal_split(self):
  for mode in ('direct','branch','feedback'):
   m=DevelopmentalLattice(32,mode=mode).eval();b=self.b.clone();b[:,27:]=1-b[:,27:];n,s,e,k,l=m(self.b);p,_,_,_,q=m(b);torch.testing.assert_close(l[:,:28],q[:,:28],atol=5e-5,rtol=5e-5);a,s,_,_,al=m(self.b[:,:24]);c,_,_,_,cl=m(self.b[:,24:],s);torch.testing.assert_close(l,torch.cat((al,cl),1),atol=5e-5,rtol=5e-5)
 def test_aux_gradient(self):
  m=DevelopmentalLattice(32,mode='branch');n,s,e,k,l=m(self.b);rollout_loss(l,n,self.b,4).backward();self.assertTrue(all(b.qkv.weight.grad is not None and torch.isfinite(b.qkv.weight.grad).all() and b.qkv.weight.grad.abs().sum()>0 for b in m.core.banks));self.assertGreater(m.sim.action.grad.abs().sum().item(),0)
 def test_state_prediction(self):
  m=DevelopmentalLattice(32,mode='state');n,s,e,k,l=m(self.b);v=m.future_state;self.assertEqual(v.shape,(1,64,8,97));loss=state_loss(v,k,self.b,4);loss.backward();self.assertTrue(torch.isfinite(loss));self.assertGreater(m.sim.decode.weight.grad.abs().sum().item(),0.)
 def test_full_width(self):
  m=DevelopmentalLattice(428,mode='feedback');b=self.b[:,:16];n,s,e,k,l=m(b);loss=-n.gather(-1,b[...,None]).mean()+rollout_loss(l,n,b,4);loss.backward();self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None));self.assertEqual(sum(p.numel() for p in m.core.parameters()),10029580)
if __name__=='__main__':unittest.main()
