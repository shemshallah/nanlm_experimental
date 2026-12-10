import unittest, torch
from relative_context298 import context_stats
from invariant298 import InvariantLattice, relative, POLICIES
from symbiotic293 import SymbioticLattice,Fusion
from train295 import stats

torch.set_num_threads(1)
class Test298(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(298); self.b=torch.randint(0,2,(2,64));self.tail=torch.randint(0,2,(2,8))
 def test_invertibility_and_complement(self):
  for d in (1,5,8):
   z,prior=relative(self.b,self.tail,d); self.assertTrue(torch.equal(z^prior,self.b));v,_=relative(1-self.b,1-self.tail,d);self.assertTrue(torch.equal(z,v));out=self.tail.clone()
   for t in range(64):out=torch.cat((out,(z[:,t:t+1]^out[:,-d:-d+1 if d>1 else None])),1)
   self.assertTrue(torch.equal(out[:,8:],self.b))
 def test_parent_and_duplicate(self):
  torch.manual_seed(1);p=SymbioticLattice(32,4);torch.manual_seed(1);m=InvariantLattice(32,'base');torch.manual_seed(1);d=InvariantLattice(32,'duplicate');a=p(self.b)[0];torch.testing.assert_close(a,m(self.b)[0],atol=0,rtol=0);torch.testing.assert_close(a,d(self.b)[0],atol=2e-5,rtol=2e-5)
 def test_all_policies_causality_and_split(self):
  for policy in POLICIES:
   with self.subTest(policy=policy):
    m=InvariantLattice(32,policy).eval();q=self.b.clone();q[:,29:]^=1
    with torch.no_grad():
     n,s,e,k=m(self.b);v,_,_,kk=m(q);a,s,_,_=m(self.b[:,:24]);b,_,_,_=m(self.b[:,24:],s)
    torch.testing.assert_close(n.logsumexp(-1),torch.zeros_like(n[...,0]),atol=2e-6,rtol=0);torch.testing.assert_close(n[:,:30],v[:,:30],atol=5e-5,rtol=5e-5);torch.testing.assert_close(k[:,:30],kk[:,:30],atol=5e-5,rtol=5e-5);torch.testing.assert_close(n,torch.cat((a,b),1),atol=5e-5,rtol=5e-5)
 def test_exact_transport(self):
  m=InvariantLattice(32,'relative1');z,sign=relative(self.b,torch.zeros_like(self.tail),1);a=m.shared(z)[0];b=m(self.b)[0];torch.testing.assert_close(a.gather(-1,torch.arange(2)[None,None,:]^sign[...,None]),b,atol=2e-6,rtol=0)
 def test_full_width_backward(self):
  m=InvariantLattice(428,'relative1');b=self.b[:1,:32];n,s,e,k=m(b);p=Fusion('full',16).forward(n,b,stats(b.numpy(),'joint_literal'),k);loss=-p.gather(-1,b[...,None]).mean()-n.gather(-1,b[...,None]).mean();loss.backward();self.assertEqual(sum(t.numel() for t in m.parameters()),10029580);self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0 for v in [bank.qkv.weight for bank in m.shared.core.banks]))
 def test_context_transport(self):
  b=self.b.numpy();q=b.copy();q[:,29:]^=1
  for mode in ('literal','relative','joint'):
   a=context_stats(b,mode);v=context_stats(q,mode);torch.testing.assert_close(a[:,:30],v[:,:30],atol=0,rtol=0)
  self.assertEqual(context_stats(b,'joint').shape[-2],2*context_stats(b,'literal').shape[-2])
if __name__=='__main__':unittest.main()
