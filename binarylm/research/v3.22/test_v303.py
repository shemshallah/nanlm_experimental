import unittest, torch
from rank303 import ElasticRank, RankBank, MODES, sparsemax
from model import Bank
from symbiotic293 import Fusion
from relative_context298 import context_stats

torch.set_num_threads(1)
class TestRank(unittest.TestCase):
 def test_sparsemax(self):
  x=torch.tensor([[1.,0.,-5.,-5.],[0.,0.,0.,0.]],requires_grad=True);y=sparsemax(x);torch.testing.assert_close(y.sum(-1),torch.ones(2));self.assertEqual(y[0,2].item(),0);y.square().sum().backward();self.assertTrue(x.grad.isfinite().all())
 def test_parent_initial_parity(self):
  torch.manual_seed(7);a=ElasticRank(32,'base');torch.manual_seed(7);b=ElasticRank(32,'learned');x=torch.randint(0,2,(2,64));torch.testing.assert_close(a(x)[0],b(x)[0],atol=3e-6,rtol=3e-6)
 def test_collapsed_parity(self):
  torch.manual_seed(7);a=ElasticRank(64,'tied_half');torch.manual_seed(7);b=ElasticRank(64,'collapsed_half');x=torch.randint(0,2,(2,64));torch.testing.assert_close(a(x)[0],b(x)[0],atol=3e-6,rtol=3e-6)
  self.assertLess(sum(p.numel() for p in b.parameters()),sum(p.numel() for p in a.parameters()))
 def test_causal_split(self):
  x=torch.randint(0,2,(2,64));q=x.clone();q[:,27:]^=1
  for mode in MODES:
   m=ElasticRank(32,mode);n,s,e,k=m(x);v,*_=m(q);a,t,*_=m(x[:,:24]);b,*_=m(x[:,24:],t)
   torch.testing.assert_close(n[:,:28],v[:,:28],atol=5e-5,rtol=5e-5);torch.testing.assert_close(n,torch.cat((a,b),1),atol=5e-5,rtol=5e-5)
   torch.testing.assert_close(n.logsumexp(-1),torch.zeros_like(n[...,0]),atol=2e-6,rtol=0)
 def test_sequential_bank(self):
  x=torch.randn(2,24,32)
  for mode in ('novelty','sparse','history'):
   m=RankBank(32,mode);y,s=m(x,None);t=None;zs=[]
   for v in x.split(1,dim=1):z,t=m(v,t);zs.append(z)
   torch.testing.assert_close(y,torch.cat(zs,1),atol=4e-6,rtol=4e-6);torch.testing.assert_close(s[2],t[2],atol=4e-6,rtol=4e-6)
 def test_gradients(self):
  x=torch.randint(0,2,(1,32));c=context_stats(x.numpy())
  for mode in ('learned','sparse','novelty','history','collapsed_half','tied_half'):
   m=ElasticRank(64,mode);n,s,e,k=m(x);lp=Fusion('full',16).forward(n,x,c,k);(-lp.gather(-1,x[...,None]).mean()).backward()
   self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()));
   if mode not in ('collapsed_half','tied_half'):self.assertTrue(all(b.selector.weight.grad.abs().sum()>0 for b in m.core.banks))
if __name__=='__main__':unittest.main()
