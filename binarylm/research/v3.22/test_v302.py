import unittest,torch
from elastic302 import Elastic, RectBank, MODES
from shared_phase299 import SharedPhaseLattice
from model import Bank
from symbiotic293 import Fusion
from relative_context298 import context_stats

torch.set_num_threads(1)
class TestElastic(unittest.TestCase):
 def test_base_exact(self):
  torch.manual_seed(4);a=SharedPhaseLattice(32,'phase1');torch.manual_seed(4);b=Elastic(32,'base')
  for (ka,va),(kb,vb) in zip(a.state_dict().items(),b.state_dict().items()):
   self.assertEqual(ka,kb);torch.testing.assert_close(va,vb,atol=0,rtol=0)
  x=torch.randint(0,2,(2,64));torch.testing.assert_close(a(x)[0],b(x)[0],atol=0,rtol=0)
 def test_square_solver(self):
  torch.manual_seed(9);a=Bank(32);b=RectBank(32,32);b.load_state_dict(a.state_dict());x=torch.randn(2,24,32)
  y,s=a(x,None,'corrective');z,t=b(x,None,'corrective');torch.testing.assert_close(y,z,atol=2e-6,rtol=2e-6)
  for u,v in zip(s[:3],t[:3]):torch.testing.assert_close(u,v,atol=2e-6,rtol=2e-6)
 def test_stream_and_causality(self):
  x=torch.randint(0,2,(2,64));q=x.clone();q[:,27:]^=1
  for mode in MODES:
   m=Elastic(32,mode);n,s,e,k=m(x);v,*_=m(q);a,t,*_=m(x[:,:24]);b,*_=m(x[:,24:],t)
   torch.testing.assert_close(n[:,:28],v[:,:28],atol=5e-5,rtol=5e-5)
   torch.testing.assert_close(n,torch.cat((a,b),1),atol=5e-5,rtol=5e-5)
   torch.testing.assert_close(n.logsumexp(-1),torch.zeros_like(n[...,0]),atol=2e-6,rtol=0)
 def test_fusion_gradients(self):
  x=torch.randint(0,2,(1,32));c=context_stats(x.numpy())
  for mode in ('deep_rect','rect_budget_half'):
   m=Elastic(128,mode);n,s,e,k=m(x);lp=Fusion('full',16).forward(n,x,c,k)
   (-lp.gather(-1,x[...,None]).mean()-n.gather(-1,x[...,None]).mean()).backward()
   self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
 def test_rectangular_sequential(self):
  m=RectBank(32,16);x=torch.randn(2,20,32);y,s=m(x,None);h=None;z=[]
  for v in x.split(1,dim=1):
   u,h=m(v,h);z.append(u)
  torch.testing.assert_close(y,torch.cat(z,1),atol=2e-6,rtol=2e-6)
  for u,v in zip(s[:3],h[:3]):torch.testing.assert_close(u,v,atol=2e-6,rtol=2e-6)
if __name__=='__main__':unittest.main()
