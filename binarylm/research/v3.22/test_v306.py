import unittest,torch
import torch.nn.functional as F
from algebra306 import Algebra,NEW,solve
from holo304 import Holographic
from model import detach
class TestAlgebra(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(6)
 def test_exact(self):
  a=Algebra(32,'collapsed_half');torch.manual_seed(6);b=Holographic(32,'collapsed_half');x=torch.randint(0,2,(1,64));torch.testing.assert_close(a(x)[0],b(x)[0],atol=0,rtol=0)
 def test_solver(self):
  k=torch.randn(2,4,23,7);v=torch.randn(2,4,23,11);q=F.normalize(torch.randn_like(k),dim=-1);z=F.normalize(torch.randn_like(v),dim=-1);m=torch.randn(2,4,7,11);valid=torch.ones(2,1,23,1);valid[:,:,0]=0
  r,rev,end=solve(k,v,m,valid);k=F.normalize(k,dim=-1)*valid;rs=[];vs=[]
  for t in range(23):
   m=m*k.new_tensor([.90,.99,.999,.9999])[None,:,None,None];a=k[:,:,t:t+1];err=.5*(v[:,:,t:t+1]-a@m)*valid[:,:,t:t+1];m=m+a.transpose(-1,-2)@err;rs.append(q[:,:,t:t+1]@m);vs.append(z[:,:,t:t+1]@m.transpose(-1,-2))
  for a,b in [(r(q),torch.cat(rs,2)),(rev(z),torch.cat(vs,2)),(end,m)]:torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
 def test_modes(self):
  x=torch.randint(0,2,(2,64));v=x.clone();v[:,25:]^=1
  for mode in NEW:
   with self.subTest(mode=mode):
    m=Algebra(32,mode);y,s,e,k=m(x);p,*_=m(v);a,t,*_=m(x[:,:24]);b,*_=m(x[:,24:],detach(t));torch.testing.assert_close(y[:,:26],p[:,:26],atol=3e-5,rtol=3e-5);torch.testing.assert_close(y,torch.cat((a,b),1),atol=3e-5,rtol=3e-5);torch.testing.assert_close(y.logsumexp(-1),torch.zeros_like(y[...,0]),atol=2e-6,rtol=0);(-y.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
 def test_no_read(self):
  torch.manual_seed(1);a=Algebra(32,'collapsed_half');torch.manual_seed(1);b=Algebra(32,'reverse_noread');x=torch.randint(0,2,(1,64));torch.testing.assert_close(a(x)[0],b(x)[0],atol=3e-6,rtol=3e-6)
 def test_short_chunks(self):
  x=torch.randint(0,2,(2,64));m=Algebra(32,'key_lag16');y,*_=m(x);s=None;out=[]
  for b in x.split(8,1):
   a,s,*_=m(b,s);out.append(a)
  torch.testing.assert_close(y,torch.cat(out,1),atol=3e-5,rtol=3e-5)
