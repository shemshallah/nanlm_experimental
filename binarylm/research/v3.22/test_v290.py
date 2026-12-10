import unittest,math
import numpy as np
import torch
from morphology import Grammar,Suffix,CTW,Context
from train_morph import depthmix,MorphModel
from multiscale_bits import MultiLattice

torch.set_num_threads(1)
class TestMorph(unittest.TestCase):
 def test_recursive_birth_and_split(self):
  x=np.tile([1,0,1,1,0,0,1],350);a=Grammar();p,i,w=a.run(x);b=Grammar();q,j,v=b.run(x[:917]);r,k,u=b.run(x[917:]);np.testing.assert_array_equal(p,np.r_[q,r]);np.testing.assert_array_equal(i,np.concatenate([j,k]));np.testing.assert_array_equal(w,np.concatenate([v,u]));self.assertEqual(a.stats(),b.stats());self.assertGreater(a.stats()['max_length'],8);self.assertTrue(np.all((p>0)&(p<1)))
 def test_past_only(self):
  x=np.random.default_rng(1).integers(0,2,768);y=x.copy();y[513:]=1-y[513:]
  for cls in (Grammar,Suffix,CTW,Context):
   a=cls();b=cls();p=a.run(x);q=b.run(y);p=p if isinstance(p,np.ndarray) else p[0];q=q if isinstance(q,np.ndarray) else q[0];np.testing.assert_array_equal(p[:514],q[:514])
 def test_context_and_ctw_split(self):
  x=np.random.default_rng(4).integers(0,2,1024)
  for cls in (Context,CTW,Suffix):
   a=cls();b=cls();p=a.run(x);q=b.run(x[:333]);r=b.run(x[333:]);np.testing.assert_array_equal(p,np.concatenate([q,r],0))
 def test_ctw_depth_zero_kt(self):
  x=np.random.default_rng(6).integers(0,2,128);p=CTW(depth=0).run(x);expected=(np.r_[0,np.cumsum(x)[:-1]]+.5)/(np.arange(len(x))+1);np.testing.assert_allclose(p,expected,rtol=1e-6)
 def test_depthmix_causal_and_split(self):
  torch.manual_seed(2);x=torch.randint(0,2,(1,64));c=torch.tensor(Context(16).run(x[0].numpy()))[None];z=torch.randn(1,64,2).log_softmax(-1);p,s=depthmix(z,c,x,None);q,t=depthmix(z[:,:21],c[:,:21],x[:,:21],None);r,_=depthmix(z[:,21:],c[:,21:],x[:,21:],t);torch.testing.assert_close(p,torch.cat([q,r],1),atol=1e-6,rtol=1e-6);torch.testing.assert_close(p.exp().sum(-1),torch.ones_like(x,dtype=torch.float));xx=x.clone();xx[:,31:]=1-xx[:,31:];cc=torch.tensor(Context(16).run(xx[0].numpy()))[None];pp,_=depthmix(z,cc,xx,None);torch.testing.assert_close(p[:,:32],pp[:,:32])
 def test_full_width_gradient(self):
  torch.manual_seed(4);m=MultiLattice(428,'lattice_aux');x=torch.randint(0,2,(1,16));c=torch.tensor(Context(32).run(x[0].numpy()))[None];n,s,e=m(x);p,_=depthmix(n,c,x,None);loss=-p.gather(-1,x[...,None]).mean();loss.backward();self.assertEqual(sum(q.numel() for q in m.parameters()),10029580);self.assertTrue(all(torch.isfinite(q.grad).all() for q in m.parameters() if q.grad is not None))
if __name__=='__main__':unittest.main()
