import unittest
import numpy as np
import torch
from equivalence import Equivalence
from predictive_operators import Operators,Sparse,NeuralOperator
from morphology import Context
from multiscale_bits import MultiLattice
from train_operators import predict

torch.set_num_threads(1)
class TestOperators(unittest.TestCase):
 def test_peer_conservation(self):
  x=np.random.default_rng(1).integers(0,2,8192);m=Equivalence(8);p=m.run(x);expected=np.zeros_like(m.totals)
  for c,g in enumerate(m.groups):
   if g>=0:expected[g]+=m.counts[c]
  np.testing.assert_array_equal(expected,m.totals);self.assertTrue((p>=0).all());self.assertTrue((p.sum(-1)<=32.00001).all())
 def test_strict_past(self):
  x=np.random.default_rng(2).integers(0,2,2048);y=x.copy();y[1001:]=1-y[1001:]
  for build in (lambda:Equivalence(8),lambda:Equivalence(8,'random'),lambda:Sparse(True),lambda:Operators('sparse')):
   a,b=build(),build();p,q=a.run(x),b.run(y);np.testing.assert_array_equal(p[:1002],q[:1002])
 def test_splits(self):
  x=np.random.default_rng(3).integers(0,2,2048)
  for build in (lambda:Equivalence(8),lambda:Sparse(),lambda:Sparse(True),lambda:Operators('literal'),lambda:Operators('sparse')):
   a,b=build(),build();p=a.run(x);q=b.run(x[:713]);r=b.run(x[713:]);np.testing.assert_array_equal(p,np.concatenate((q,r)))
 def test_joint_recovery(self):
  import pickle
  r=np.random.default_rng(4);b=r.integers(0,2,1024);c=Context(32).run(b);l=r.standard_normal(len(b)).astype(np.float32);a=NeuralOperator(33);p=a.run(b,c,l);z=NeuralOperator(33);q=z.run(b[:411],c[:411],l[:411]);z=pickle.loads(pickle.dumps(z));s=z.run(b[411:],c[411:],l[411:]);np.testing.assert_array_equal(p,np.concatenate((q,s)));np.testing.assert_array_equal(a.w,z.w);np.testing.assert_array_equal(a.acc,z.acc)
 def test_joint_causality_gradient(self):
  torch.manual_seed(5);b=torch.randint(0,2,(1,64));c=torch.tensor(Context(32).run(b[0].numpy()))[None];logits=torch.randn(1,64,2,requires_grad=True);n=logits.log_softmax(-1);p,_=predict(n,b,c,'joint_literal',None);p.gather(-1,b[...,None]).mean().backward();self.assertTrue(torch.isfinite(logits.grad).all());torch.testing.assert_close(p.exp().sum(-1),torch.ones_like(b,dtype=torch.float));bb=b.clone();bb[:,33:]=1-bb[:,33:];cc=torch.tensor(Context(32).run(bb[0].numpy()))[None];q,_=predict(n.detach(),bb,cc,'joint_literal',None);torch.testing.assert_close(p[:,:34],q[:,:34])
 def test_full_width(self):
  torch.manual_seed(6);m=MultiLattice(428,'lattice_aux');x=torch.randint(0,2,(1,16));c=torch.tensor(Context(32).run(x[0].numpy()))[None];n,s,e=m(x);p,_=predict(n,x,c,'joint_literal',None);loss=-p.gather(-1,x[...,None]).mean();loss.backward();self.assertEqual(sum(q.numel() for q in m.parameters()),10029580);self.assertTrue(all(torch.isfinite(q.grad).all() for q in m.parameters() if q.grad is not None))
if __name__=='__main__':unittest.main()
