import unittest,numpy as np
from predictive317 import Predictive
class Tests(unittest.TestCase):
 def test_stream(self):
  x=np.random.default_rng(2).integers(0,2,8192);a=Predictive(6);p=a.run(x);b=Predictive(6);q=np.concatenate([b.run(y) for y in np.array_split(x,33)]);np.testing.assert_array_equal(p,q);np.testing.assert_array_equal(a.totals,b.totals)
 def test_causal(self):
  x=np.random.default_rng(9).integers(0,2,4096);y=x.copy();y[2000:]^=1;np.testing.assert_array_equal(Predictive(6).run(x)[:2001],Predictive(6).run(y)[:2001])
 def test_group_conservation(self):
  x=np.random.default_rng(7).integers(0,2,8192);a=Predictive(6);a.run(x);q=np.zeros_like(a.totals)
  for g,v in zip(a.groups,a.counts):
   if g>=0:q[g]+=v
  np.testing.assert_array_equal(q,a.totals)
 def test_no_self(self):
  a=Predictive(4);p=a.run(np.zeros(100,np.int64));self.assertTrue((p[:,1]==0).all())
 def test_marginal_matches_parent(self):
  from equivalence import Equivalence
  x=np.random.default_rng(1).integers(0,2,8192);p=Predictive(6,'marginal',False,4).run(x);q=Equivalence(6,minimum=4).run(x);np.testing.assert_allclose(p[:,1],q,atol=1e-6)
if __name__=='__main__':unittest.main()
