import unittest
import numpy as np,torch
from relational299 import RelationalLattice,MODES,innovation,fixed
from invariant298 import InvariantLattice
from symbiotic293 import Fusion
from train295 import stats

torch.set_num_threads(1)
class Test299(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(299);self.b=torch.randint(0,2,(2,64));self.tail=torch.randint(0,2,(2,8))
 def test_fixed_invariance_inversion(self):
  for mode in MODES[:4]:
   z,s,_=fixed(self.b,self.tail,mode);q,_,_=fixed(1-self.b,1-self.tail,mode);self.assertTrue(torch.equal(z,q));self.assertTrue(torch.equal(z^s,self.b));tail=self.tail.clone()
   for t in range(64):
    _,sign,_=fixed(torch.zeros_like(z[:,t:t+1]),tail,mode);tail=torch.cat((tail,(z[:,t:t+1]^sign)),1)[:,-8:]
   self.assertTrue(torch.equal(tail,self.b[:,-8:]))
 def test_adaptive_kernel(self):
  for d in (4,8,16):
   b=self.b.numpy();c=np.zeros((2,1<<d,2),np.int64);code=np.zeros(2,np.int64);p=np.zeros(2,np.int64)
   z,s,*st=innovation(b,c.copy(),code.copy(),p.copy(),d,False);q,_,*_=innovation(1-b,c.copy(),code.copy(),1-p,d,False);np.testing.assert_array_equal(z,q);np.testing.assert_array_equal(z^s,b)
   a,_,*st1=innovation(b[:,:24],c.copy(),code.copy(),p.copy(),d,False);r,_,*st2=innovation(b[:,24:],*st1,d,False);np.testing.assert_array_equal(z,np.concatenate((a,r),1));np.testing.assert_equal(st[0],st2[0]);
   # Decoder obtains sign from its causal state, then commits recovered raw bit.
   for t in range(b.shape[1]):
    guess=(c[np.arange(2),code,1]>c[np.arange(2),code,0]).astype(np.int64);x=z[:,t]^p^guess;np.testing.assert_equal(x,b[:,t]);_,_,c,code,p=innovation(x[:,None],c,code,p,d,False)
 def test_parent_parity(self):
  torch.manual_seed(31);p=InvariantLattice(32,'relative1');torch.manual_seed(31);m=RelationalLattice(32,'relative1');a=p(self.b);b=m(self.b);torch.testing.assert_close(a[0],b[0],atol=2e-6,rtol=0);torch.testing.assert_close(a[2][1],b[2][1],atol=2e-6,rtol=0)
 def test_all_modes_causal_split(self):
  for mode in MODES:
   m=RelationalLattice(32,mode).eval();q=self.b.clone();q[:,29:]^=1
   with torch.no_grad():
    n,_,_,k=m(self.b);v,_,_,kk=m(q);a,s,_,_=m(self.b[:,:24]);b,_,_,_=m(self.b[:,24:],s);b2,_,_,_=m(self.b[:,24:],s)
   torch.testing.assert_close(n.logsumexp(-1),torch.zeros_like(n[...,0]),atol=2e-6,rtol=0);torch.testing.assert_close(n[:,:30],v[:,:30],atol=5e-5,rtol=5e-5);torch.testing.assert_close(k[:,:30],kk[:,:30],atol=5e-5,rtol=5e-5);torch.testing.assert_close(n,torch.cat((a,b),1),atol=5e-5,rtol=5e-5);torch.testing.assert_close(b,b2,atol=0,rtol=0)
 def test_full_width_fusion(self):
  m=RelationalLattice(428,'innovation8');b=self.b[:1,:32];n,s,e,k=m(b);p=Fusion('full',16).forward(n,b,stats(b.numpy(),'joint_literal'),k);(-p.gather(-1,b[...,None]).mean()-n.gather(-1,b[...,None]).mean()).backward();self.assertEqual(sum(t.numel() for t in m.parameters()),10029580);self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0 for v in [bank.qkv.weight for bank in m.shared.core.banks]))
if __name__=='__main__':unittest.main()
