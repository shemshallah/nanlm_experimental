import unittest,torch,numpy as np,copy
from symbiotic293 import SymbioticLattice,Fusion,Experience
from internal292 import InternalLattice
from train292 import stats,predict

torch.set_num_threads(1)
class Test293(unittest.TestCase):
 def setUp(self):torch.manual_seed(293);self.m=SymbioticLattice(32).eval();self.b=torch.randint(0,2,(1,64))
 def test_parent(self):
  p=InternalLattice(32,'base');p.load_state_dict(self.m.state_dict());n,s,e,k=self.m(self.b);q,_,_=p(self.b);torch.testing.assert_close(n,q,atol=0,rtol=0);c=stats(self.b.numpy(),'joint_literal');l=Fusion('base').forward(n,self.b,c,k);r,_=predict(q,self.b,c,'joint_literal',None);torch.testing.assert_close(l,r,atol=0,rtol=0)
 def test_causal(self):
  v=self.b.clone();v[:,33:]=1-v[:,33:];n,_,_,k=self.m(self.b);q,_,_,j=self.m(v);torch.testing.assert_close(k[:,:34],j[:,:34],atol=2e-5,rtol=2e-5)
  for mode in ('full','hybrid','raw','shuffled'):
   p=Fusion(mode,16).forward(n,self.b,stats(self.b.numpy(),'joint_literal'),k);r=Fusion(mode,16).forward(q,v,stats(v.numpy(),'joint_literal'),j);torch.testing.assert_close(p[:,:34],r[:,:34],atol=2e-5,rtol=2e-5);torch.testing.assert_close(p.exp().sum(-1),torch.ones_like(self.b,dtype=torch.float))
 def test_split(self):
  c=stats(self.b.numpy(),'joint_literal');n,_,_,k=self.m(self.b);q,s,_,j=self.m(self.b[:,:24]);r,_,_,h=self.m(self.b[:,24:],s);torch.testing.assert_close(k,torch.cat((j,h),1),atol=2e-5,rtol=2e-5)
  for mode in ('full','hybrid','raw','shuffled'):
   p=Fusion(mode,16).forward(n,self.b,c,k);f=Fusion(mode,16);v=f.forward(q,self.b[:,:24],c[:,:24],j);w=f.forward(r,self.b[:,24:],c[:,24:],h);torch.testing.assert_close(p,torch.cat((v,w),1),atol=3e-5,rtol=3e-5)
 def test_memory_recovery(self):
  rng=np.random.default_rng(4);k=rng.normal(size=(128,9)).astype(np.float32);k/=np.linalg.norm(k,axis=-1,keepdims=True);b=rng.integers(0,2,128);p=rng.uniform(.1,.9,128);a=Experience(9,16);a.run(b[:45],k[:45],p[:45]);r=copy.deepcopy(a);x=a.run(b[45:],k[45:],p[45:]);y=r.run(b[45:],k[45:],p[45:]);np.testing.assert_array_equal(x,y);self.assertTrue(np.linalg.eigvalsh(a.P).min()>0)
 def test_full_width(self):
  m=SymbioticLattice(428);b=self.b[:,:16];n,s,e,k=m(b);p=Fusion('full',32).forward(n,b,stats(b.numpy(),'joint_literal'),k);loss=-p.gather(-1,b[...,None]).mean()-n.gather(-1,b[...,None]).mean();loss.backward();self.assertEqual(sum(t.numel() for t in m.parameters()),10029580);self.assertTrue(all(torch.isfinite(t.grad).all() for t in m.parameters() if t.grad is not None))
if __name__=='__main__':unittest.main()
