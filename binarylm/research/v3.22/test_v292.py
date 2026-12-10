import unittest,torch,numpy as np
from model import detach
from multiscale_bits import MultiLattice
from internal292 import InternalLattice,make_features
from train_operators import stats,predict

torch.set_num_threads(1)
class Test292(unittest.TestCase):
 def test_parent_exact(self):
  torch.manual_seed(1);a=MultiLattice(32,'lattice_aux');torch.manual_seed(1);b=InternalLattice(32,'base');x=torch.randint(0,2,(1,64));self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()));p,_,_=a(x);q,_,_=b(x);torch.testing.assert_close(p,q,rtol=0,atol=0)
 def test_causal(self):
  torch.manual_seed(2);x=torch.randint(0,2,(1,64));y=x.clone();y[:,33:]=1-y[:,33:]
  for mode in ('inject','modulate','closure','closure_wrong'):
   m=InternalLattice(32,mode);f=make_features(stats(x.numpy(),'joint_literal'));g=make_features(stats(y.numpy(),'joint_literal'));p,_,_=m(x,features=f);q,_,_=m(y,features=g);torch.testing.assert_close(p[:,:34],q[:,:34],atol=2e-5,rtol=2e-5);torch.testing.assert_close(p.exp().sum(-1),torch.ones_like(x,dtype=torch.float))
 def test_split(self):
  torch.manual_seed(3);x=torch.randint(0,2,(1,64));f=make_features(stats(x.numpy(),'joint_literal'))
  for mode in ('base','inject','modulate','closure'):
   m=InternalLattice(32,mode).eval();p,_,_=m(x,features=f);q,s,_=m(x[:,:24],features=f[:,:24]);r,_,_=m(x[:,24:],s,features=f[:,24:]);torch.testing.assert_close(p,torch.cat([q,r],1),atol=2e-5,rtol=2e-5)
 def test_local_gradient(self):
  m=InternalLattice(32,'local_all');x=torch.randint(0,2,(1,32));p,s,e=m(x);loss=-p.gather(-1,x[...,None]).mean()+m.core.local_loss;loss.backward();self.assertTrue(all(torch.isfinite(v.grad).all() for v in m.parameters() if v.grad is not None))
 def test_full_width_promoted(self):
  m=InternalLattice(428,'base');x=torch.randint(0,2,(1,16));c=stats(x.numpy(),'joint_literal');n,s,e=m(x);p,_=predict(n,x,c,'joint_literal',None);loss=-p.gather(-1,x[...,None]).mean()-n.gather(-1,x[...,None]).mean()-.25*e[1].gather(-1,x[:,None,:,None].expand(-1,8,-1,-1)).mean();loss.backward();self.assertEqual(sum(v.numel() for v in m.parameters()),10029580);self.assertTrue(all(torch.isfinite(v.grad).all() for v in m.parameters() if v.grad is not None))
if __name__=='__main__':unittest.main()
