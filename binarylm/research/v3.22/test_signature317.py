import torch,unittest
from signature317 import SignatureField
from model import detach
class Test(unittest.TestCase):
 def setUp(self):torch.manual_seed(317);torch.set_num_threads(1)
 def test_causal_split(self):
  m=SignatureField(32,'bound');x=torch.randint(0,2,(1,48));y=m(x)[0];z=x.clone();z[:,20:]^=1;torch.testing.assert_close(y[:,:21],m(z)[0][:,:21],atol=5e-5,rtol=5e-5)
  s=None;ls=[]
  for b in x.split(8,1):v,s,*_=m(b,s);ls.append(v)
  torch.testing.assert_close(y,torch.cat(ls,1),atol=5e-5,rtol=5e-5)
 def test_grad(self):
  m=SignatureField(32,'bound');x=torch.randint(0,2,(2,24));p=m(x)[0];loss=-p.gather(-1,x[...,None]).mean()+m.aux_loss(x);loss.backward()
  for b in m.core.banks:self.assertTrue(b.signature.weight.grad.isfinite().all() and b.signature.weight.grad.abs().sum()>0)
 def test_aux_only_parent(self):
  torch.manual_seed(17);a=SignatureField(32,'base');torch.manual_seed(17);b=SignatureField(32,'aux');x=torch.randint(0,2,(1,32));torch.testing.assert_close(a(x)[0],b(x)[0],atol=1e-6,rtol=1e-6)
if __name__=='__main__':unittest.main()
