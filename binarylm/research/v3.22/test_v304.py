import unittest,torch
import torch.nn.functional as F
from holo304 import Holographic,MODES
from rank303 import ElasticRank
from symbiotic293 import Fusion
from relative_context298 import context_stats

torch.set_num_threads(1)
class TestHolo(unittest.TestCase):
 def test_parent(self):
  torch.manual_seed(5);a=ElasticRank(32,'collapsed_half');torch.manual_seed(5);b=Holographic(32,'collapsed_half');x=torch.randint(0,2,(2,64));torch.testing.assert_close(a(x)[0],b(x)[0],atol=0,rtol=0)
 def test_causal_stream(self):
  torch.manual_seed(6);x=torch.randint(0,2,(2,64));v=x.clone();v[:,23:]^=1
  for mode in MODES:
   with self.subTest(mode=mode):
    m=Holographic(32,mode);n,s,e,k=m(x);p,*_=m(v);a,t,*_=m(x[:,:24]);b,*_=m(x[:,24:],t)
    torch.testing.assert_close(n[:,:24],p[:,:24],atol=5e-5,rtol=5e-5);torch.testing.assert_close(n,torch.cat((a,b),1),atol=5e-5,rtol=5e-5);torch.testing.assert_close(n.logsumexp(-1),torch.zeros_like(n[...,0]),atol=2e-6,rtol=0)
 def test_coordinate_symmetry(self):
  torch.manual_seed(7);a=Holographic(64,'anchor');torch.manual_seed(7);b=Holographic(64,'scrambled');x=torch.randint(0,2,(2,64));torch.testing.assert_close(a(x)[0],b(x)[0],atol=5e-6,rtol=5e-6)
 def test_gradients(self):
  x=torch.randint(0,2,(1,32));c=context_stats(x.numpy())
  for mode in MODES:
   with self.subTest(mode=mode):
    m=Holographic(32,mode);n,s,e,k=m(x);lp=Fusion('full',16).forward(n,x,c,k);(-lp.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
 def test_variable_sequential(self):
  torch.manual_seed(8);m=Holographic(64,'plastic_strong').core.banks[0]
  with torch.no_grad():m.rate.weight.normal_(0,.05);m.decay.weight.normal_(0,.05)
  x=torch.randn(2,19,64);y,s=m(x,None);B,T,D=x.shape;A=m.address//4;K=D//4
  h=m.norm(x);k,v=m.qkv(h).split((m.address,D),-1);k=k.reshape(B,T,4,A).transpose(1,2);v=v.reshape(B,T,4,K).transpose(1,2);q=F.normalize(k,dim=-1)
  decay=(x.new_tensor([.90,.99,.999,.9999]).log()[None,:,None]*torch.exp(2*m.decay(h).transpose(1,2).tanh())).exp();beta=(m.rate(h).transpose(1,2)+1.0986122886681098).sigmoid()
  mem=x.new_zeros(B,4,A,K);r=[]
  for t in range(T):
   mem=mem*decay[:,:,t,None,None]
   if t:
    wk=q[:,:,t-1];err=beta[:,:,t,None]*(v[:,:,t]-(wk.unsqueeze(-2)@mem).squeeze(-2));mem=mem+wk.unsqueeze(-1)*err.unsqueeze(-2)
   r.append((q[:,:,t].unsqueeze(-2)@mem).squeeze(-2))
  r=torch.stack(r,2).transpose(1,2).reshape(B,T,D);z=x+torch.sigmoid(m.g(h))*m.o(r);z=z+m.ff(z)
  torch.testing.assert_close(y,z,atol=4e-6,rtol=4e-6);torch.testing.assert_close(s[2],mem,atol=4e-6,rtol=4e-6)
 def test_initial_adaptive(self):
  torch.manual_seed(9);a=Holographic(64,'collapsed_half');torch.manual_seed(9);b=Holographic(64,'plastic_joint');x=torch.randint(0,2,(2,64));torch.testing.assert_close(a(x)[0],b(x)[0],atol=4e-6,rtol=4e-6)
if __name__=='__main__':unittest.main()
