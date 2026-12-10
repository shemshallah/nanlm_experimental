import unittest
import numpy as np
import torch
from complement305 import Adaptive,MODES,correction
from symbiotic293 import Fusion
from holo304 import Holographic
from relative_context298 import context_stats

torch.set_num_threads(1)
class TestComplement(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(305);self.b=torch.randint(0,2,(2,48));self.n=torch.randn(2,48,2).log_softmax(-1);self.c=context_stats(self.b.numpy());self.k=torch.nn.functional.normalize(torch.randn(2,48,13),dim=-1)
 def test_parent(self):
  for mode in ('base','full'):
   a=Adaptive(mode,16).forward(self.n,self.b,self.c,self.k);b=Fusion(mode,16).forward(self.n,self.b,self.c,self.k);torch.testing.assert_close(a,b,atol=0,rtol=0)
 def test_stream(self):
  for mode in MODES:
   with self.subTest(mode=mode):
    a=Adaptive(mode,16).forward(self.n,self.b,self.c,self.k);m=Adaptive(mode,16);z=[]
    for s,t in ((0,9),(9,25),(25,48)):z.append(m.forward(self.n[:,s:t],self.b[:,s:t],self.c[:,s:t],self.k[:,s:t]))
    torch.testing.assert_close(a,torch.cat(z,1),atol=3e-6,rtol=3e-6);torch.testing.assert_close(a.logsumexp(-1),torch.zeros_like(a[...,0]),atol=2e-6,rtol=0)
 def test_target_causality(self):
  for mode in MODES:
   with self.subTest(mode=mode):
    b=self.b.clone();b[:,17:]^=1;a=Adaptive(mode,16).forward(self.n,self.b,self.c,self.k);v=Adaptive(mode,16).forward(self.n,b,self.c,self.k);torch.testing.assert_close(a[:,:18],v[:,:18],atol=1e-6,rtol=1e-6)
 def test_all_bank_gradients(self):
  for mode in MODES:
   with self.subTest(mode=mode):
    a=Holographic(32,'rate_one');b=self.b[:1,:32];n,s,e,k=a(b);lp=Adaptive(mode,16).forward(n,b,context_stats(b.numpy()),k);(-lp.gather(-1,b[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in a.parameters()))
 def test_synthetic_residual(self):
  rng=np.random.default_rng(305);L=4096;d=4;keys=rng.choice([-1.,1.],size=(L,d))/2.;base=keys[:,0]*3.;p=1/(1+np.exp(-(base+keys[:,1]*4)));bits=(rng.random(L)<p).astype(np.int64)
  a,P,W,*_=correction(bits,keys,base,np.eye(d)*.25,np.zeros(d),np.zeros((16,d)),np.zeros(16),np.zeros(16),0,0,0,.9999,1.)
  loss=lambda z:np.mean(np.logaddexp(0,z[2048:])-bits[2048:]*z[2048:])/np.log(2)
  orig=float(loss(base));corrected=float(loss(base+a[:,0]));self.assertLess(corrected,orig-.05);self.assertTrue(np.linalg.eigvalsh(P).min()>0);print('synthetic residual audit',orig,corrected,flush=True)
if __name__=='__main__':unittest.main()
