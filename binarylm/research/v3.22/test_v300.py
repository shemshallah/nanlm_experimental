import unittest,torch
from multires300 import MultiResolution, MODES
from model import Bank
from symbiotic293 import Fusion
from relative_context298 import context_stats
from test_shared299 import size

torch.set_num_threads(1)
class TestV300(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(300);self.x=torch.randint(0,2,(2,48))
 def test_exact_lag1(self):
  a=MultiResolution(32,'base');b=MultiResolution(32,'lag1');b.load_state_dict(a.state_dict());s=t=None
  for x in self.x.split(16,1):
   n,s,e,k=a(x,s);m,t,f,j=b(x,t)
   for v,w in ((n,m),(e[0],f[0]),(e[1],f[1]),(k,j)):torch.testing.assert_close(v,w,atol=0,rtol=0)
 def test_causal_and_split(self):
  for mode in MODES:
   m=MultiResolution(32,mode).eval();x=self.x;y=x.clone();y[:,21:]^=1
   with torch.no_grad():
    p,s,e,k=m(x);q,_,_,j=m(y);st=None;parts=[];keys=[]
    for c in x.split(8,1):
     a,st,_,b=m(c,st);parts.append(a);keys.append(b)
   torch.testing.assert_close(p.logsumexp(-1),torch.zeros_like(p[...,0]),atol=2e-6,rtol=0)
   torch.testing.assert_close(p[:,:22],q[:,:22],atol=5e-5,rtol=5e-5)
   torch.testing.assert_close(k[:,:22],j[:,:22],atol=5e-5,rtol=5e-5)
   torch.testing.assert_close(p,torch.cat(parts,1),atol=5e-5,rtol=5e-5)
   torch.testing.assert_close(k,torch.cat(keys,1),atol=5e-5,rtol=5e-5)
 def test_sequential_bank_reference(self):
  import torch.nn.functional as F
  b=Bank(32);b.relation_lags=(1,2,4,8);x=torch.randn(2,24,32);_,s=b(x,None,'corrective');a=b.norm(x);_,k,v=b.qkv(a).reshape(2,24,3,4,8).permute(2,0,3,1,4).unbind(0);k=F.normalize(k.float(),dim=-1);v=v.float();mem=torch.zeros(2,4,8,8);decay=torch.tensor([.90,.99,.999,.9999])[None,:,None,None]
  for t in range(24):
   mem=mem*decay
   for h,lag in enumerate(b.relation_lags):
    if t>=lag:
     key=k[:,h,t-lag];err=v[:,h,t]-torch.einsum('bi,bij->bj',key,mem[:,h]);mem[:,h]+=.5*key[:,:,None]*err[:,None,:]
  torch.testing.assert_close(s[2],mem,atol=3e-6,rtol=3e-5)
 def test_full_width_fusion(self):
  for mode in ('base','stagger','adaptive'):
   m=MultiResolution(428,mode);x=self.x[:1,:32];n,s,e,k=m(x);p=Fusion('full',16).forward(n,x,context_stats(x.numpy()),k);loss=-p.gather(-1,x[...,None]).mean()-n.gather(-1,x[...,None]).mean();loss.backward();self.assertEqual(sum(t.numel() for t in m.parameters()),10029580);self.assertTrue(all(t.qkv.weight.grad is not None and torch.isfinite(t.qkv.weight.grad).all() and t.qkv.weight.grad.abs().sum()>0 for t in m.core.banks));print(mode,'state bytes',size(s),flush=True)
if __name__=='__main__':unittest.main()
