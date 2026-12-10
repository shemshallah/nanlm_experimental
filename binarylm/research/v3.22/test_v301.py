import unittest,torch
from temporal301 import Temporal, MODES
from model import Bank
from test_shared299 import size
from torch.nn import functional as F

torch.set_num_threads(1)
class TestV301(unittest.TestCase):
 def setUp(self):torch.manual_seed(301);self.x=torch.randint(0,2,(2,48))
 def test_single_lag_parity(self):
  a=Temporal(32,'base');b=Temporal(32,'single');b.load_state_dict(a.state_dict());s=t=None
  with torch.no_grad():
   for x in self.x.split(16,1):
    p,s,e,k=a(x,s);q,t,f,j=b(x,t)
    for v,w in ((p,q),(e[0],f[0]),(e[1],f[1]),(k,j)):torch.testing.assert_close(v,w,atol=4e-6,rtol=4e-6)
 def test_causal_and_streaming(self):
  for mode in MODES:
   m=Temporal(32,mode).eval();x=self.x;y=x.clone();y[:,21:]^=1
   with torch.no_grad():
    p,s,e,k=m(x);q,_,_,j=m(y);st=None;parts=[];keys=[]
    for c in x.split(8,1):
     a,st,_,b=m(c,st);parts.append(a);keys.append(b)
   torch.testing.assert_close(p.logsumexp(-1),torch.zeros_like(p[...,0]),atol=2e-6,rtol=0)
   torch.testing.assert_close(p[:,:22],q[:,:22],atol=5e-5,rtol=5e-5)
   torch.testing.assert_close(k[:,:22],j[:,:22],atol=5e-5,rtol=5e-5)
   torch.testing.assert_close(p,torch.cat(parts,1),atol=5e-5,rtol=5e-5)
   torch.testing.assert_close(k,torch.cat(keys,1),atol=5e-5,rtol=5e-5)
 def test_sequential_temporal_solver(self):
  b=Bank(32);b.temporal_policy='content';ds=(1,2,4,8);b.temporal_lags=ds;x=torch.randn(2,24,32);_,s=b(x,None,'corrective');a=b.norm(x);q,k,v=b.qkv(a).reshape(2,24,3,4,8).permute(2,0,3,1,4).unbind(0);q=F.normalize(q,dim=-1);k=F.normalize(k,dim=-1);mem=torch.zeros(2,4,8,8);decay=torch.tensor([.90,.99,.999,.9999])[None,:,None,None]
  for t in range(24):
   mem=mem*decay
   ds_valid=[d for d in ds if d<=t]
   if ds_valid:
    cand=torch.stack([k[:,:,t-d] for d in ds_valid],-2);w=(4*(q[:,:,t,None]*cand).sum(-1)).softmax(-1);key=F.normalize((cand*w[...,None]).sum(-2),dim=-1);err=v[:,:,t]-(key.unsqueeze(-2)@mem).squeeze(-2);mem=mem+.5*key[...,None]*err[...,None,:]
  torch.testing.assert_close(s[2],mem,atol=4e-6,rtol=4e-5)
 def test_duplicate_address_control(self):
  a=Temporal(32,'uniform');b=Temporal(32,'splitdup');b.load_state_dict(a.state_dict());s=t=None
  with torch.no_grad():
   for x in self.x.split(16,1):
    p,s,e,k=a(x,s);q,t,f,j=b(x,t)
    torch.testing.assert_close(p,q,atol=5e-6,rtol=5e-6)
 def test_efficient_uniform_gradients(self):
  a=Temporal(32,'uniform');b=Temporal(32,'uniform_fast');b.load_state_dict(a.state_dict());p,s,e,k=a(self.x);q,t,f,j=b(self.x)
  torch.testing.assert_close(p,q,atol=5e-6,rtol=5e-6)
  (-p.gather(-1,self.x[...,None]).mean()).backward();(-q.gather(-1,self.x[...,None]).mean()).backward()
  for v,w in zip(a.parameters(),b.parameters()):torch.testing.assert_close(v.grad,w.grad,atol=1e-5,rtol=3e-4)
 def test_all_bank_gradients(self):
  m=Temporal(48,'content');p,s,e,k=m(self.x);loss=-p.gather(-1,self.x[...,None]).mean();loss.backward();self.assertTrue(all(b.qkv.weight.grad is not None and torch.isfinite(b.qkv.weight.grad).all() and b.qkv.weight.grad.abs().sum()>0 for b in m.core.banks))
if __name__=='__main__':unittest.main()
