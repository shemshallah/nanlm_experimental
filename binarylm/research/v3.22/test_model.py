import unittest, torch
from model import Model,detach
class Tests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(23)
 def test_causality_and_streaming(self):
  for mode in ['dense','linear','transition','delta','corrective','corrective_delta','corrective_local']:
   m=Model(32,mode).eval();x=torch.randint(0,256,(2,47));y=x.clone();y[:,23:]=torch.randint(0,256,(2,24))
   with torch.no_grad():
    a,s=m(x);b,_=m(y);c,t=m(x[:,:19]);d,t=m(x[:,19:],t)
   self.assertLess(float((a[:,:23]-b[:,:23]).abs().max()),2e-5,mode);self.assertLess(float((a-torch.cat([c,d],1)).abs().max()),2e-5,mode)
 def test_gradients(self):
  for mode in ['delta','corrective','corrective_delta','corrective_local']:
   m=Model(32,mode);x=torch.randint(0,256,(2,37));z,s=m(x);z.square().mean().backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()),mode)
 def test_corrective_scalar_reference(self):
  m=Model(32,'corrective');b=m.banks[0];x=torch.randn(2,17,32);a=b.norm(x);q,k,v=b.qkv(a).reshape(2,17,3,4,8).permute(2,0,3,1,4).unbind(0);P=torch.zeros(2,4,8,8);d=torch.tensor([.9,.99,.999,.9999])[None,:,None,None]
  with torch.no_grad():
   for i in range(17):
    P=P*d
    if i:
     key=torch.nn.functional.normalize(k[:,:,i-1],dim=-1);e=v[:,:,i]-(key.unsqueeze(-2)@P).squeeze(-2);P=P+.5*key.unsqueeze(-1)*e.unsqueeze(-2)
   _,s=b(x,None,'corrective');self.assertLess(float((P-s[2]).abs().max()),2e-6)
 def test_full_width_smoke(self):
  m=Model(428,'corrective');x=torch.randint(0,256,(1,32));z,s=m(x);z.square().mean().backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()));print('full width params',sum(p.numel() for p in m.parameters()),'state bytes',sum(t.numel()*t.element_size() for group in s[1] for t in group if t is not None)+s[0].numel()*s[0].element_size())
if __name__=='__main__':unittest.main()
