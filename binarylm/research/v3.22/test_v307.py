import unittest,torch
from async307 import Asynchronous,NEW
from model import detach
class TestAsync(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(307)
 def test_exact(self):
  a=Asynchronous(32,'collapsed_half');torch.manual_seed(307);b=Asynchronous(32,'clock_exact');x=torch.randint(0,2,(2,64));torch.testing.assert_close(a(x)[0],b(x)[0],atol=3e-6,rtol=3e-6)
 def test_modes(self):
  x=torch.randint(0,2,(2,64));z=x.clone();z[:,27:]^=1
  for mode in NEW:
   with self.subTest(mode=mode):
    m=Asynchronous(32,mode);y,*_=m(x);p,*_=m(z);torch.testing.assert_close(y[:,:28],p[:,:28],atol=3e-5,rtol=3e-5);s=None;out=[]
    for a in x.split(8,1):b,s,*_=m(a,detach(s));out.append(b)
    torch.testing.assert_close(y,torch.cat(out,1),atol=3e-5,rtol=3e-5);(-y.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
 def test_event_rate(self):
  m=Asynchronous(32,'clock_hierarchy');m(torch.randint(0,2,(1,64)));self.assertEqual([b.last_active for b in m.core.banks],[1.,1.,.5,.5,.25,.125])
 def test_sequential(self):
  import torch.nn.functional as F
  from async307 import AsyncBank
  old=Asynchronous(32).core.banks[4];b=AsyncBank(old,'clock_hierarchy',4);x=torch.randn(2,21,32);y,s=b(x,None);h=b.norm(x);k,v=b.qkv(h).split((b.address,32),-1);q=F.normalize(k.reshape(2,21,4,-1).transpose(1,2),dim=-1);v=v.reshape(2,21,4,-1).transpose(1,2);m=q.new_zeros(2,4,q.shape[-1],8);last=q.new_zeros(2,4,1,q.shape[-1]);r=[]
  for t in range(21):
   m=m*q.new_tensor([.90,.99,.999,.9999])[None,:,None,None]
   if t%4==0:
    m=m+.5*last.transpose(-1,-2)@(v[:,:,t:t+1]-last@m);last=q[:,:,t:t+1]
   r.append(q[:,:,t:t+1]@m)
  yy=x+torch.sigmoid(b.g(h))*b.o(torch.cat(r,2).transpose(1,2).reshape(2,21,32));yy=yy+b.ff(yy)
  torch.testing.assert_close(y,yy,atol=3e-6,rtol=3e-6);torch.testing.assert_close(s[2],m,atol=3e-6,rtol=3e-6)
 def test_compact(self):
  torch.manual_seed(23);a=Asynchronous(64,'clock_hierarchy');torch.manual_seed(23);b=Asynchronous(64,'clock_compact');x=torch.randint(0,2,(2,128));y,*_=a(x);z,*_=b(x);torch.testing.assert_close(y,z,atol=3e-6,rtol=3e-6)
  for out in (y,z):(-out.gather(-1,x[...,None]).mean()).backward()
  for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p.grad,q.grad,atol=3e-6,rtol=3e-5)
