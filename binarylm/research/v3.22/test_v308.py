import unittest,torch
from compress308 import Compressed,NEW,FILTER,EventBank
from model import detach
class TestCompression(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(308)
 def test_exact(self):
  a=Compressed(32);torch.manual_seed(308);b=Compressed(32,'event_exact');x=torch.randint(0,2,(2,64));torch.testing.assert_close(a(x)[0],b(x)[0],atol=3e-6,rtol=3e-6)
 def test_modes(self):
  x=torch.randint(0,2,(2,64));z=x.clone();z[:,27:]^=1
  for mode in (*NEW,*FILTER):
   with self.subTest(mode=mode):
    m=Compressed(32,mode);y,*_=m(x);p,*_=m(z);torch.testing.assert_close(y[:,:28],p[:,:28],atol=4e-5,rtol=4e-5);s=None;out=[]
    for a in x.split(8,1):b,s,*_=m(a,detach(s));out.append(b)
    torch.testing.assert_close(y,torch.cat(out,1),atol=4e-5,rtol=4e-5);(-y.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
 def test_sequential(self):
  import torch.nn.functional as F
  b=EventBank(Compressed(32).core.banks[4],'event_fixed',4);x=torch.randn(2,23,32);y,s=b(x,None);h=b.norm(x);k,v=b.qkv(h).split((b.address,32),-1);k=k.reshape(2,23,4,-1).transpose(1,2);v=v.reshape(2,23,4,-1).transpose(1,2);m=k.new_zeros(2,4,k.shape[-1],8);last=k.new_zeros(2,4,1,k.shape[-1]);ak=last.clone();av=v.new_zeros(2,4,1,8);n=0;r=[]
  for t in range(23):
   ak=ak+k[:,:,t:t+1];av=av+v[:,:,t:t+1];n+=1;q=F.normalize(ak/n,dim=-1);m=m*k.new_tensor([.90,.99,.999,.9999])[None,:,None,None]
   if t%4==0:m=m+.5*last.transpose(-1,-2)@(av/n-last@m);last=q;ak=torch.zeros_like(ak);av=torch.zeros_like(av);n=0
   r.append(q@m)
  yy=x+torch.sigmoid(b.g(h))*b.o(torch.cat(r,2).transpose(1,2).reshape(2,23,32));yy=yy+b.ff(yy);torch.testing.assert_close(y,yy,atol=4e-6,rtol=4e-6);torch.testing.assert_close(s[2],m,atol=4e-6,rtol=4e-6)
