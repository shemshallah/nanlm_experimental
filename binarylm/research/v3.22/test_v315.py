import unittest,torch
from objects315 import Objects,ContextObject
from field315 import ObjectField
from discovery313 import Discovered
from model import detach
class ObjectTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(315)
 def test_dense_reference(self):
  m=Objects(3,4,4).double();e,h,A=m.laws();s=torch.ones(12,dtype=torch.double)/12;P=torch.zeros(12,12,dtype=torch.double)
  for j in range(3):
   for a in range(4):
    for i in range(3):P[j*4+a,i*4]=h[j,a]*A[j,i]
    if a<3:P[j*4+a,j*4+a+1]=1-h[j,a]
  x=torch.randint(0,2,(1,31));lp,state,b,_=m(x);p=[];boundary=[]
  for bit in x[0]:
   p.append((s*e.flatten()).sum());s=s*torch.where(bit.bool(),e.flatten(),1-e.flatten());s=s/s.sum();boundary.append((s*h.flatten()).sum());s=s@P
  torch.testing.assert_close(lp[0,:,1].exp(),torch.stack(p));torch.testing.assert_close(b[0],torch.stack(boundary));torch.testing.assert_close(state.flatten(),s)
 def test_object_stream_causal_gradient(self):
  m=Objects();x=torch.randint(0,2,(2,32));lp,s,b,_=m(x);y=x.clone();y[:,17:]^=1;z,_,c,_=m(y);torch.testing.assert_close(lp[:,:18],z[:,:18]);torch.testing.assert_close(b[:,:17],c[:,:17]);a=None;out=[]
  for v in x.split(7,1):l,a,*_=m(v,a);out.append(l)
  torch.testing.assert_close(lp,torch.cat(out,1));torch.testing.assert_close(s,a);(-lp.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for n,p in m.named_parameters() if n!='direct'))
 def test_field_parent(self):
  x=torch.randint(0,2,(1,32));torch.manual_seed(7);m=ObjectField(32,kind='joint');torch.manual_seed(7);p=Discovered(32);torch.testing.assert_close(m(x)[0],p(x)[0],atol=5e-7,rtol=5e-7)
 def test_field_causal_gradient(self):
  for kind in ('joint','joint_relative','joint_context'):
   with self.subTest(kind=kind):
    m=ObjectField(32,kind=kind);m.gain.data.fill_(.4)
    for p in m.proj:torch.nn.init.normal_(p.weight,std=.1)
    x=torch.randint(0,2,(1,32));y,s,_,_,o=m(x);alt=x.clone();alt[:,17:]^=1;z=m(alt)[0];torch.testing.assert_close(y[:,:18],z[:,:18],atol=4e-5,rtol=4e-5);state=None;out=[]
    for b in x.split(8,1):v,state,*_=m(b,detach(state));out.append(v)
    torch.testing.assert_close(y,torch.cat(out,1),atol=4e-5,rtol=4e-5);(-y.gather(-1,x[...,None]).mean()-o.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for n,p in m.named_parameters() if p.requires_grad and n!='objects.direct'))
if __name__=='__main__':unittest.main()
