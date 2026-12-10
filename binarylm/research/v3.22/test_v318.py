import unittest,torch
from closure318 import Closure
from field318 import ClosureField
from model import detach
class Tests(unittest.TestCase):
 def setUp(self):torch.manual_seed(318);torch.set_num_threads(1)
 def test_shift(self):
  for H in (3,5):
   m=Closure(H=H).double();s=torch.rand(4,2**H,dtype=torch.double);s/=s.sum(-1,keepdim=True);b=torch.tensor([0,1,0,1]);lp,new,_=m.step(s,b);tail=s.reshape(4,2,-1)[torch.arange(4),b];tail/=tail.sum(-1,keepdim=True);torch.testing.assert_close(new.reshape(4,-1,2).sum(-1),tail);torch.testing.assert_close(lp.exp().sum(-1),torch.ones(4,dtype=torch.double));torch.testing.assert_close(new.sum(-1),torch.ones(4,dtype=torch.double))
 def test_all_trajectories(self):
  m=Closure(H=3).double();s=torch.rand(1,8,dtype=torch.double);s/=s.sum();probs=[]
  for i in range(8):
   x=torch.tensor([[(i>>j)&1 for j in (2,1,0)]]);lp,*_=m(x,s);probs.append(lp.gather(-1,x[...,None]).sum().exp())
  torch.testing.assert_close(torch.stack(probs),s.flatten())
 def test_stream(self):
  for mode in ('closed','free','relaxed'):
   m=Closure(mode=mode);x=torch.randint(0,2,(2,37));lp,s,*_=m(x);alt=x.clone();alt[:,19:]^=1;torch.testing.assert_close(lp[:,:20],m(alt)[0][:,:20]);a=None;out=[]
   for b in x.split(7,1):v,a,*_=m(b,a);out.append(v)
   torch.testing.assert_close(lp,torch.cat(out,1));torch.testing.assert_close(s,a);(-lp.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for n,p in m.named_parameters() if n!='emb'))
 def test_field(self):
  for kind in ('joint_closure','joint_closure_long'):
   m=ClosureField(32,kind=kind);m.gain.data.fill_(.4)
   for p in m.proj:torch.nn.init.normal_(p.weight,std=.1)
   x=torch.randint(0,2,(1,32));y,s,_,_,o=m(x);alt=x.clone();alt[:,17:]^=1;torch.testing.assert_close(y[:,:18],m(alt)[0][:,:18],atol=4e-5,rtol=4e-5);state=None;out=[]
   for b in x.split(8,1):v,state,*_=m(b,detach(state));out.append(v)
   torch.testing.assert_close(y,torch.cat(out,1),atol=4e-5,rtol=4e-5);(-y.gather(-1,x[...,None]).mean()-o.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.objects.parameters()))
if __name__=='__main__':unittest.main()
