import unittest,torch
from hierarchy316 import Hierarchy
from field316 import HierarchicalField
from model import detach
class Tests(unittest.TestCase):
 def setUp(self):torch.manual_seed(316);torch.set_num_threads(1)
 def test_dense(self):
  m=Hierarchy(k=3,L=4,r=2).double();e,h,A,R,g,E=m.laws();P=e.new_zeros(24,24)
  for r in range(2):
   for j in range(3):
    for a in range(4):
     i=(r*3+j)*4+a
     for u in range(2):
      for k in range(3):P[i,(u*3+k)*4]=h[j,a]*(g[r,j]*R[r,u]*E[u,k]+(1-g[r,j])*A[r,j,k]*(r==u))
     if a<3:P[i,i+1]=1-h[j,a]
  torch.testing.assert_close(P.sum(-1),torch.ones(24,dtype=e.dtype));s=e.new_full((24,),1/24);x=torch.randint(0,2,(1,23));lp,state,b,_=m(x);ps=[];bs=[];em=e.repeat(2,1).flatten();hz=h.repeat(2,1).flatten()
  for bit in x[0]:
   ps.append((s*em).sum());s=s*torch.where(bit.bool(),em,1-em);s=s/s.sum();bs.append((s*hz).sum());s=s@P
  torch.testing.assert_close(lp[0,:,1].exp(),torch.stack(ps));torch.testing.assert_close(b[0],torch.stack(bs));torch.testing.assert_close(state.flatten(),s)
 def test_linked_dense(self):
  m=Hierarchy(k=3,L=4,r=2,mode='linked').double();e,h,A,R,g,E=m.laws();P=e.new_zeros(24,24)
  for r in range(2):
   for j in range(3):
    for a in range(4):
     i=(r*3+j)*4+a
     for u in range(2):
      for k in range(3):P[i,(u*3+k)*4]=h[j,a]*(g[r,j]*R[r,u]*A[u,j,k]+(1-g[r,j])*A[r,j,k]*(r==u))
     if a<3:P[i,i+1]=1-h[j,a]
  torch.testing.assert_close(P.sum(-1),torch.ones(24,dtype=e.dtype));s=e.new_full((24,),1/24);x=torch.randint(0,2,(1,23));lp,state,b,_=m(x);ps=[];em=e.repeat(2,1).flatten()
  for bit in x[0]:
   ps.append((s*em).sum());s=s*torch.where(bit.bool(),em,1-em);s=s/s.sum();s=s@P
  torch.testing.assert_close(lp[0,:,1].exp(),torch.stack(ps));torch.testing.assert_close(state.flatten(),s)
 def test_stream_and_gradient(self):
  m=Hierarchy();x=torch.randint(0,2,(2,37));lp,s,b,_=m(x);y=x.clone();y[:,19:]^=1;z,_,c,_=m(y);torch.testing.assert_close(lp[:,:20],z[:,:20]);torch.testing.assert_close(b[:,:19],c[:,:19]);a=None;out=[]
  for v in x.split(7,1):l,a,*_=m(v,a);out.append(l)
  torch.testing.assert_close(lp,torch.cat(out,1));torch.testing.assert_close(s,a);(-lp.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
 def test_field(self):
  m=HierarchicalField(32,kind='joint_hier');m.gain.data.fill_(.4)
  for p in m.proj:torch.nn.init.normal_(p.weight,std=.1)
  x=torch.randint(0,2,(1,32));y,s,_,_,o=m(x);alt=x.clone();alt[:,17:]^=1;z=m(alt)[0];torch.testing.assert_close(y[:,:18],z[:,:18],atol=4e-5,rtol=4e-5);state=None;out=[]
  for b in x.split(8,1):v,state,*_=m(b,detach(state));out.append(v)
  torch.testing.assert_close(y,torch.cat(out,1),atol=4e-5,rtol=4e-5);(-y.gather(-1,x[...,None]).mean()-o.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.objects.parameters()))
if __name__=='__main__':unittest.main()
