import unittest,torch, numpy as np,copy
import torch.nn.functional as F
from reciprocal294 import Trajectory,future_loss,SymbioticLattice
from projection294 import ProjectedLattice
from directional294 import Delta,Directional
from ridge294 import ridge_block,RidgeLattice
from conditional294 import Conditional
from train294 import stats
from model import detach

torch.set_num_threads(1)
class Test294(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(294);self.b=torch.randint(0,2,(1,64));self.k=F.normalize(torch.randn(1,64,9),dim=-1);self.n=F.log_softmax(torch.randn(1,64,2),-1)
 def test_trajectory_prefix_and_split(self):
  k=self.k.clone().requires_grad_();l,p=Trajectory(4,19).run(k,self.b);v=self.b.clone();v[:,29:]=1-v[:,29:];r,q=Trajectory(4,19).run(k,v);torch.testing.assert_close(p[:,:30],q[:,:30],atol=0,rtol=0)
  t=Trajectory(4,19);a,x=t.run(k[:,:21],self.b[:,:21]);b,y=t.run(k[:,21:],self.b[:,21:]);torch.testing.assert_close(p,torch.cat((x,y),1),atol=2e-6,rtol=2e-6);torch.testing.assert_close(p.sum(-1),torch.ones_like(l));future_loss(p,self.b,4).backward();self.assertGreater(float(k.grad.abs().sum()),0.)
 def test_gradient_and_isolation(self):
  m=SymbioticLattice(32,4,learn_keys=True);n,s,e,k=m(self.b);_,p=Trajectory(4,32).run(k,self.b);future_loss(p,self.b,4).backward();self.assertTrue(all(any(t.grad is not None and t.grad.abs().sum()>0 for t in b.parameters()) for b in m.core.banks))
  m=ProjectedLattice(32,4,'isolated');n,s,e,k=m(self.b);_,p=Trajectory(4,32).run(k,self.b);future_loss(p,self.b,4).backward();self.assertTrue(all(t.grad is None for t in m.core.parameters()));self.assertTrue(all(t.weight.grad is not None and t.weight.grad.abs().sum()>0 for t in m.proj))
 def test_delta_reference(self):
  d=Delta(.999,.5);out=d.run(self.k,self.b,self.n);S=torch.zeros(1,9,2);ys=[]
  for t in range(64):
   S=S*.999;k=self.k[:,t];v=(k[:,None]@S).squeeze(1);ys.append(torch.stack(((4*v[:,0]).clamp(-6,6),torch.logit((.5+v[:,1]).clamp(.005,.995))),-1));target=torch.stack((self.b[:,t].float()-self.n[:,t,1].exp(),self.b[:,t].float()-.5),-1);S+=.5*k[:,:,None]*(target-v)[:,None,:]
  torch.testing.assert_close(out,torch.stack(ys,1),atol=3e-5,rtol=3e-5);torch.testing.assert_close(S,d.S,atol=3e-6,rtol=3e-6);d=Delta();x=d.run(self.k[:,:17],self.b[:,:17],self.n[:,:17]);y=d.run(self.k[:,17:],self.b[:,17:],self.n[:,17:]);torch.testing.assert_close(out,torch.cat((x,y),1),atol=3e-5,rtol=3e-5)
 def test_ridge_reference(self):
  q=F.normalize(torch.randn(2,4,25,7,dtype=torch.float64),dim=-1);k=F.normalize(torch.randn_like(q),dim=-1);v=torch.randn_like(q);S=torch.randn(2,4,7,7,dtype=q.dtype)*.1;P=torch.eye(7,dtype=q.dtype).expand(2,4,7,7).clone();decay=q.new_tensor([.99,.999,.9999,1.]);r,s,p=ridge_block(q,k,v,S,P,decay);ys=[]
  for i in range(25):
   pk=(P@k[:,:,i,:,None]);g=pk/(decay[None,:,None,None]+k[:,:,i,None,:]@pk);S=S+g@(v[:,:,i,None,:]-k[:,:,i,None,:]@S);P=(P-g@pk.transpose(-1,-2))/decay[None,:,None,None];ys.append((q[:,:,i,None,:]@S).squeeze(-2))
  torch.testing.assert_close(r,torch.stack(ys,2),atol=1e-10,rtol=1e-10);torch.testing.assert_close(s,S,atol=1e-10,rtol=1e-10);torch.testing.assert_close(p,P,atol=1e-10,rtol=1e-10)
 def test_ridge_lattice_causal_split(self):
  m=RidgeLattice(32,4,'ridge_last').eval();n,s,e,k=m(self.b);v=self.b.clone();v[:,29:]=1-v[:,29:];q,_,_,_=m(v);torch.testing.assert_close(n[:,:30],q[:,:30],atol=3e-5,rtol=3e-5);a,s,_,_=m(self.b[:,:24]);b,_,_,_=m(self.b[:,24:],s);torch.testing.assert_close(n,torch.cat((a,b),1),atol=3e-5,rtol=3e-5)
 def test_fused_directional(self):
  c=stats(self.b.numpy(),'joint_literal');k=self.k.clone().requires_grad_();n=self.n.clone().requires_grad_();f=Directional(16,True);p=f.forward(n,self.b,c,k);v=self.b.clone();v[:,29:]=1-v[:,29:];q=Directional(16,True).forward(n,v,stats(v.numpy(),'joint_literal'),k);torch.testing.assert_close(p[:,:30],q[:,:30],atol=3e-5,rtol=3e-5);f=Directional(16,True);a=f.forward(n[:,:19],self.b[:,:19],c[:,:19],k[:,:19]);b=f.forward(n[:,19:],self.b[:,19:],c[:,19:],k[:,19:]);torch.testing.assert_close(p,torch.cat((a,b),1),atol=3e-5,rtol=3e-5);(-p.gather(-1,self.b[...,None]).mean()).backward();self.assertGreater(float(k.grad.abs().sum()),0.);self.assertGreater(float(n.grad.abs().sum()),0.)
 def test_conditional_stream(self):
  c=stats(self.b.numpy(),'joint_literal')
  for mode in range(4):
   f=Conditional(mode=mode);p=f.forward(self.n,self.b,c,self.k);f=Conditional(mode=mode);a=f.forward(self.n[:,:19],self.b[:,:19],c[:,:19],self.k[:,:19]);b=f.forward(self.n[:,19:],self.b[:,19:],c[:,19:],self.k[:,19:]);torch.testing.assert_close(p,torch.cat((a,b),1),atol=1e-6,rtol=1e-6)
 def test_full_width(self):
  m=RidgeLattice(428,4,'ridge_last');b=self.b[:,:16];n,s,e,k=m(b);lp=Directional(16,True).forward(n,b,stats(b.numpy(),'joint_literal'),k);(-lp.gather(-1,b[...,None]).mean()).backward();self.assertEqual(sum(t.numel() for t in m.parameters()),10029580);self.assertTrue(all(torch.isfinite(t.grad).all() for t in m.parameters() if t.grad is not None))
if __name__=='__main__':unittest.main()
