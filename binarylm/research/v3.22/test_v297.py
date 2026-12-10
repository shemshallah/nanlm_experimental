import unittest,torch
import torch.nn.functional as F
from edge297 import edge_field
from graph297 import GraphLattice
from symbiotic294_base import SymbioticLattice
from symbiotic293 import Fusion
from train295 import stats
from model import detach

torch.set_num_threads(1)
class Test297(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(297);self.b=torch.randint(0,2,(1,64))
 def test_reference_edge(self):
  k=F.normalize(torch.randn(2,17,6,8),dim=-1);v=F.normalize(torch.randn_like(k),dim=-1);out,s=edge_field(k,v);m=torch.zeros(2,6,6,8,8);ref=[]
  for t in range(k.shape[1]):
   q=k[:,t-1] if t>=1 else torch.zeros_like(k[:,0]);wk=k[:,t-2] if t>=2 else torch.zeros_like(k[:,0]);wv=v[:,t-1] if t>=1 else torch.zeros_like(v[:,0]);m=m*.99
   err=wv[:,:,None,:]-torch.einsum('bsr,bdsrv->bdsv',wk,m);m=m+.5*torch.einsum('bsr,bdsv->bdsrv',wk,err)
   ref.append(torch.einsum('bsr,bdsrv->bdsv',q,m))
  torch.testing.assert_close(out,torch.stack(ref,1),atol=2e-6,rtol=2e-6);torch.testing.assert_close(s[-1],m,atol=2e-6,rtol=2e-6)
 def test_edge_split_and_past(self):
  k=F.normalize(torch.randn(1,21,6,8),dim=-1);v=F.normalize(torch.randn_like(k),dim=-1);out,s=edge_field(k,v);a,s=edge_field(k[:,:7],v[:,:7]);b,s=edge_field(k[:,7:],v[:,7:],s);torch.testing.assert_close(out,torch.cat((a,b),1),atol=2e-6,rtol=2e-6)
  k2=k.clone();v2=v.clone();k2[:,10:]=-k2[:,10:];v2[:,10:]=-v2[:,10:];o,_=edge_field(k2,v2);torch.testing.assert_close(out[:,:11],o[:,:11],atol=2e-6,rtol=2e-6)
 def test_parent(self):
  torch.manual_seed(297);m=SymbioticLattice(32,8);torch.manual_seed(297);g=GraphLattice(32);torch.testing.assert_close(m(self.b)[0],g(self.b)[0],atol=0,rtol=0)
 def test_causal_and_split(self):
  for p in ('fixed','dynamic','wrong','cycle','cycle_self','cycle_fixed','edge','edge_wrong'):
   with self.subTest(policy=p):
    m=GraphLattice(32,policy=p).eval();v=self.b.clone();v[:,29:]=1-v[:,29:];n,s,e,k=m(self.b);q,_,_,_=m(v);torch.testing.assert_close(n[:,:30],q[:,:30],atol=5e-5,rtol=5e-5);a,s,_,_=m(self.b[:,:24]);b,_,_,_=m(self.b[:,24:],s);torch.testing.assert_close(n,torch.cat((a,b),1),atol=5e-5,rtol=5e-5)
 def test_gradient(self):
  for p in ('dynamic','cycle','edge'):
   m=GraphLattice(32,policy=p);n,s,e,k=m(self.b);(-n.gather(-1,self.b[...,None]).mean()).backward();self.assertTrue(all(b.qkv.weight.grad is not None and torch.isfinite(b.qkv.weight.grad).all() and b.qkv.weight.grad.abs().sum()>0 for b in m.core.banks));self.assertGreater(m.core.qedge.weight.grad.abs().sum().item(),0);self.assertGreater(m.core.kedge.weight.grad.abs().sum().item(),0)
 def test_full_width_fusion(self):
  m=GraphLattice(428,policy='edge');b=self.b[:,:32];n,s,e,k=m(b);p=Fusion('full',16).forward(n,b,stats(b.numpy(),'joint_literal'),k);(-p.gather(-1,b[...,None]).mean()-n.gather(-1,b[...,None]).mean()).backward();self.assertEqual(sum(t.numel() for t in m.parameters()),10036470);self.assertTrue(all(torch.isfinite(t.grad).all() for t in m.parameters() if t.grad is not None))
if __name__=='__main__':unittest.main()
