import itertools,unittest,torch
from manifold319 import Manifold
from field319 import ManifoldField
from model import detach

class ManifoldTests(unittest.TestCase):
 def setUp(self):torch.manual_seed(319);torch.set_num_threads(1)
 def test_probability_closure(self):
  for mode in ('shift','anchor','anchorprob','random','fixed','emission','anchorstatic'):
   m=Manifold(8,mode).double();s=m.start(1);A=m.operators()
   self.assertTrue((A>=0).all());torch.testing.assert_close(A.sum((0,2)),torch.ones(8,dtype=torch.double))
   probs=[]
   for seq in itertools.product(range(2),repeat=5):
    x=torch.tensor([seq]);lp,*_=m(x,s);p=m.prefix_prob(s,seq);torch.testing.assert_close(lp.gather(-1,x[...,None]).sum().exp(),p.squeeze());probs.append(p)
   torch.testing.assert_close(torch.stack(probs).sum(),torch.tensor(1.,dtype=torch.double))
 def test_conditioning_long(self):
  m=Manifold(64,'anchorprob').double();s=m.start(1);A=m.operators();b=1
  _,post,*_=m(torch.tensor([[b]]),s)
  seq=torch.randint(0,2,(128,)).tolist();p=m.prefix_prob(s,[b]+seq);q=m.prefix_prob(post,seq)*m.prefix_prob(s,[b]);torch.testing.assert_close(p.log(),q.log(),rtol=1e-11,atol=1e-11)
 def test_tree_and_gradients(self):
  for mode in ('shift','anchor','anchorprob'):
   m=Manifold(16,mode).double();x=torch.randint(0,2,(3,37));lp,s,*_=m(x);a=lp.gather(-1,x[...,None]).sum();b,t=m.block_logprob(x);torch.testing.assert_close(a,b.sum());torch.testing.assert_close(s,t)
   ps=[p for n,p in m.named_parameters() if n!='emb'];g1=torch.autograd.grad(a,ps);g2=torch.autograd.grad(b.sum(),ps)
   for u,v in zip(g1,g2):torch.testing.assert_close(u,v,atol=1e-10,rtol=1e-8)
 def test_stream(self):
  for mode in ('shift','anchor','anchorprob'):
   m=Manifold(16,mode);x=torch.randint(0,2,(2,41));p,s,*_=m(x);state=None;out=[]
   for z in x.split(7,1):v,state,*_=m(z,state);out.append(v)
   torch.testing.assert_close(p,torch.cat(out,1));torch.testing.assert_close(s,state);alt=x.clone();alt[:,18:]^=1;torch.testing.assert_close(p[:,:19],m(alt)[0][:,:19])
 def test_field(self):
  m=ManifoldField(32,kind='joint_manifold_prob32');m.gain.data.fill_(.4)
  for p in m.proj:torch.nn.init.normal_(p.weight,std=.1)
  x=torch.randint(0,2,(1,32));n,s,_,_,o=m(x);alt=x.clone();alt[:,17:]^=1;torch.testing.assert_close(n[:,:18],m(alt)[0][:,:18],atol=5e-5,rtol=5e-5);state=None;out=[]
  for z in x.split(8,1):v,state,*_=m(z,detach(state));out.append(v)
  torch.testing.assert_close(n,torch.cat(out,1),atol=5e-5,rtol=5e-5);(-n.gather(-1,x[...,None]).mean()-o.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.objects.parameters()))
 def test_parent(self):
  from field318 import ClosureField
  torch.manual_seed(123);a=ClosureField(32,kind='base');torch.manual_seed(123);b=ManifoldField(32,kind='base');x=torch.randint(0,2,(1,32));torch.testing.assert_close(a(x)[0],b(x)[0],rtol=0,atol=0)
if __name__=='__main__':unittest.main()
