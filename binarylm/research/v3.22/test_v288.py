import copy, io, unittest, torch
from model import Model,detach
MODES=['hybrid','adaptive','recursive','adaptive_recursive','nonlinear','joint','joint_nonlinear','innovation','attentive','attentive_innovation','tree_final','tree_banks','tree_reverse','tree_mix','tree_lsb','tied','tied_permuted','tied_cosine','tied_local','dense_tied']
class Tests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1);torch.manual_seed(288)
 def test_all_new_modes(self):
  x=torch.randint(0,256,(2,47));y=x.clone();y[:,23:]=torch.randint(0,256,(2,24))
  for mode in MODES:
   with self.subTest(mode=mode):
    m=Model(32,mode).eval()
    with torch.no_grad():
     a,s=m(x);b,_=m(y);c,t=m(x[:,:19]);d,t=m(x[:,19:],t)
    self.assertLess((a[:,:23]-b[:,:23]).abs().max().item(),4e-5)
    self.assertLess((a-torch.cat([c,d],1)).abs().max().item(),4e-5)
    m.train();z,_=m(x);z.square().mean().backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
 def test_tree_normalization(self):
  for mode in ['tree_final','tree_banks','tree_reverse','tree_mix','tree_lsb']:
   with torch.no_grad():z,_=Model(32,mode)(torch.randint(0,256,(2,32)))
   self.assertLess(z.logsumexp(-1).abs().max().item(),2e-6)
 def test_full_width(self):
  m=Model(428,'tied');z,s=m(torch.randint(0,256,(1,32)));z.square().mean().backward();self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()));print('full params',sum(p.numel() for p in m.parameters()),'state bytes',sum(t.numel()*t.element_size() for g in s[1] for t in g if torch.is_tensor(t))+s[0].numel()*s[0].element_size())
 def test_checkpoint(self):
  x=torch.randint(0,256,(2,49));m=Model(32,'tied');o=torch.optim.AdamW(m.parameters(),lr=.001)
  def step(m,o,s,j):
   o.zero_grad(set_to_none=True);z,s=m(x[:,j:j+16],s);torch.nn.functional.cross_entropy(z.flatten(0,1),x[:,j+1:j+17].flatten()).backward();o.step();return detach(s)
  s=step(m,o,None,0);f=io.BytesIO();torch.save((m.state_dict(),o.state_dict(),s),f);f.seek(0);w,op,st=torch.load(f);n=Model(32,'tied');no=torch.optim.AdamW(n.parameters(),lr=.001);n.load_state_dict(w);no.load_state_dict(op);s=step(m,o,s,16);st=step(n,no,st,16)
  def equal(a,b):
   if torch.is_tensor(a):self.assertTrue(torch.equal(a,b))
   elif isinstance(a,dict):self.assertEqual(a.keys(),b.keys());[equal(a[k],b[k]) for k in a]
   elif isinstance(a,(tuple,list)):self.assertEqual(len(a),len(b));[equal(i,j) for i,j in zip(a,b)]
   else:self.assertEqual(a,b)
  equal(m.state_dict(),n.state_dict());equal(o.state_dict(),no.state_dict());equal(s,st)
if __name__=='__main__':unittest.main()
