import torch
from model import Bank,detach
from field320 import GrowthField
from differentiate321 import widen_ff,expand_field

def test_exact_and_differentiated():
 torch.manual_seed(321);b=Bank(16).double();x=torch.randn(2,7,16,dtype=torch.double);y=b.ff(x);widen_ff(b.ff,64);z=b.ff(x);torch.testing.assert_close(y,z,rtol=1e-12,atol=1e-12);z.square().mean().backward();g=b.ff[1].weight.grad[32:];assert g.abs().max()>1e-6;torch.testing.assert_close(g[::2],-g[1::2]);assert not torch.equal(g[::2],g[1::2])

def test_moments():
 b=Bank(16);o=torch.optim.AdamW(b.parameters());b.ff(torch.randn(2,16)).sum().backward();o.step();o.zero_grad();p=b.ff[1].weight;old=o.state[p]['exp_avg'].clone();bias=b.ff[3].bias;widen_ff(b.ff,64,opt=o);q=b.ff[1].weight;assert p not in o.state and bias is b.ff[3].bias;torch.testing.assert_close(o.state[q]['exp_avg'][:32],old);assert o.state[q]['exp_avg'][32:].count_nonzero()==0;assert o.state[q]['step']==1;assert all(p is not z for group in o.param_groups for z in group['params']);b.ff(torch.randn(2,16)).sum().backward();o.step();assert o.state[q]['step']==2

def test_carried_field():
 torch.manual_seed(322);m=GrowthField(32,kind='joint');x=torch.randint(2,(1,48));m.gain.data.fill_(.3)
 with torch.no_grad():
  _,s,*_=m(x[:,:16]);a,sa,*_=m(x[:,16:],s);expand_field(m,128);b,sb,*_=m(x[:,16:],s);torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-5)
  def check(a,b):
   if torch.is_tensor(a):torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-5)
   elif isinstance(a,(tuple,list)):
    for i,j in zip(a,b):check(i,j)
  check(sa,sb)

def test_zero_control():
 b=Bank(16).double();x=torch.randn(2,16,dtype=torch.double);y=b.ff(x);widen_ff(b.ff,64,'zero');z=b.ff(x);torch.testing.assert_close(y,z);z.sum().backward();assert b.ff[1].weight.grad[32:].count_nonzero()==0

def test_repeated_damped_growth():
 b=Bank(16).double();x=torch.randn(2,16,dtype=torch.double);widen_ff(b.ff,64,gain=.25);b.ff[1].weight.data[32:].add_(torch.randn_like(b.ff[1].weight[32:])*.05);y=b.ff(x);widen_ff(b.ff,96,gain=.1);torch.testing.assert_close(y,b.ff(x),rtol=1e-12,atol=1e-12);assert (b.ff[2].gain[32:64]==.25).all()
