import torch, pytest
from field320 import GrowthField
from associative322 import widen_address,expand_addresses
from model import detach

def field():
 torch.manual_seed(322);return GrowthField(32,kind='base')
@pytest.mark.parametrize('policy',['seeded','noise','zero'])
def test_carried_parity(policy):
 m=field();x=torch.randint(2,(2,64));
 with torch.no_grad():
  _,s,*_=m(x[:,:16]);a,sa,*_=m(x[:,16:],s);ns=expand_addresses(m,s,32,policy=policy);b,sb,*_=m(x[:,16:],ns);torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
  for before,after in zip(sa[0][2][1],sb[0][2][1]):
   torch.testing.assert_close(before[2],after[2][...,:4,:],atol=3e-5,rtol=3e-5)
   torch.testing.assert_close(before[0],after[0][...,:4],atol=1e-5,rtol=1e-5)
@pytest.mark.parametrize('policy',['seeded','noise','zero'])
def test_gradient(policy):
 m=field();b=m.core.banks[0];x=torch.randn(2,12,32);_,s=b(x,None);s=detach(s);s=widen_address(b,s,32,policy=policy);z,_=b(torch.randn(2,10,32),s);z.square().mean().backward();g=b.qkv.weight.grad[:32].reshape(4,8,32)[:,4:];assert torch.isfinite(g).all();assert (g.abs().max()>1e-8) == (policy!='zero')

def test_optimizer_and_repeat():
 m=field();opt=torch.optim.AdamW(m.parameters());x=torch.randint(2,(1,24));n,s,*_=m(x);(-n.gather(-1,x[...,None]).mean()).backward();opt.step();opt.zero_grad();s=detach(s);b=m.core.banks[0];old=b.qkv.weight;mom=opt.state[old]['exp_avg'].clone();s=expand_addresses(m,s,32,opt);new=b.qkv.weight;ix=torch.cat(((torch.arange(4)[None,:]+8*torch.arange(4)[:,None]).flatten(),torch.arange(32)+32));torch.testing.assert_close(opt.state[new]['exp_avg'][ix],mom);assert old not in opt.state;assert opt.state[new]['step']==1
 n,s,*_=m(x,s);(-n.gather(-1,x[...,None]).mean()).backward();opt.step();opt.zero_grad();s=detach(s);a,*_=m(x,s);s=expand_addresses(m,s,48,opt);c,*_=m(x,s);torch.testing.assert_close(a,c,atol=1e-5,rtol=1e-5)

def test_causality_chunking():
 m=field();x=torch.randint(2,(1,64));_,s,*_=m(x[:,:16]);s=expand_addresses(m,detach(s),32);a,*_=m(x[:,16:],s);b,t,*_=m(x[:,16:32],s);c,*_=m(x[:,32:],t);torch.testing.assert_close(a,torch.cat((b,c),1),atol=2e-5,rtol=2e-5);z=x[:,16:].clone();z[:,24:]^=1;d,*_=m(z,s);torch.testing.assert_close(a[:,:24],d[:,:24],atol=2e-5,rtol=2e-5)

@pytest.mark.parametrize('policy',['duplicate','paired_memory','paired_noise'])
def test_isometric(policy):
 m=field();x=torch.randint(2,(2,64));
 with torch.no_grad():
  _,s,*_=m(x[:,:16]);a,sa,*_=m(x[:,16:],s);ns=expand_addresses(m,s,32,policy=policy);b,sb,*_=m(x[:,16:],ns);torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
  for before,after in zip(sa[0][2][1],sb[0][2][1]):
   torch.testing.assert_close(before[2],(after[2][...,:4,:]+after[2][...,4:,:])*(.5**.5),atol=3e-5,rtol=3e-5)
 b=m.core.banks[0];z,_=b(torch.randn(2,8,32),ns[0][2][1][0]);z.square().mean().backward();g=b.qkv.weight.grad[:32].reshape(4,8,32);assert ((g[:,:4]-g[:,4:]).abs().max()>1e-8)==(policy!='duplicate')
