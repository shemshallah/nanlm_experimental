import torch,pytest
from growth320 import Growing,lift
from field320 import GrowthField
from model import detach
@pytest.mark.parametrize('route',['uniform','bit','random'])
def test_exact_split(route):
 torch.manual_seed(320);m=Growing().double();x=torch.randint(2,(3,83));lp,s,u,ids=m(x[:,:17]);n,p,w=m.split([0,2,4,7],routing=route);a,sa,ua,ia=m(x[:,17:],s);b,sb,ub,ib=n(x[:,17:],lift(s,p,w));torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12);torch.testing.assert_close(ua,ub,atol=1e-12,rtol=1e-12);torch.testing.assert_close(ia@m.emb,ib@n.emb,atol=1e-12,rtol=1e-12);torch.testing.assert_close(sa,torch.zeros_like(sa).scatter_add(-1,p.expand(3,-1),sb),atol=1e-12,rtol=1e-12);torch.testing.assert_close(m.prefix_prob(s,[0,1]*64),n.prefix_prob(lift(s,p,w),[0,1]*64),atol=1e-40,rtol=1e-10)
def test_specialization():
 torch.manual_seed(321);m=Growing().double();n,p,w=m.split([0,1],routing='random');x=torch.randint(2,(3,64));lp,*_=n(x);loss=-lp.gather(-1,x[...,None]).mean();loss.backward();assert (n.logits.grad[0]-n.logits.grad[8]).abs().max()>1e-7

def test_field_growth():
 torch.manual_seed(322);m=GrowthField(32,kind='joint_growth_routed');x=torch.randint(2,(1,32));opt=torch.optim.AdamW([dict(params=[p for name,p in m.named_parameters() if not name.startswith('objects.')]),dict(params=m.objects.parameters())]);m.gain.data.fill_(.3)
 for p in m.proj.parameters():p.data.normal_(0,.01)
 with torch.no_grad():
  _,s,*_=m(x[:,:16]);a,*_=m(x[:,16:],s);s=m.expand(x[:,:16],s,opt,12);b,*_=m(x[:,16:],s);torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-5)
 lp,*_=m(x);loss=-lp.gather(-1,x[...,None]).mean();opt.zero_grad();loss.backward();opt.step();assert m.objects.logits.grad is not None and torch.isfinite(m.objects.logits).all()
