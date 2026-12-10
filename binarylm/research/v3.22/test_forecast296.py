import unittest,torch
from forecast296 import ForecastLattice

torch.set_num_threads(1)
class TestForecast296(unittest.TestCase):
 def setUp(self):
  torch.manual_seed(296);self.b=torch.randint(0,2,(1,64))
 def test_zero_gain_parent(self):
  m=ForecastLattice(32,mode='branch');n,_,_,_,_=m(self.b);m.forecast_mode='forecast';p,_,_,_,_=m(self.b);torch.testing.assert_close(n,p,atol=3e-6,rtol=3e-6)
 def test_causal_and_split(self):
  for mode in ('forecast','wrong'):
   m=ForecastLattice(32,mode=mode).eval();m.forecast_gain.data.fill_(.4);n,s,_,_,_=m(self.b);v=self.b.clone();v[:,27:]=1-v[:,27:];p,_,_,_,_=m(v);torch.testing.assert_close(n[:,:28],p[:,:28],atol=5e-5,rtol=5e-5);a,s,_,_,_=m(self.b[:,:24]);b,_,_,_,_=m(self.b[:,24:],s);torch.testing.assert_close(n,torch.cat((a,b),1),atol=5e-5,rtol=5e-5)
 def test_exact_conditioning(self):
  m=ForecastLattice(32,mode='forecast');m.forecast_gain.data.copy_(torch.tensor([.2,.3,-.1]));n,_,_,_,law=m(self.b);root=m.forecast_root
  for t in range(1,64):
   odds=root[0,t,1]-root[0,t,0];base=odds.clone()
   for age in range(1,min(t,3)+1):
    p=0
    for bit in self.b[0,t-age:t]:p=p*2+int(bit)
    rest=2**(4-age-1);a=(2*p)*rest;x=law[0,t-age,a:a+rest].logsumexp(-1);y=law[0,t-age,a+rest:a+2*rest].logsumexp(-1);odds=odds+m.forecast_gain[age-1].tanh()*((y-x).clamp(-8,8)-base)
   torch.testing.assert_close(n[0,t,1]-n[0,t,0],odds,atol=3e-6,rtol=3e-6)
  (-n.gather(-1,self.b[...,None]).mean()).backward();self.assertGreater(m.forecast_gain.grad.abs().sum().item(),0.)
if __name__=='__main__':unittest.main()
