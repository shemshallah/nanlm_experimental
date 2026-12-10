import unittest,itertools,numpy as np,torch
from segment314 import prior,fit,expected,forecast,Online,filter_bits
from transition314 import Markov,OnlineMarkov
from field314 import Structural
from robust314 import Robust
from discovery313 import Discovered
from model import detach

class Segmentation(unittest.TestCase):
 def test_exact_censored_enumeration(self):
  L=3;w=prior(L);w[4]*=3;w/=w.sum();x=np.array([0,1,0,1,1]);c,ll=expected(x,w,L)
  ct=np.zeros_like(w);total=0.
  def walk(t,prob,counts):
   nonlocal total,ct
   for code in range(2,len(w)):
    word=bin(code)[3:];n=len(word);m=min(n,len(x)-t)
    if word[:m]!=''.join(map(str,x[t:t+m])):continue
    p=prob*w[code];z=counts.copy();z[code]+=1
    if t+n>=len(x):total+=p;ct+=p*z
    else:walk(t+n,p,z)
  walk(0,1.,np.zeros_like(w));np.testing.assert_allclose(c,ct/total,atol=1e-11);self.assertAlmostEqual(ll,np.log(total),places=11)
  p,b=forecast(x,w,L);self.assertAlmostEqual(np.log(np.where(x,p,1-p)).sum(),ll,places=11)
 def test_em_likelihood(self):
  rng=np.random.default_rng(4);x=rng.integers(0,2,300);w,tr=fit(x,4,12,0);self.assertTrue(np.min(np.diff(tr))>=-1e-7);self.assertAlmostEqual(w.sum(),1.)
 def test_markov_exact_hmm(self):
  w=prior(3);m=Markov(w,5);x=np.array([0,1,1,0,1]);a=m.initial.copy();S=len(a);A=np.zeros((S,S))
  for i,n in enumerate(m.nxt):
   if n>=0:A[i,n]=1
  for i,s in enumerate(m.last):A[s,m.first]=m.A[i]
  out=[]
  for bit in x:
   out.append(a[m.emit==1].sum());a=(a*(m.emit==bit))@A;a/=a.sum()
  p,b=m.run(x);np.testing.assert_allclose(p,out,atol=1e-12);np.testing.assert_allclose(m.state,a,atol=1e-12)
 def test_soft_emission(self):
  x=np.random.default_rng(9).integers(0,2,128);w=prior(4);a=Markov(w,8);b=Robust(w,8,0.);p,q=a.run(x);r,s=b.run(x);np.testing.assert_allclose(p,r,atol=1e-12);np.testing.assert_allclose(q,s,atol=1e-12)
  c=Robust(w,8,.02);c.fit(x,5);self.assertTrue(.00001<=c.eps<=.25);np.testing.assert_allclose(c.A.sum(1),1.,atol=1e-12)
 def test_online_causality_and_chunking(self):
  rng=np.random.default_rng(4);x=rng.integers(0,2,173);alt=x.copy();alt[83:]^=1
  for fn in (lambda:Online(L=4,interval=32,window=96,iterations=3),lambda:OnlineMarkov(L=4,interval=32,window=96),lambda:OnlineMarkov(L=4,interval=32,window=96,mode="robust")):
   with self.subTest(fn=fn):
    a,b=fn().run(x);c,d=fn().run(alt);np.testing.assert_allclose(a[:84],c[:84],atol=1e-12);np.testing.assert_allclose(b[:83],d[:83],atol=1e-12)
    m=fn();r=[m.run(z) for z in (x[:11],x[11:64],x[64:65],x[65:])];np.testing.assert_allclose(a,np.concatenate([z[0] for z in r]),atol=1e-12);np.testing.assert_allclose(b,np.concatenate([z[1] for z in r]),atol=1e-12);self.assertTrue(np.all(np.isfinite(a)))
 def test_field_zero_and_causal(self):
  torch.set_num_threads(1);x=torch.randint(0,2,(1,32));f=torch.randn(1,32,2);torch.manual_seed(7);m=Structural(32,inject='all');torch.manual_seed(7);p=Discovered(32);y=m(x,features=f)[0];torch.testing.assert_close(y,p(x)[0],atol=0,rtol=0)
  for a in m.structural:torch.nn.init.normal_(a.weight,std=.1)
  y=m(x,features=f)[0];x2=x.clone();x2[:,13:]^=1;f2=f.clone();f2[:,13:]*=-1;z=m(x2,features=f2)[0];torch.testing.assert_close(y[:,:14],z[:,:14],atol=3e-5,rtol=3e-5);s=None;out=[]
  for a,b in zip(x.split(8,1),f.split(8,1)):v,s,*_=m(a,detach(s),b);out.append(v)
  torch.testing.assert_close(y,torch.cat(out,1),atol=3e-5,rtol=3e-5);(-y.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(a.grad is not None and a.grad.isfinite().all() for a in m.parameters()))
if __name__=='__main__':unittest.main()
