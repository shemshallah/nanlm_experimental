import math,io,unittest,torch
import torch.nn.functional as F
from bit_lattice import BitLattice,tree,detach
from multiscale_bits import MultiLattice,phase_filter
from model import Model
from event_bits import EventBits,affine_scan

torch.set_num_threads(1)
class Tests(unittest.TestCase):
    def test_tree_factorization(self):
        torch.manual_seed(1);z=torch.randn(3,256);lp=tree(z);y=torch.arange(256)
        s=torch.zeros(3,256)
        for d in range(8):
            prefix=y>>(8-d);bit=(y>>(7-d))&1;s+=lp[:,2**d-1+prefix,bit]
        torch.testing.assert_close(s,F.log_softmax(z,-1),atol=2e-6,rtol=1e-6)
    def test_causality_streaming(self):
        torch.manual_seed(2);x=torch.randint(0,2,(2,64));changed=x.clone();changed[:,37:]=1-changed[:,37:]
        for cls,mode in [(BitLattice,'rolling'),(BitLattice,'lattice'),(MultiLattice,'lattice_aux'),(MultiLattice,'multiscale'),(MultiLattice,'hmm_aux'),(MultiLattice,'hmm_multi')]:
            with self.subTest(mode=mode):
                model=cls(16,mode).eval()
                with torch.no_grad():
                    a,s,_=model(x);b,_,_=model(changed);c,ss,_=model(x[:,:32]);d,_,_=model(x[:,32:],ss)
                # Prediction at t=37 may depend on bits <37 only.
                torch.testing.assert_close(a[:,:38],b[:,:38],atol=2e-5,rtol=2e-5)
                torch.testing.assert_close(a,torch.cat((c,d),1),atol=3e-5,rtol=3e-5)
                torch.testing.assert_close(a.exp().sum(-1),torch.ones_like(a[...,0]),atol=3e-6,rtol=3e-6)
    def test_oracle_byte_parity(self):
        torch.manual_seed(3);model=MultiLattice(16,'oracle').eval();v=torch.randint(0,256,(2,8));bits=((v[...,None]>>torch.arange(7,-1,-1))&1).flatten(1)
        with torch.no_grad():
            lp,_,_=model(bits,oracle=torch.full((2,),7));z,_=model.core(v[:,:-1]);observed=lp.gather(-1,bits[...,None]).squeeze(-1).reshape(2,8,8).sum(-1)
        torch.testing.assert_close(observed[:,1:],z.log_softmax(-1).gather(-1,v[:,1:,None]).squeeze(-1),atol=3e-5,rtol=1e-5)
    def test_parallel_filter(self):
        torch.manual_seed(4);obs=torch.randn(2,8,137).sigmoid().log();base=torch.full((1,8,1),-math.log(8));prior=torch.randn(2,8).softmax(-1)
        lp,last=phase_filter(obs,prior,base,.02);p=prior;out=[]
        for i in range(obs.shape[-1]):
            out.append(p);p=p*obs[:,:,i].exp();p=.98*p/p.sum(-1,keepdim=True)+.02/8
        torch.testing.assert_close(lp.exp(),torch.stack(out,-1),atol=2e-6,rtol=2e-6);torch.testing.assert_close(last,p,atol=2e-6,rtol=2e-6)
    def test_gradients(self):
        torch.manual_seed(5);x=torch.randint(0,2,(2,32))
        for mode in ['lattice_aux','multiscale','hmm_aux','hmm_multi']:
            with self.subTest(mode=mode):
                m=MultiLattice(16,mode);p,_,_=m(x);(-p.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters()))
    def test_resume(self):
        torch.manual_seed(6);x=torch.randint(0,2,(2,64));a=MultiLattice(16,'lattice_aux');oa=torch.optim.AdamW(a.parameters());s=None
        def step(m,o,b,s):
            o.zero_grad(set_to_none=True);p,s,_=m(b,s);(-p.gather(-1,b[...,None]).mean()).backward();o.step();return detach(s)
        s=step(a,oa,x[:,:32],s);f=io.BytesIO();torch.save((a.state_dict(),oa.state_dict(),s),f);f.seek(0);weights,opt,state=torch.load(f,weights_only=True);b=MultiLattice(16,'lattice_aux');ob=torch.optim.AdamW(b.parameters());b.load_state_dict(weights);ob.load_state_dict(opt)
        s=step(a,oa,x[:,32:],s);state=step(b,ob,x[:,32:],state)
        for p,q in zip(a.parameters(),b.parameters()):self.assertTrue(torch.equal(p,q))
        def equal(u,v):
            if torch.is_tensor(u):self.assertTrue(torch.equal(u,v))
            elif isinstance(u,(list,tuple)):
                for i,j in zip(u,v):equal(i,j)
            elif isinstance(u,dict):
                for k in u:equal(u[k],v[k])
            else:self.assertEqual(u,v)
        equal(s,state);equal(oa.state_dict(),ob.state_dict())
    def test_event_scan(self):
        torch.manual_seed(8);x=torch.randn(2,37,8);g=torch.rand_like(x);s=torch.randn(2,8);ref=[];a=s
        for i in range(x.shape[1]):a=(1-g[:,i])*a+g[:,i]*x[:,i];ref.append(a)
        torch.testing.assert_close(affine_scan(x,g,s),torch.stack(ref,1),atol=2e-6,rtol=2e-6)
    def test_event_causality(self):
        torch.manual_seed(9);x=torch.randint(0,2,(2,64));y=x.clone();y[:,37:]=1-y[:,37:]
        for mode in ['events_raw','events_multirate','events_fixed','events_learned']:
            with self.subTest(mode=mode):
                m=EventBits(16,mode);a,_,_=m(x);b,_,_=m(y);c,s,_=m(x[:,:32]);d,_,_=m(x[:,32:],s)
                torch.testing.assert_close(a[:,:38],b[:,:38],atol=3e-5,rtol=3e-5)
                torch.testing.assert_close(a,torch.cat((c,d),1),atol=3e-5,rtol=3e-5)
                (-a.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
    def test_full_width(self):
        torch.manual_seed(7);m=MultiLattice(428,'lattice_aux');x=torch.randint(0,2,(1,16));p,s,_=m(x);(-p.gather(-1,x[...,None]).mean()).backward();self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters()))
        def nbytes(z):
            if torch.is_tensor(z):return z.numel()*z.element_size()
            if isinstance(z,(list,tuple)):return sum(map(nbytes,z))
            return 0
        print('FULL_WIDTH',sum(v.numel() for v in m.parameters()),'STATE_BYTES',nbytes(s))
if __name__=='__main__':unittest.main()
