"""v3.54: verify provenance gates without allocating a neural model.
The full-size workflow subsequently tests all trained interfaces.
"""
import inspect
import torch
from evidence_persistent353 import acquire
from evidence_newton353 import closed_loop,operator_check
from closedloop346 import closed_loop as original
from consolidated353 import choose
from evaluate349 import load_interface

def main():
    # Ensure the complete actual call signatures accept the intended arguments.
    inspect.signature(load_interface).bind(None,"checkpoint",50,"residual","hash","train")
    inspect.signature(closed_loop).bind(None,None,None,None,True,False,False)
    assert operator_check()
    g=torch.Generator().manual_seed(35401)
    z=torch.randn(2,64,generator=g)
    f=torch.randn(2,64,5,generator=g)
    x=torch.randint(0,2,(2,64),generator=g)
    a,s,_=original(z,f,x,None,True,False)
    b,t,_=closed_loop(z,f,x,None,True,False,True)
    assert torch.equal(a,b)
    assert all(torch.equal(i,j) for i,j in zip(s,t))
    lp,u,_=closed_loop(z,f,x,t,True,False,False)
    assert torch.equal(t[2],u[2]) and torch.equal(t[3],u[3])
    assert torch.equal(u[1],t[1]+64)
    y=x.clone();y[:,17:]^=1
    q,_,_=closed_loop(z,f,y,t,True,False,False)
    assert torch.equal(q[:,:18],lp[:,:18])
    # One collision slot: hypothetical tag 9 must neither evict tag 7
    # nor enter the within-block evidence sum.
    tag=torch.tensor([[[7,9,7,9,7]]]);slot=torch.zeros_like(tag)
    valid=torch.ones_like(tag,dtype=torch.bool)
    observed=torch.tensor([[[True,False,True,False,True]]])
    w=torch.ones(1,1,5,1)*observed[...,None]
    prior,state=acquire(tag,slot,valid,w,slots=1,write_valid=observed)
    assert prior.flatten().tolist()==[0,0,1,0,2]
    assert state[0].item()==7 and state[1].item()==3
    a,s=acquire(tag[:,:,:2],slot[:,:,:2],valid[:,:,:2],w[:,:,:2],slots=1,write_valid=observed[:,:,:2])
    b,t=acquire(tag[:,:,2:],slot[:,:,2:],valid[:,:,2:],w[:,:,2:],s,slots=1,write_valid=observed[:,:,2:])
    assert torch.equal(torch.cat((a,b),2),prior)
    assert all(torch.equal(i,j) for i,j in zip(t,state))
    laws=torch.randn(2,64,3,2,generator=g).log_softmax(-1)
    _,hist,_=choose(laws,x,None,True)
    p,h,w=choose(laws,x,hist,False)
    q,j,v=choose(laws,1-x,hist,False)
    assert torch.equal(h,hist) and torch.equal(j,hist)
    assert torch.equal(p,q) and torch.equal(w,v)
    assert (p.exp().sum(-1)-1).abs().max()<1e-6
    print("PROVENANCE_PREFLIGHT_PASS: signatures, Newton parity/freeze, collision isolation, split, arbitration freeze",flush=True)
if __name__=="__main__":main()
