"""Raw178 isolated prefix-transport kernel audit (CPU, synthetic inputs).
Cache the cumulative lexical distribution at boundary updates only.
Not a trained model benchmark; independent of Raw175's active workflow.
"""
import json,time,statistics
import torch
import torch.nn.functional as F

def uncached(q, lo, hi):
    c=F.pad(q.cumsum(-1),(1,0))
    return (c.gather(-1,hi)-c.gather(-1,lo)).clamp_min(0.),1-q.sum(-1)

def cache(q):
    return F.pad(q.cumsum(-1),(1,0))

def cached(c,lo,hi):
    return (c.gather(-1,hi)-c.gather(-1,lo)).clamp_min(0.),1-c[...,-1]

def law(mass,escape,native,evidence):
    prefix=mass.sum(-1)
    weight=torch.sigmoid(prefix.clamp_min(1e-300).log()-escape.clamp_min(1e-15).log()-evidence)
    weight=torch.where(prefix>0,weight,0.)
    word=mass/prefix.clamp_min(1e-300)[...,None]
    return (1-weight[...,None])*native+weight[...,None]*word

def tests():
    torch.manual_seed(178)
    q=torch.rand(4,8192,dtype=torch.float64);q=q/q.sum(-1,keepdim=True)*.37
    # Partition one lexical prefix into its 53 possible emission categories.
    cuts=torch.sort(torch.randint(0,8193,(4,54)),dim=-1).values
    lo,hi=cuts[:,:-1],cuts[:,1:]
    native=torch.rand(4,53,dtype=torch.float64).softmax(-1)
    evidence=torch.randn(4,dtype=torch.float64)-4
    a,b=uncached(q,lo,hi);c,d=cached(cache(q),lo,hi)
    torch.testing.assert_close(a,c,rtol=0,atol=0)
    torch.testing.assert_close(b,d,rtol=1e-13,atol=1e-13)
    pa,pb=law(a,b,native,evidence),law(c,d,native,evidence)
    torch.testing.assert_close(pa,pb,rtol=1e-13,atol=1e-13)
    torch.testing.assert_close(pb.sum(-1),torch.ones(4,dtype=torch.float64),rtol=1e-13,atol=1e-13)
    # Empty prefix/OOV must return exactly the native law.
    v,e=cached(cache(q),lo,lo)
    assert torch.equal(law(v,e,native,evidence),native)
    # Compare derivatives including repeated uses of a cached prefix.
    a=q.clone().requires_grad_();b=q.clone().requires_grad_()
    ta=tb=0
    cb=cache(b)
    for shift in range(5):
        x=lo.roll(shift,-1);y=hi.roll(shift,-1)
        p=law(*uncached(a,x,y),native,evidence)
        r=law(*cached(cb,x,y),native,evidence)
        ta=ta-p[:,shift].log().mean();tb=tb-r[:,shift].log().mean()
    ga,=torch.autograd.grad(ta,a);gb,=torch.autograd.grad(tb,b)
    torch.testing.assert_close(ta,tb,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(ga,gb,rtol=1e-10,atol=1e-11)
    print(json.dumps(dict(prefix_mass_exact=True,normalized=True,oov_exact=True,gradient_max_abs=float((ga-gb).abs().max()),probability_max_abs=float((pa-pb).abs().max()))))

def bench():
    # Each block represents one new lexical prior followed by 7 letter reads.
    # Same inputs and same output computations in each arm, 1 CPU thread.
    torch.manual_seed(179)
    for batch in (1,8,32):
        q=torch.rand(batch,8192,dtype=torch.float64);q=q/q.sum(-1,keepdim=True)*.37
        cuts=torch.sort(torch.randint(0,8193,(8,batch,54)),dim=-1).values
        lo,hi=cuts[...,:-1],cuts[...,1:]
        def old():
            for j in range(8):uncached(q,lo[j],hi[j])
        def new():
            c=cache(q)
            for j in range(8):cached(c,lo[j],hi[j])
        times=[[],[]]
        for _ in range(20):old();new()
        for i in range(5):
            for j,fn in ((0,old),(1,new)) if i%2==0 else ((1,new),(0,old)):
                t=time.perf_counter()
                for _ in range(200):fn()
                times[j].append((time.perf_counter()-t)*1e6/1600)
        a,b=map(statistics.median,times)
        print(json.dumps(dict(batch=batch,vocab=8192,reads_per_prior=8,uncached_us_per_read=a,cached_us_per_read=b,speedup=a/b)))
if __name__=='__main__':
    torch.set_num_threads(1)
    tests();bench()
