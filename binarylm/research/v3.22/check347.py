"""Independent arithmetic test of repaired v3.47 compiled operator."""
import numpy as np
from closedloop346 import learn,D,SLOTS,operator_check

def initial(B,contextual):
    n=SLOTS if contextual else 1
    return np.zeros(B,np.int64),np.zeros(B,np.int64),np.zeros((B,n,D)),np.broadcast_to(.25*np.eye(D),(B,n,D,D)).copy()

def main():
    assert operator_check()
    rng=np.random.default_rng(34701);B,T=2,257
    z=rng.normal(size=(B,T));f=rng.normal(size=(B,T,D));x=rng.integers(0,2,size=(B,T),dtype=np.int64)
    for contextual,joint in [(False,False),(True,False),(True,True)]:
        st=initial(B,contextual);r=learn(z,f,x,*st,contextual,joint)
        a=learn(z[:,:79],f[:,:79],x[:,:79],*st,contextual,joint)
        b=learn(z[:,79:],f[:,79:],x[:,79:],*a[1:5],contextual,joint)
        assert np.array_equal(np.concatenate((a[0],b[0]),axis=1),r[0])
        assert all(np.array_equal(i,j) for i,j in zip(b[1:5],r[1:5]))
        y=x.copy();y[:,100:]^=1
        c=learn(z,f,y,*st,contextual,joint)
        assert np.array_equal(c[0][:,:101],r[0][:,:101])
        assert all(np.array_equal(i,j) for i,j in zip(st,initial(B,contextual)))
        ev=np.linalg.eigvalsh(r[4]);assert ev.min()>0
        print("OPERATOR",contextual,joint,"split=0 causal=0 immutable=True min_eigenvalue",ev.min(),flush=True)
    precision=4*np.eye(D);w=np.zeros(D);r=learn(z[:1],f[:1],x[:1],*initial(1,False),False,False)
    for t in range(T):
        g=f[0,t];pred=z[0,t]+np.clip(w@g,-4,4);assert abs(pred-r[0][0,t])<1e-12
        p=1/(1+np.exp(-pred));precision+=p*(1-p)*np.outer(g,g)
        w=np.clip(w+.5*(x[0,t]-p)*np.linalg.solve(precision,g),-3,3)
    assert np.max(np.abs(np.linalg.inv(precision)-r[4][0,0]))<1e-12
    assert np.max(np.abs(w-r[3][0,0]))<1e-12
    print("DIRECT_PRECISION_REFERENCE_PASS",flush=True)
if __name__=="__main__":main()
