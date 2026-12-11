"""v3.51: matched full-model trajectory provenance comparison.
Only the v3.50 trajectory state is evidence-separated. Other inherited
operators retain original state advancement and acquisition behavior.
"""
import numpy as np
import torch
from evidence350 import advance,initialize,LENGTHS
from trajectory348 import run,operator_check as old_check
from arbitration345 import ArbitrationField

@torch.no_grad()
def predict(law,x,evidence,state=None,horizon=262144):
    B,T=x.shape
    assert law.shape==(B,T,2) and evidence.shape==x.shape
    assert x.device.type==law.device.type==evidence.device.type=="cpu"
    if state is None:state=(None,)*B
    z=(law[...,1]-law[...,0]).double().contiguous().numpy()
    bits=x.contiguous().numpy();ev=evidence.contiguous().numpy()
    laws=[];new=[];stats=[];sources=[]
    for b in range(B):
        p,_,s,stat,src=advance(z[b],bits[b],state[b],ev[b],horizon)
        laws.append(torch.from_numpy(np.stack((np.log1p(-p),np.log(p)),-1)))
        new.append(s);stats.append(stat);sources.append(src)
    return torch.stack(laws).to(law.dtype),tuple(new),np.stack(stats),np.stack(sources)

def operator_check():
    assert old_check()
    rng=np.random.default_rng(35001)
    for horizon in (1024,262144):
        n=23041
        motif=rng.integers(0,2,2048,dtype=np.uint8)
        x=np.resize(motif,n);z=rng.normal(0,.6,n)
        e=np.ones(n,bool);e[5000:7000]=False;e[12000:13000]=False
        s=initialize(horizon);r=advance(z,x,s,e,horizon)
        a=advance(z[:5931],x[:5931],s,e[:5931],horizon)
        b=advance(z[5931:],x[5931:],a[2],e[5931:],horizon)
        assert np.array_equal(np.concatenate((a[0],b[0])),r[0])
        assert np.array_equal(np.concatenate((a[4],b[4])),r[4])
        assert all(np.array_equal(i,j) for i,j in zip(b[2],r[2]))
        assert all(np.array_equal(i,j) for i,j in zip(s,initialize(horizon)))
        xx=x.copy();xx[9321:]^=1;ee=e.copy();ee[9321:]=~ee[9321:]
        q=advance(z,xx,s,ee,horizon)
        assert np.array_equal(q[0][:9322],r[0][:9322])
        meta,query,ring,runs,tags,ptr,active,length,credit=r[2]
        true=x[e];ns=len(true);assert meta[1]==ns
        floor=max(0,ns-horizon);ids=np.arange(floor,ns)
        assert np.array_equal(ring[ids%horizon],true[floor:])
        for h,L in enumerate(LENGTHS):
            for j in ptr[h].ravel():
                if j-L>=floor and j<ns:assert runs[j%horizon]>L
        # Verify a speculative branch never changes source arrays or credit.
        h=advance(z[:4096],x[:4096],r[2],np.zeros(4096,bool),horizon)
        assert h[2][0][1]==r[2][0][1]
        assert all(np.array_equal(h[2][i],r[2][i]) for i in (2,3,4,5,8))
    print("EVIDENCE_OPERATOR_PASS",flush=True)
    return True

class EvidenceField(ArbitrationField):
    names=ArbitrationField.names+("trajectory_long","evidence_unprotected","evidence_protected")
    def __init__(self,scale):
        super().__init__(scale);self.mode="evidence_protected"
        self.generated=False
        self.last_evidence=None
    @torch.no_grad()
    def forward(self,x,s=None):
        base,old,unprotected,protected=(None,)*4 if s is None else s
        mode=self.mode;self.mode="adaptive2048"
        try:_,base=super().forward(x,base)
        finally:self.mode=mode
        laws=self.last_laws;a=laws["adaptive2048"]
        z=a[...,1]-a[...,0]
        t,old,_=run(z,x,old,262144)
        ev=torch.ones_like(x,dtype=torch.bool)
        u,unprotected,us,ui=predict(a,x,ev,unprotected)
        if self.generated:ev=torch.zeros_like(ev)
        p,protected,ps,pi=predict(a,x,ev,protected)
        laws.update(trajectory_long=t,evidence_unprotected=u,evidence_protected=p)
        self.last_evidence=(us,ps,ui,pi)
        return laws[mode],(base,old,unprotected,protected)
