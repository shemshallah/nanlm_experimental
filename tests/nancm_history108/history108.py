"""History-conditioned residual fusion. No byte bans, no inference targets.
Learn a bounded correction to a frozen v101 router on TRAIN references and
TRAIN generated trajectories. All inputs are available before the next byte.
"""
import numpy as np
import torch
from torch import nn
from fusion101 import Router,features

def repeat_ids(history,n):
    if len(history)<n:return ()
    suffix=history[-(n-1):]
    return tuple(sorted({history[i+n-1] for i in range(len(history)-n+1) if history[i:i+n-1]==suffix and history[i+n-1]!=4}))

def history_features(b,c,history):
    run=0
    if history:
        for byte in reversed(history):
            if byte!=history[-1]:break
            run+=1
    masks=[repeat_ids(history,n) for n in (4,8,12)]
    same=(history[-1],) if run>=3 and history[-1]!=4 else ()
    def mass(q,ids):return float(q[list(ids)].sum()) if ids else 0.
    x=np.array([mass(q,ids) for ids in masks+[same] for q in (b,c)]+[min(run,16)/16.],dtype=np.float64)
    union=tuple(sorted(set().union(*map(set,masks),set(same))))
    return x, mass(b,union),mass(c,union)

class HistoryRouter(nn.Module):
    def __init__(self,parent):
        super().__init__()
        self.parent=parent.eval().requires_grad_(False)
        self.register_buffer('mean',torch.zeros(9,dtype=torch.float64))
        self.register_buffer('std',torch.ones(9,dtype=torch.float64))
        self.delta=nn.Linear(9,1,dtype=torch.float64)
        nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias)
        self.scale=1.
    def forward(self,x,g):
        if self.scale==0.:return g
        z=3.*torch.tanh(self.delta((x-self.mean)/self.std).squeeze(-1))
        return torch.sigmoid(torch.logit(g.clamp(1e-8,1-1e-8))+z*self.scale)
    @torch.no_grad()
    def mix(self,b,c,history=b''):
        q,g=self.parent.mix(b,c)
        if self.scale==0.:return q,g
        x,_,_=history_features(b,c,history)
        g=float(self(torch.from_numpy(x),torch.tensor(g,dtype=torch.float64)))
        return (1-g)*b+g*c,g

def fit(router,reference,rollouts,steps=128):
    # Each tuple: features, parent gain, base target, chat target,
    # base repetitive mass, chat repetitive mass. All float64 arrays.
    def stack(rows):
        return [torch.from_numpy(np.concatenate([r[j] for r in rows])) for j in range(6)]
    x,g,b,c,_,_=stack(reference)
    rx,rg,_,_,rb,rc=stack(rollouts)
    weights=torch.from_numpy(np.concatenate([np.full(len(r[1]),1./len(r[1])) for r in reference]))
    weights/=weights.sum()
    with torch.no_grad():
        router.mean.copy_(torch.cat((x,rx)).mean(0))
        router.std.copy_(torch.cat((x,rx)).std(0,unbiased=False).clamp_min(.02))
    opt=torch.optim.AdamW(router.delta.parameters(),lr=.02,weight_decay=.01)
    trace=[]
    active=(rb+rc)>0
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        a=router(x,g);ra=router(rx,rg)
        nll=-(weights*((1-a)*b+a*c).clamp_min(1e-30).log()).sum()
        repeat=(1-ra)*rb+ra*rc
        ul=-torch.log1p(-repeat[active].clamp(max=1-1e-8)).mean() if active.any() else repeat.sum()*0.
        loss=nll+.25*ul+.04*((a-g).square()*weights).sum()
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite history router objective')
        loss.backward();torch.nn.utils.clip_grad_norm_(router.delta.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i in (0,steps-1):trace.append({'step':i+1,'nll':float(nll.detach()),'ul':float(ul.detach()),'risk_positions':int(active.sum())})
    return trace

def selftest():
    torch.set_num_threads(2)
    p=Router(.5);r=HistoryRouter(p)
    b=np.full(256,.1/255);b[32]=.9
    c=np.full(256,.1/255);c[97]=.9
    assert repeat_ids(b'abcabcab',3)==(99,)
    assert repeat_ids(b'    ',4)==(32,)
    x,rb,rc=history_features(b,c,b' '*12)
    assert rb>.89 and rc<.01
    r.scale=0.;q,g=r.mix(b,c,b' '*12);q0,g0=p.mix(b,c)
    assert g==g0 and np.array_equal(q,q0)
    r.scale=1.
    # Synthetic known routing example only: chat escapes a repetitive corpus law.
    ref=(np.tile(x,(16,1)),np.full(16,.5),np.full(16,b[97]),np.full(16,c[97]),np.full(16,rb),np.full(16,rc))
    trace=fit(r,[ref],[ref])
    q,g=r.mix(b,c,b' '*12)
    assert g>.5 and abs(q.sum()-1)<1e-12 and np.isfinite(q).all()
    assert all(v.grad is None for v in p.parameters())
    print('history fusion: causal repeat features, exact disabled rollback, normalized law and frozen-parent learning passed',flush=True)
if __name__=='__main__':selftest()
