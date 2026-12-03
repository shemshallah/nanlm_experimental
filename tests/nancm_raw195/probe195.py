"""Reproduce the CPU controlled Raw195 probe. No corpus or checkpoint data."""
import copy,itertools,json
import torch
from torch.nn import functional as F
from relation195 import RelativeField

def panel(pairs,perm,shift=0):
    rows=[];gold=[]
    for a,b in pairs:
        for u,v in [(a,b),(b,a)]:
            for q in [34,35]:
                rows.append([0]*(12-shift)+[u,33,v]+[33]*shift+[q])
                gold.append(36+int(perm[(u if q==34 else v)-1])-1)
    x=torch.tensor(rows);y=torch.tensor(gold)
    assert not (x==y[:,None]+1).any()
    return x,y

@torch.no_grad()
def score(m,x,y):
    p=m(x)
    return dict(ce=float(F.cross_entropy(p,y)),top1=float((p.argmax(-1)==y).float().mean()))

def run(seed,distances):
    torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+100)
    pairs=list(itertools.combinations(range(1,33),2));perm=torch.randperm(32,generator=g)
    idx=torch.randperm(len(pairs),generator=g).tolist()
    tr=[pairs[i] for i in idx[:372]];te=[pairs[i] for i in idx[372:]]
    assert not set(tr)&set(te)
    x,y=map(torch.cat,zip(*(panel(tr,perm,s) for s in distances)))
    v,w=panel(te,perm)
    a=RelativeField(67,False);b=copy.deepcopy(a);b.ordered=True
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in [a,b]]
    for i in range(512):
        ix=torch.randint(len(x),(128,),generator=g);xx=x[ix];yy=y[ix]
        for m,o in zip([a,b],opts):
            o.zero_grad();loss=F.cross_entropy(m(xx),yy);loss.backward();o.step()
    swapped=v.clone();swapped[:,12]=v[:,14];swapped[:,14]=v[:,12]
    alt=w[torch.arange(len(w))^2]
    r=dict(seed=seed,distances=distances,unordered=score(a,v,w),ordered=score(b,v,w),
        swapped_correct=score(b,swapped,alt),swapped_original=score(b,swapped,w),
        shifted={i:score(b,*panel(te,perm,i)) for i in (1,2,4,8)},
        events=len(v),params=sum(p.numel() for p in b.parameters()))
    assert torch.equal(b(torch.zeros_like(v)),torch.zeros(len(v),67))
    print('RAW195_PROBE '+json.dumps(r),flush=True)
    return r

if __name__=='__main__':
    torch.set_num_threads(2)
    for distances in [(0,),(0,1,2)]:
        for s in (19400,19401,19402):
            r=run(s,distances)
            assert r['ordered']['top1']>=.95 and r['swapped_correct']['top1']>=.95
            assert r['unordered']['top1']<=.51 and r['swapped_original']['top1']<=.05
            if len(distances)>1:assert all(v['top1']>=.95 for v in r['shifted'].values())
