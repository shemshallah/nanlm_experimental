"""Standalone controlled Raw194 composition probe.

Run from repository root:
    python tests/nancm_probes/raw194_order_probe.py

Extract the actual Composition class from audit194.py with AST rather than
duplicate the module implementation or require its full corpus dependencies.
No natural-language or pretrained checkpoint accuracy is claimed.
"""
import ast,copy,itertools,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

D=128
src=Path(__file__).resolve().parents[1]/'nancm_raw194'/'audit194.py'
tree=ast.parse(src.read_text())
nodes=[v for v in tree.body if (isinstance(v,ast.ClassDef) and v.name=='Composition')
       or (isinstance(v,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('SLOTS','WIDTH') for t in v.targets))]
assert len(nodes)==3
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(src),'exec'))

def panel(pairs,perm):
    rows=[];gold=[]
    for a,b in pairs:
        for u,v in [(a,b),(b,a)]:
            for q in [34,35]:
                rows.append([0]*12+[u,33,v,q])
                gold.append(36+int(perm[(u if q==34 else v)-1])-1)
    x=torch.tensor(rows);y=torch.tensor(gold)
    assert not (x==y[:,None]+1).any()
    return x,y

@torch.no_grad()
def score(m,x,y):
    p=m(torch.zeros(len(x),D),x)
    return dict(ce=float(F.cross_entropy(p,y)),
        top1=float((p.argmax(-1)==y).float().mean()),
        top5=float((p.topk(5).indices==y[:,None]).any(-1).float().mean()))

def run(seed):
    torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+100)
    pairs=list(itertools.combinations(range(1,33),2));perm=torch.randperm(32,generator=g)
    idx=torch.randperm(len(pairs),generator=g).tolist()
    tr=[pairs[i] for i in idx[:372]];te=[pairs[i] for i in idx[372:]]
    assert not set(tr)&set(te)
    x,y=panel(tr,perm);v,w=panel(te,perm)
    a=Composition(67,False);b=copy.deepcopy(a);b.ordered=True
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in [a,b]]
    for i in range(512):
        ix=torch.randint(len(x),(128,),generator=g);xx=x[ix];yy=y[ix];z=torch.zeros(len(xx),D)
        for m,o in zip([a,b],opts):
            o.zero_grad();loss=F.cross_entropy(m(z,xx),yy);loss.backward();o.step()
    swapped=v.clone();swapped[:,12]=v[:,14];swapped[:,14]=v[:,12]
    assert torch.equal(swapped.sort(-1).values,v.sort(-1).values)
    alt=w[torch.arange(len(w))^2];assert (alt!=w).all()
    shifted=torch.zeros_like(v);shifted[:,11:14]=v[:,12:15];shifted[:,14]=33;shifted[:,15]=v[:,15]
    shifted2=torch.zeros_like(v);shifted2[:,10:13]=v[:,12:15];shifted2[:,13:15]=33;shifted2[:,15]=v[:,15]
    result=dict(seed=seed,train_pairs=len(tr),test_pairs=len(te),test_events=len(v),
        unordered=score(a,v,w),ordered=score(b,v,w),
        ordered_swapped_original=score(b,swapped,w),ordered_swapped_correct=score(b,swapped,alt),
        unordered_swapped_original=score(a,swapped,w),no_words=score(b,torch.zeros_like(v),w),
        shift1=score(b,shifted,w),shift2=score(b,shifted2,w))
    assert result['unordered']['top1']==.5
    assert result['ordered']['top1']>=.95
    assert result['ordered_swapped_original']['top1']<=.05
    assert result['ordered_swapped_correct']['top1']>=.95
    return result

if __name__=='__main__':
    torch.set_num_threads(2)
    for seed in [19400,19401,19402]:
        print('RAW194_ORDER_PROBE '+json.dumps(run(seed)),flush=True)
