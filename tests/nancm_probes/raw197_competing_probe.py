"""Raw197 competing-relation probe: held-out entity pairs, competing triples,
query-conditioned role selection and unseen distractor distances.
Uses the actual shared relation operator. Synthetic, not corpus accuracy.
"""
import copy,itertools,json,sys
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'nancm_raw195'))
from relation195 import RelativeField

def reverse(h):
    return torch.cat((h[:,:-1].flip(-1),h[:,-1:]),1)

class ProbeField(RelativeField):
    def __init__(self,signed=False):
        super().__init__(71,True,64)
        self.signed=signed
    def forward(self,h):
        if not self.signed:return super().forward(h)
        a,b=super().forward(torch.cat((h,reverse(h)),0)).chunk(2,0)
        return .5*(a-b)

def panel(pairs,perm,gaps):
    rows=[];gold=[];alternate=[]
    for i,(a,b) in enumerate(pairs):
        c,d=pairs[(i+37)%len(pairs)]
        if len({a,b,c,d})!=4:continue
        for flip in (False,True):
            u,v=(b,a) if flip else (a,b)
            j,k=(d,c) if flip else (c,d)
            for order in (False,True):
                for gap in gaps:
                    p=[u,33,v];q=[j,34,k]
                    if order:p,q=q,p
                    h=[0]*(9-gap)+p+[71]*gap+q
                    for query in range(4):
                        rows.append(h+[35+query])
                        gold.append(38+int(perm[[u,v,j,k][query]-1]))
                        alternate.append(38+int(perm[[v,u,k,j][query]-1]))
    x,y,alt=map(torch.tensor,(rows,gold,alternate))
    assert x.shape[1]==16 and not (x==y[:,None]+1).any() and (y!=alt).all()
    return x,y,alt

@torch.no_grad()
def score(m,x,y):
    p=m(x)
    return dict(top1=float((p.argmax(-1)==y).float().mean()),ce=float(F.cross_entropy(p,y)))

def run(seed):
    torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+100)
    pairs=list(itertools.combinations(range(1,33),2))
    idx=torch.randperm(len(pairs),generator=g).tolist()
    perm=torch.randperm(32,generator=g)
    tr=[pairs[i] for i in idx[:372]];te=[pairs[i] for i in idx[372:]]
    assert not set(tr)&set(te)
    x,y,_=panel(tr,perm,(0,1,2))
    v,w,alt=panel(te,perm,(0,1,2))
    u,t,ua=panel(te,perm,(4,8))
    a=ProbeField();b=copy.deepcopy(a);b.signed=True
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in (a,b)]
    for step in range(512):
        ix=torch.randint(len(x),(128,),generator=g)
        for m,o in zip((a,b),opts):
            o.zero_grad();loss=F.cross_entropy(m(x[ix]),y[ix]);loss.backward();o.step()
    result=dict(seed=seed,train_events=len(x),test_events=len(v),shift_events=len(u),
                parameters=sum(p.numel() for p in a.parameters()))
    for name,m in [('ordinary',a),('signed',b)]:
        result[name]=dict(correct=score(m,v,w),reverse_correct=score(m,reverse(v),alt),
            reverse_original=score(m,reverse(v),w),shift=score(m,u,t),
            shift_reverse=score(m,reverse(u),ua))
        assert result[name]['correct']['top1']>=.95
        assert result[name]['reverse_correct']['top1']>=.95
        assert result[name]['reverse_original']['top1']<=.05
        assert result[name]['shift']['top1']>=.95
        assert result[name]['shift_reverse']['top1']>=.95
    torch.testing.assert_close(b(v[:64]),-b(reverse(v[:64])),atol=1e-5,rtol=1e-5)
    print('RAW197_COMPETING '+json.dumps(result),flush=True)
    return result

if __name__=='__main__':
    torch.set_num_threads(2)
    for seed in (19700,19701,19702):run(seed)
