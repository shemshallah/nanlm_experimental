"""Raw174 frozen word-event bottleneck audit from verified Raw172 control.
No training, tuning, promotion or probability-law modification.
Compare native certified search, auxiliary word proposals, and candidate
verification. Decompose exact word log mass into first letter, suffix
and termination. Gold words only enter after proposals are frozen.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from audit128 import fixtures,word_search,DELIMS
from audit129 import corpus
from audit133 import Lexicon
from audit137 import bounded_search,target_mass
from audit153 import fresh
from audit158 import event_scores
from audit171 import Segment
from train115 import digest

@torch.no_grad()
def decomposition(net,h,w):
    x=torch.tensor([list(h+w)])
    p=net(x)[0].double().log_softmax(-1)
    a=len(h)-1
    first=-float(p[a,w[0]])
    suffix=-sum(float(p[a+i,b]) for i,b in enumerate(w) if i)
    end=-float(torch.logsumexp(p[a+len(w),torch.as_tensor(DELIMS)],0))
    return [first,suffix,end]

@torch.no_grad()
def evaluate(net,lex,rows,budget):
    records=[]
    for i,r in enumerate(rows):
        h,w=r['context'],r['word']
        x=torch.tensor([list(h)])
        z,st=net.encode(x);v=z[:,-1]
        head=net.wordhead(v)[0].double().log_softmax(-1)
        order=head[1:].topk(32).indices+1
        proposals=[lex.words[j-1] for j in order.tolist()]
        # Verify actual native word-event probabilities without looking
        # at the target. All candidate continuations share the same prefix.
        state=tuple(s.repeat_interleave(len(proposals),0) for s in st)
        lp=event_scores(net,net.byte(v).expand(len(proposals),-1),state,proposals)
        reordered=[proposals[j] for j in lp.argsort(descending=True).tolist()]
        beam=word_search(net,h)
        result=bounded_search(net,h,budget=budget,seed=sorted(set(beam)|set(proposals)))
        rank=result['words'];cert=bool(result['certified'])
        assert rank and rank[0]
        # Target enters only here, after native and head predictions.
        known=w in lex.ids
        ident=lex.ids.get(w,0)
        hrank=int((head[1:]>head[ident]).sum())+1 if known else None
        gold=decomposition(net,h,w)
        top=decomposition(net,h,rank[0])
        exact=target_mass(net,h,w)
        assert abs(sum(gold)+math.log(max(exact,1e-300)))<1e-4
        assert abs(sum(top)+math.log(max(result['masses'][0],1e-300)))<1e-4
        p1=net.byte(v)[0].argmax().item()
        rec=dict(book=r['book'],offset=r.get('offset'),target=w.decode(),known=known,
            head_rank=hrank,head1=w==proposals[0],head5=w in proposals[:5],
            head32=w in proposals,verified1=w==reordered[0],verified5=w in reordered[:5],
            certified=cert,native1=w==rank[0],native5=w in rank,
            native_top=rank[0].decode(),head_top=proposals[0].decode(),
            first_byte_correct=p1==w[0],gold_nll=gold,top_nll=top,
            gap=[a-b for a,b in zip(gold,top)],length=len(w),top_length=len(rank[0]),
            calls=result['calls'])
        if cert and w not in rank:assert exact<=result['masses'][-1]+1e-10
        records.append(rec)
        if (i+1)%32==0:print('RAW174_PROGRESS '+json.dumps(dict(n=len(records),certified=sum(v['certified'] for v in records))),flush=True)
    return records

def summary(records):
    n=len(records);s=dict(n=n,books=len({v['book'] for v in records}))
    for k in ('known','head1','head5','head32','verified1','verified5','certified','first_byte_correct'):
        s[k]=sum(v[k] for v in records)
    for k in ('native1','native5'):
        s[k+'_lower']=sum(v[k] and v['certified'] for v in records)
        s[k+'_upper']=s[k+'_lower']+n-s['certified']
    cert=[v for v in records if v['certified']]
    missed=[v for v in cert if not v['native1']]
    s.update(head5_rescue=sum(v['head5'] and not v['native5'] for v in cert),
        native5_only=sum(v['native5'] and not v['head5'] for v in cert),
        union5=sum(v['native5'] or v['head5'] for v in cert),
        head32_rescue=sum(v['head32'] and not v['native5'] for v in cert),
        mean_gold_nll=np.mean([v['gold_nll'] for v in records],axis=0).tolist(),
        mean_missed_gap=np.mean([v['gap'] for v in missed],axis=0).tolist() if missed else [0.]*3,
        mean_missed_lengths=[float(np.mean([v[k] for v in missed])) for k in ('length','top_length')] if missed else [0.]*2)
    # Observed word comparisons do not alter search, rank or model state.
    return s

def paired(records):
    groups={}
    for v in records:
        if not v['certified']:continue
        g=groups.setdefault(v['book'],np.zeros(4))
        g+=np.array([int(v['head5'])-int(v['native5']),int(v['verified5'])-int(v['head5']),
            int(v['head32'])-int(v['native5']),1])
    a=np.array(list(groups.values()));rng=np.random.default_rng(17402)
    d=a[rng.integers(len(a),size=(3000,len(a)))].sum(1)
    ci=np.quantile(d[:,:3]/d[:,3,None],[.025,.975],axis=0).T.tolist()
    return dict(head5_minus_native5=ci[0],verified5_minus_head5=ci[1],head32_minus_native5=ci[2],
        certified_subset_only=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--budget',type=int,default=2048);a=ap.parse_args()
    torch.set_num_threads(2);sha=digest(a.parent)
    ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw172Diagnostic' and ck['native172']['selected']=='control'
    nc=ck['native158'];c=ck['native172']['variants']['control']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {v['sha256'] for v in tm}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    net=Segment(len(lex.words),False).eval().requires_grad_(False)
    net.load_state_dict(c['state'])
    fr=fresh(a.books,dm,rows);out={}
    for name,rr in [('fixed',rows),('fresh',fr)]:
        records=evaluate(net,lex,rr,a.budget);s=summary(records);ci=paired(records)
        out[name]=dict(summary=s,paired_ci95=ci,records=records)
        print('RAW174_RESULT '+json.dumps(dict(split=name,summary=s,paired_ci95=ci)),flush=True)
        for v in records[:5]:print('RAW174_EXAMPLE '+json.dumps(dict(split=name,**v)),flush=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,reports=out,training=False,promotion=False,
        optimizer_steps=c['optimizer_steps'],dev_manifest=dm),indent=2,allow_nan=False))
    print('RAW174_FINAL '+json.dumps(dict(training=False,promotion=False,optimizer_steps=c['optimizer_steps'])),flush=True)
if __name__=='__main__':main()
