"""Raw165: frozen external-domain audit, no training, no model selection.
WikiText-103 raw TEST SHA and passage offsets match Raw146. Native Raw158
versus Raw161, paired article-cluster bootstrap, exact bounded word search,
and long-context counterfactual on the external text. No test-derived fitting.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from field96 import batch
from audit128 import word_search
from audit129 import corpus
from audit133 import Lexicon
from audit137 import bounded_search,target_mass
from audit146 import fixtures,TEST_SHA,HEADING
from audit158 import Predictive
from audit161 import Ring
from audit156 import stochastic
from train119 import generate
from train115 import digest

@torch.no_grad()
def evaluate(net,rows,ctx,budget):
    out=[]
    for i in range(0,len(rows),8):
        rr=rows[i:i+8]
        x,y,n=batch([(r['context'][-ctx:],r['target'],str(r['article']),'wiki') for r in rr])
        z=net(x,n).double()
        for j,r in enumerate(rr):
            p=r['context'][-ctx:];mask=y[j]>=0
            v=z[j,mask];gold=y[j,mask]
            bits=float(F.cross_entropy(v,gold,reduction='sum'))/math.log(2)
            result=bounded_search(net,p,budget=budget,seed=word_search(net,p))
            rank=result['words'];cert=result['certified']
            mass=target_mass(net,p,r['word'])
            out.append(dict(article=r['article'],offset=r['offset'],bytes=len(gold),bits=bits,
                byte1=int((v.argmax(-1)==gold).sum()),byte5=int((v.topk(5).indices==gold[:,None]).any(-1).sum()),
                word1=int(bool(rank and rank[0]==r['word'])),word5=int(r['word'] in rank),
                certified=int(cert),calls=result['calls'],event_ce=-math.log(max(mass,1e-300)),
                target=r['word'].decode(),rank=[w.decode() for w in rank]))
        if (i//8)%8==0:print('RAW165_PROGRESS '+json.dumps(dict(context=ctx,n=len(out))),flush=True)
    return out

def summary(rows):
    n=len(rows);b=sum(v['bytes'] for v in rows)
    s=dict(n=n,articles=len({r['article'] for r in rows}),bytes=b,
        bpb=sum(r['bits'] for r in rows)/b,event_ce=sum(r['event_ce'] for r in rows)/n,
        certified=sum(r['certified'] for r in rows))
    for k in ('byte1','byte5'):s[k]=sum(r[k] for r in rows)/b
    for k in ('word1','word5'):
        s[k+'_lower']=sum(r[k]*r['certified'] for r in rows)/n
        s[k+'_upper']=s[k+'_lower']+(n-s['certified'])/n
    return s

def paired(a,b):
    assert [(r['article'],r['offset']) for r in a]==[(r['article'],r['offset']) for r in b]
    groups={}
    for x,y in zip(a,b):
        g=groups.setdefault(x['article'],np.zeros(5))
        g+=np.array([y['bits']-x['bits'],x['bytes'],y['event_ce']-x['event_ce'],
            y['word1']-x['word1'],y['word5']-x['word5']])
    n={k:sum(r['article']==k for r in a) for k in groups}
    data=np.array([list(g)+[n[k]] for k,g in groups.items()])
    rng=np.random.default_rng(16501)
    draws=data[rng.integers(len(data),size=(3000,len(data)))].sum(1)
    ci=lambda v:np.quantile(v,[.025,.975]).tolist()
    o=dict(bpb=ci(draws[:,0]/draws[:,1]),event_ce=ci(draws[:,2]/draws[:,5]))
    if all(r['certified'] for r in a+b):
        o.update(word1=ci(draws[:,3]/draws[:,5]),word5=ci(draws[:,4]/draws[:,5]))
    return o

@torch.no_grad()
def long_context(net,raw,rows):
    heads=list(HEADING.finditer(raw))
    selected=[r for r in rows if r['offset']-1024>=heads[r['article']].end()]
    assert len(selected)>40
    seq=torch.tensor([list(raw[r['offset']-1024:r['offset']+128]) for r in selected])
    # All bytes after the intervention are identical, including the
    # last 256 history bytes and the complete evaluation continuation.
    perm=[]
    for i,r in enumerate(selected):
        j=(i+1)%len(selected)
        while selected[j]['article']==r['article']:j=(j+1)%len(selected)
        perm.append(j)
    wrong=seq.clone();wrong[:,:768]=seq[perm,:768]
    def calc(x,mode):
        if hasattr(net,'mode161'):net.mode161=mode
        bits=0.;n=0
        for b in x.split(4):
            p=net(b[:,:-1])[:,1023:].double();y=b[:,1024:]
            bits+=float(F.cross_entropy(p.flatten(0,1),y.flatten(),reduction='sum'))/math.log(2)
            n+=y.numel()
        if hasattr(net,'mode161'):net.mode161='correct'
        return bits/n
    out=dict(n=len(selected),bytes=len(selected)*128,correct=calc(seq,'correct'),
        unrelated_remote_prefix=calc(wrong,'correct'))
    if hasattr(net,'mode161'):
        out.update(wrong_query=calc(seq,'wrong'),zero_retrieval=calc(seq,'zero'))
    return out

@torch.no_grad()
def generation(net,rows):
    # Fixed independent article prompts, deterministic greedy; no penalties.
    out=[];seen=set()
    for r in rows:
        if r['article'] in seen:continue
        seen.add(r['article']);raw,_=generate(net,r['context'],128)
        grams=[raw[j:j+4] for j in range(max(0,len(raw)-3))]
        out.append(dict(article=r['article'],prefix=r['context'].decode(errors='replace'),
            generated=raw.decode(errors='replace'),bytes=len(raw),
            repetition=1-len(set(grams))/max(1,len(grams)) if grams else 0.))
        if len(out)==24:break
    return dict(mean_repetition=float(np.mean([r['repetition'] for r in out])),records=out)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--budget',type=int,default=2048);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(16500)
    rows=fixtures(a.wiki);raw=a.wiki.read_bytes()
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw161Candidate'
    nc=ck['native158'];rc=ck['ring161']
    chunks,cal,tm=corpus(a.books,6000000);lex=Lexicon(chunks)
    assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    base=Predictive(len(lex.words)).eval().requires_grad_(False);base.load_state_dict(nc['state'])
    ring=Ring(len(lex.words)).eval().requires_grad_(False);ring.load_state_dict(dict(nc['state'],**rc['state']))
    test=torch.randint(0,256,(3,97))
    ring.enabled161=False
    with torch.no_grad():assert torch.equal(base(test),ring(test))
    ring.enabled161=True
    results={}
    for name,net in [('raw158',base),('raw161',ring)]:
        print('RAW165_MODEL '+name,flush=True)
        results[name]={}
        for ctx in (64,256):
            rec=evaluate(net,rows,ctx,a.budget);s=summary(rec)
            results[name][str(ctx)]=dict(summary=s,records=rec)
            print('RAW165_METRIC '+json.dumps(dict(model=name,context=ctx,**s)),flush=True)
        long=long_context(net,raw,rows);gen=generation(net,rows)
        results[name].update(long=long,generation=gen)
        print('RAW165_LONG '+json.dumps(dict(model=name,**long)),flush=True)
        print('RAW165_GENERATION '+json.dumps(dict(model=name,mean_repetition=gen['mean_repetition'])),flush=True)
        for v in gen['records'][:4]:print('RAW165_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    ci={k:paired(results['raw158'][k]['records'],results['raw161'][k]['records']) for k in ('64','256')}
    assert digest(a.parent)==sha
    print('RAW165_FINAL '+json.dumps(dict(paired_ci95=ci,training=False,promotion=False)),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,test_sha256=TEST_SHA,results=results,
        paired_ci95=ci,training=False,promotion=False),indent=2,allow_nan=False))
if __name__=='__main__':main()
