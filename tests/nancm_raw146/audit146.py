"""Raw146: frozen cross-domain evaluation; no training or model selection.
WikiText-103 raw-v1 TEST only, pinned SHA256. Sample up to four separated
passages per article. Do not normalize official bytes. All candidate words
are complete ASCII-letter words at causal boundaries, exactly as Raw137.
Compare Raw135 and Raw144, with paired article-cluster bootstrap intervals.
"""
import argparse,hashlib,json,re
from pathlib import Path
import numpy as np
import torch
from field96 import batch
from field127 import Chat127
from audit128 import WORD,word_search
from audit129 import corpus,Suffix
from audit130 import Gate
from audit132 import ContextWords
from audit133 import Lexicon,NeuralWords,NeuralMix
from audit134 import Field134
from audit137 import bounded_search
from audit142 import Field142,LongWords
from audit144 import Repair
from train115 import digest

TEST_SHA='173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08'
# WikiText top-level headings have a single equals sign on either side.
HEADING=re.compile(rb'(?m)^[ \t]*=[ \t]+[^=\r\n]+?[ \t]+=[ \t]*\r?$')

def fixtures(path):
    raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==TEST_SHA
    heads=list(HEADING.finditer(raw));assert len(heads)>20
    rng=np.random.default_rng(14601);rows=[]
    for i,m in enumerate(heads):
        start=m.end();end=heads[i+1].start() if i+1<len(heads) else len(raw)
        if end-start<768:continue
        eligible=np.array([v.start() for v in WORD.finditer(raw,start+256,end-128)],dtype=np.int64)
        if not len(eligible):continue
        picked=[]
        for at in rng.permutation(eligible):
            at=int(at)
            if all(abs(at-v)>=384 for v in picked):picked.append(at)
            if len(picked)==4:break
        title=m.group().strip().decode(errors='replace')
        for at in sorted(picked):
            t=raw[at:at+128];w=WORD.match(raw,at)
            assert w is not None
            rows.append(dict(article=i,title=title,offset=at,context=raw[at-256:at],target=t,word=w.group()))
    assert len(rows)>=80 and len({r['article'] for r in rows})>=25
    print('RAW146_DATA '+json.dumps(dict(file_sha256=TEST_SHA,source_bytes=len(raw),articles=len({r['article'] for r in rows}),passages=len(rows),target_bytes=128*len(rows))),flush=True)
    return rows

def recover(ck,lex,expert,words):
    wc=ck['word_checkpoint']
    assert lex.words==wc['words'] and lex.inputs==wc['inputs']
    net=Chat127().eval().requires_grad_(False);net.load_state_dict(ck['chat_checkpoint']['chat127']);net.scale127=1.
    gate=Gate().eval().requires_grad_(False);gate.load_state_dict(ck['selector_checkpoint']['gate130'])
    if ck['architecture']=='Raw135':
        field=Field134(len(lex.inputs),len(lex.words)).eval().requires_grad_(False)
        field.load_state_dict(wc['field134']);field.scale134=1.
        learn=NeuralWords(lex,field)
        model=NeuralMix(net,expert,gate,words,wc['weight131'],learn,wc['weight134'])
    else:
        assert ck['architecture']=='Raw144'
        field=Field142(len(lex.inputs),len(lex.words)).eval().requires_grad_(False)
        field.load_state_dict(wc['field142']);field.scale134=1.
        learn=LongWords(lex,field)
        model=Repair(net,expert,gate,words,wc['weight131'],learn,wc['weight142'],strength=ck['recurrence144']['strength'])
    return model,learn

@torch.no_grad()
def evaluate(model,learn,words,rows,ctx,budget):
    records=[]
    for i in range(0,len(rows),8):
        rr=rows[i:i+8]
        x,y,n=batch([(r['context'][-ctx:],r['target'],str(r['article']),'wiki') for r in rr])
        z=model(x,n).double()
        for j,r in enumerate(rr):
            p=r['context'][-ctx:];t=y[j]>=0;v=z[j,t];gold=y[j,t]
            loss=float(torch.nn.functional.cross_entropy(v,gold,reduction='sum'))/np.log(2)
            # Search receives only the prefix, never the observed continuation.
            beam=word_search(model,p)
            candidates=set(beam)|set(words.candidates(p,32))|set(learn.candidates(p,32))
            result=bounded_search(model,p,budget=budget,seed=sorted(candidates))
            rank=result['words']
            records.append(dict(article=r['article'],offset=r['offset'],bytes=len(gold),bits=loss,
                byte1=int((v.argmax(-1)==gold).sum()),byte5=int((v.topk(5).indices==gold[:,None]).any(-1).sum()),
                word1=int(bool(rank and rank[0]==r['word'])),word5=int(r['word'] in rank),
                certified=int(result['certified']),calls=result['calls'],
                known=int(r['word'] in learn.lex.ids),target=r['word'].decode(),rank=[w.decode() for w in rank]))
        if (i//8)%4==0:print('RAW146_PROGRESS '+json.dumps(dict(context=ctx,n=len(records),certified=sum(v['certified'] for v in records))),flush=True)
    return records

def summary(r):
    n=len(r);b=sum(v['bytes'] for v in r)
    certified=[v for v in r if v['certified']]
    return dict(n=n,articles=len({v['article'] for v in r}),bytes=b,
        bpb=sum(v['bits'] for v in r)/b,byte1=sum(v['byte1'] for v in r)/b,byte5=sum(v['byte5'] for v in r)/b,
        word1=sum(v['word1'] for v in r)/n,word5=sum(v['word5'] for v in r)/n,
        certified=len(certified),certified_word1=sum(v['word1'] for v in certified),
        certified_word5=sum(v['word5'] for v in certified),known=sum(v['known'] for v in r))

def paired(a,b):
    assert [(v['article'],v['offset']) for v in a]==[(v['article'],v['offset']) for v in b]
    groups={}
    for x,y in zip(a,b):
        rec=groups.setdefault(x['article'],[0.,0.,0.,0.])
        rec[0]+=y['bits']-x['bits'];rec[1]+=x['bytes']
        rec[2]+=y['word5']-x['word5'];rec[3]+=1
    g=np.array(list(groups.values()))
    rng=np.random.default_rng(14602)
    draws=g[rng.integers(len(g),size=(2000,len(g)))].sum(1)
    return dict(bpb_delta_ci95=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist(),
        word5_delta_ci95=np.quantile(draws[:,2]/draws[:,3],[.025,.975]).tolist(),
        word5_interval_is_approximate_if_uncertified=not all(v['certified'] for v in a+b))

def main():
    ap=argparse.ArgumentParser()
    for k in ('raw135','raw144','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--budget',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2)
    rows=fixtures(a.wiki)
    chunks,cal,tm=corpus(a.books,6000000)
    lex=Lexicon(chunks);expert=Suffix(chunks);words=ContextWords(chunks)
    reports={};parents={}
    for name,path in [('raw135',a.raw135),('raw144',a.raw144)]:
        sha=digest(path);parents[name]=sha
        ck=torch.load(path,map_location='cpu',weights_only=True)
        model,learn=recover(ck,lex,expert,words)
        reports[name]={}
        for ctx in (64,256):
            r=evaluate(model,learn,words,rows,ctx,a.budget);s=summary(r)
            reports[name][str(ctx)]=dict(summary=s,records=r)
            print('RAW146_METRIC '+json.dumps(dict(model=name,context=ctx,**s)),flush=True)
        assert digest(path)==sha
    comparison={k:paired(reports['raw135'][k]['records'],reports['raw144'][k]['records']) for k in ('64','256')}
    print('RAW146_FINAL '+json.dumps(comparison),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(test_sha256=TEST_SHA,parent_sha256=parents,reports=reports,
        paired=comparison,training=False,promotion=False,
        manifest=[{k:r[k] for k in ('article','title','offset')} for r in rows]),indent=2,allow_nan=False))
if __name__=='__main__':main()
