"""Raw183: external transfer and unrestricted stochastic generation audit.
Frozen Raw172, Raw175 transport and both Raw180 arms. Same independent
prompts and common random numbers for all models. No temperature,
truncation, rejection, inference repetition penalty or test-time fitting.
Greedy remains a diagnostic, not an architectural dependency.
"""
import argparse,json,hashlib,re
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from audit128 import fixtures
from audit129 import corpus
from audit131 import WORD
from audit133 import Lexicon
from audit146 import fixtures as wiki_fixtures,TEST_SHA
from audit157 import parity
from audit165 import evaluate,summary,paired
from audit171 import Segment
from audit175 import Trie,Transport
from audit178 import CachedTransport,compare
from train115 import digest

def repetition(seq,n):
    g=[tuple(seq[i:i+n]) for i in range(len(seq)-n+1)]
    return 1-len(set(g))/len(g) if g else 0.

def diagnostics(raw,lex):
    words=[m.group() for m in WORD.finditer(raw)]
    # Drop potentially truncated first/last ASCII word, without modifying
    # raw-byte generation metrics.
    if raw and words and re.match(rb'[A-Za-z]',raw):words=words[1:]
    if raw and words and re.search(rb'[A-Za-z]$',raw):words=words[:-1]
    norm=[w.lower() for w in words]
    try:raw.decode('utf-8');valid=True
    except UnicodeDecodeError:valid=False
    return dict(byte_repeat4=repetition(raw,4),word_repeat3=repetition(norm,3),
        words=len(words),known=sum(w in lex.ids for w in words),
        lexical_fraction=sum(w in lex.ids for w in words)/max(1,len(words)),
        valid_utf8=int(valid),text=raw.decode('utf-8',errors='replace'))

def choose(rows,key,n=24):
    seen=set();out=[]
    for r in rows:
        k=str(r[key])
        if k in seen:continue
        seen.add(k)
        assert len(r['context'])>=256 and len(r['target'])>=128
        out.append(dict(group=k,context=r['context'][-256:],target=r['target'][:128]))
        if len(out)==n:break
    assert len(out)==n
    return out

@torch.no_grad()
def generate_panel(net,rows,lex,seed,draws=4):
    rng=np.random.default_rng(seed)
    uniforms=rng.random((len(rows),draws,128))
    out=[]
    for mode in ('greedy','sample'):
        reps=1 if mode=='greedy' else draws
        records=[]
        for i in range(0,len(rows),4):
            rr=rows[i:i+4]
            x=torch.tensor([list(r['context']) for r in rr]).repeat_interleave(reps,0)
            _,st,_,_,law=net.core(x)
            q=law[:,-1]
            raw=[]
            for t in range(128):
                if mode=='greedy':b=q.argmax(-1)
                else:
                    p=q.double().softmax(-1).cpu().numpy()
                    assert np.isfinite(p).all() and np.allclose(p.sum(-1),1.)
                    u=uniforms[i:i+len(rr),:reps,t].reshape(-1,1)
                    b=torch.from_numpy(np.minimum((p.cumsum(-1)<u).sum(-1),255)).long()
                raw.append(b)
                _,st,_,_,law=net.core(b[:,None],st);q=law[:,-1]
            seq=torch.stack(raw,1).tolist()
            for j,v in enumerate(seq):
                records.append(dict(group=rr[j//reps]['group'],draw=j%reps,**diagnostics(bytes(v),lex)))
        out.append((mode,records))
    return dict(out)

def summarize(records):
    n=len(records)
    return dict(n=n,groups=len({r['group'] for r in records}),
        **{k:float(np.mean([r[k] for r in records])) for k in
        ('byte_repeat4','word_repeat3','words','lexical_fraction','valid_utf8')},
        pooled_known_fraction=sum(r['known'] for r in records)/max(1,sum(r['words'] for r in records)))

def paired_generation(a,b):
    assert [(r['group'],r['draw']) for r in a]==[(r['group'],r['draw']) for r in b]
    keys=('byte_repeat4','word_repeat3','lexical_fraction','valid_utf8')
    groups={}
    for x,y in zip(a,b):
        g=groups.setdefault(x['group'],np.zeros(len(keys)+1))
        g[:-1]+=[y[k]-x[k] for k in keys];g[-1]+=1
    z=np.array(list(groups.values()))
    rng=np.random.default_rng(18302)
    d=z[rng.integers(len(z),size=(3000,len(z)))].sum(1)
    return {k:np.quantile(d[:,i]/d[:,-1],[.025,.975]).tolist() for i,k in enumerate(keys)}

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(18300)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw180Diagnostic' and ck['native180']['selected']=='word_cycle'
    assert hashlib.sha256(a.wiki.read_bytes()).hexdigest()==TEST_SHA
    chunks,_,tm=corpus(a.books,6000000);rows,dm=fixtures(a.books)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==ck['native158']['words'] and lex.inputs==ck['native158']['inputs']
    trie=Trie(lex.words);wiki=wiki_fixtures(a.wiki)
    prompts={'books_dev':choose(rows,'book'),'wikitext_test':choose(wiki,'article')}
    human={k:summarize([dict(group=r['group'],**diagnostics(r['target'],lex)) for r in rr]) for k,rr in prompts.items()}
    print('RAW183_HUMAN '+json.dumps(human),flush=True)
    variants=[('raw172',ck['native172']['variants']['control'],False),
              ('raw175_transport',ck['native175']['variants']['transport'],True),
              ('raw180_control',ck['native180']['variants']['control'],True),
              ('raw180_word_cycle',ck['native180']['variants']['word_cycle'],True)]
    report={}
    for name,c,transport in variants:
        net=CachedTransport(len(lex.words),trie) if transport else Segment(len(lex.words),False)
        net.load_state_dict(c['state']);net.eval().requires_grad_(False);parity(net)
        if transport:
            original=Transport(len(lex.words),trie);original.load_state_dict(c['state']);original.eval().requires_grad_(False)
            x=torch.tensor([list(r['context']+r['target']) for r in rows[:2]])
            diff=compare(original,net,x)
            print('RAW183_CACHE '+json.dumps(dict(model=name,max_logit_diff=diff)),flush=True)
            del original
        rec=evaluate(net,wiki,256,2048);ext=summary(rec)
        report[name]=dict(wiki=ext,wiki_records=rec,optimizer_steps=c['optimizer_steps'],generation={})
        print('RAW183_EXTERNAL '+json.dumps(dict(model=name,**ext)),flush=True)
        for k,rr in prompts.items():
            data=generate_panel(net,rr,lex,18301 if k=='books_dev' else 18303)
            result={m:summarize(v) for m,v in data.items()}
            report[name]['generation'][k]=dict(summary=result,records=data)
            print('RAW183_GENERATION '+json.dumps(dict(model=name,domain=k,summary=result)),flush=True)
            for m,v in data.items():
                for r in v[:2]:print('RAW183_SAMPLE '+json.dumps(dict(model=name,domain=k,mode=m,**r)),flush=True)
        del net
    comparisons={}
    for name in ('raw180_control','raw180_word_cycle'):
        base='raw175_transport'
        comp=dict(wiki=paired(report[base]['wiki_records'],report[name]['wiki_records']),generation={})
        for k in prompts:
            comp['generation'][k]={m:paired_generation(report[base]['generation'][k]['records'][m],
                report[name]['generation'][k]['records'][m]) for m in ('greedy','sample')}
        comparisons[name]=comp
        print('RAW183_COMPARE '+json.dumps(dict(base=base,model=name,**comp)),flush=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,wiki_sha256=TEST_SHA,human=human,reports=report,
        comparisons=comparisons,training=False,promotion=False),indent=2,allow_nan=False))
    print('RAW183_FINAL '+json.dumps(dict(training=False,promotion=False,checkpoint_unchanged=True)),flush=True)
if __name__=='__main__':main()
