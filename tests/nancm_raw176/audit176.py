"""Raw176: frozen broad word-level context necessity audit.
No fitting or selection on held-out corpora. Compare verified Raw172 and
Raw173 ordinary continuation. Same targets, correct long prefix, genuine
different-book/article remote prefix, shorter context and disabled ring.
Measure exact word event likelihood, internal proposal accuracy and
length/coverage strata. External WikiText TEST is checksum-verified.
"""
import argparse,hashlib,json,math,re
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from audit128 import fixtures,DELIMS
from audit129 import corpus
from audit131 import WORD
from audit133 import Lexicon
from audit146 import fixtures as wiki_fixtures,HEADING,TEST_SHA
from audit171 import Segment
from train115 import digest

H=1024
T=128

def book_panel(root,dm):
    wanted={r['book']:r for r in dm};groups={}
    for f in sorted(root.rglob('*.txt')):
        if f.stem not in wanted:continue
        r=wanted.pop(f.stem);raw=f.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r['sha256']
        raw=re.sub(rb'\s+',b' ',raw)
        if len(raw)<H+T+512:continue
        rng=np.random.default_rng(int(r['sha256'][8:16],16)^17601)
        used=[int(r['offset'])];group=[]
        for _ in range(200):
            at=int(rng.integers(H,len(raw)-T+1))
            if any(abs(at-v)<H+T for v in used):continue
            used.append(at);group.append(dict(group=f.stem,offset=at,raw=raw[at-H:at+T]))
            if len(group)==4:break
        if group:groups[f.stem]=group
    assert not wanted and len(groups)>40
    return interleave(groups)

def interleave(groups):
    rows=[g[i] for i in range(max(map(len,groups.values()))) for g in groups.values() if i<len(g)]
    assert len(rows)>100 and all(len(r['raw'])==H+T for r in rows)
    return rows

def external_panel(path):
    raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==TEST_SHA
    heads=list(HEADING.finditer(raw));groups={}
    for r in wiki_fixtures(path):
        at=r['offset'];article=r['article']
        if at-H<heads[article].end() or at+T>len(raw):continue
        groups.setdefault(str(article),[]).append(dict(group=str(article),offset=at,raw=raw[at-H:at+T]))
    assert len(groups)>30
    return interleave(groups)

def swap_indices(rows):
    ix=[]
    for i,r in enumerate(rows):
        j=(i+1)%len(rows)
        while rows[j]['group']==r['group']:j=(j+1)%len(rows)
        assert rows[j]['group']!=r['group'];ix.append(j)
    return ix

def targets(rows,lex):
    out=[]
    for r in rows:
        raw=r['raw'];events=[]
        for m in WORD.finditer(raw):
            s,e=m.span();w=m.group()
            if s<H or e>=len(raw) or len(w)>20:continue
            hist=raw[:s]
            recent={v.group() for v in WORD.finditer(hist[-256:])}
            remote={v.group() for v in WORD.finditer(hist[:-256])}
            events.append(dict(start=s,end=e,word=w,ident=lex.ids.get(w,0),
                length='1-3' if len(w)<=3 else '4-6' if len(w)<=6 else '7-20',
                occurrence='recent' if w in recent else 'remote_only' if w in remote else 'absent'))
        out.append(events)
    return out

@torch.no_grad()
def evaluate(net,rows,ev,mode):
    offset={'local64':960,'local256':768}.get(mode,0)
    perm=swap_indices(rows)
    records=[]
    net.mode161='zero' if mode=='zero_ring' else 'correct'
    try:
        for i in range(0,len(rows),4):
            rr=rows[i:i+4];ee=ev[i:i+4]
            raw=[v['raw'] for v in rr]
            if mode=='wrong_remote':
                raw=[rows[perm[i+j]]['raw'][:768]+v[768:] for j,v in enumerate(raw)]
            assert all(a[768:]==r['raw'][768:] for a,r in zip(raw,rr))
            x=torch.tensor([list(v[offset:-1]) for v in raw])
            z,_=net.encode(x);law=net.byte(z).double().log_softmax(-1)
            gold=torch.tensor([list(r['raw'][H:]) for r in rr])
            p=law[:,H-offset-1:]
            nll=-p.gather(-1,gold[...,None]).squeeze(-1)
            for j,(r,events) in enumerate(zip(rr,ee)):
                starts=[e['start']-offset-1 for e in events]
                wr=[]
                if events:
                    head=net.wordhead(z[j,starts]).double().log_softmax(-1)
                    rank=head[:,1:].topk(5).indices+1
                    for k,e in enumerate(events):
                        s=e['start']-offset-1;w=e['word'];n=len(w)
                        y=torch.tensor(list(w))
                        first=-float(law[j,s,w[0]])
                        suffix=-float(law[j,s+1:s+n].gather(-1,y[1:,None]).sum()) if n>1 else 0.
                        end=-float(torch.logsumexp(law[j,s+n,torch.as_tensor(DELIMS)],0))
                        ident=e['ident']
                        wr.append(dict(length=e['length'],occurrence=e['occurrence'],known=bool(ident),
                            nll=first+suffix+end,first=first,suffix=suffix,end=end,
                            head_nll=-float(head[k,ident]),head1=bool(ident and rank[k,0]==ident),
                            head5=bool(ident and (rank[k]==ident).any())))
                records.append(dict(group=r['group'],offset=r['offset'],bits=float(nll[j].sum())/math.log(2),
                    bytes=T,byte1=int((p[j].argmax(-1)==gold[j]).sum()),events=wr))
    finally:net.mode161='correct'
    return records

def event_summary(ev):
    n=len(ev)
    if not n:return dict(n=0)
    return dict(n=n,known=sum(v['known'] for v in ev),
        **{k:float(np.mean([v[k] for v in ev])) for k in ('nll','first','suffix','end','head_nll','head1','head5')})

def summarize(rec):
    ev=[e for r in rec for e in r['events']];b=sum(r['bytes'] for r in rec)
    strata={}
    for key,values in [('length',('1-3','4-6','7-20')),('occurrence',('recent','remote_only','absent')),('known',(True,False))]:
        strata[key]={str(v):event_summary([e for e in ev if e[key]==v]) for v in values}
    return dict(passages=len(rec),groups=len({r['group'] for r in rec}),bytes=b,
        bpb=sum(r['bits'] for r in rec)/b,byte1=sum(r['byte1'] for r in rec)/b,
        words=event_summary(ev),strata=strata)

def paired(base,other):
    assert len(base)==len(other)
    groups={}
    for a,b in zip(base,other):
        assert (a['group'],a['offset'])==(b['group'],b['offset'])
        assert len(a['events'])==len(b['events'])
        g=groups.setdefault(a['group'],np.zeros(7))
        g[0]+=b['bits']-a['bits'];g[1]+=a['bytes']
        for x,y in zip(a['events'],b['events']):
            assert (x['length'],x['occurrence'],x['known'])==(y['length'],y['occurrence'],y['known'])
            g[2]+=y['nll']-x['nll'];g[3]+=float(y['head1'])-float(x['head1'])
            g[4]+=float(y['head5'])-float(x['head5']);g[5]+=1
            g[6]+=y['head_nll']-x['head_nll']
    m=np.array(list(groups.values()));rng=np.random.default_rng(17603)
    d=m[rng.integers(len(m),size=(3000,len(m)))].sum(1)
    ci=lambda v:np.quantile(v,[.025,.975]).tolist()
    return dict(delta_bpb=ci(d[:,0]/d[:,1]),delta_word_nll=ci(d[:,2]/d[:,5]),
        delta_head1=ci(d[:,3]/d[:,5]),delta_head5=ci(d[:,4]/d[:,5]),
        delta_head_nll=ci(d[:,6]/d[:,5]))

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','continuation','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2)
    sha=digest(a.parent);sha2=digest(a.continuation)
    ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    nextck=torch.load(a.continuation,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw172Diagnostic' and ck['native172']['selected']=='control'
    assert nextck['architecture']=='Raw173Diagnostic' and nextck['parent_sha256']==sha
    rows,dm=fixtures(a.books);chunks,_,tm=corpus(a.books,6000000)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);nc=ck['native158']
    assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    # Raw173 control is diagnostic, not a promoted parent.
    states={'raw172':ck['native172']['variants']['control'],'raw173_control':nextck['native173']['variants']['control']}
    report={}
    for domain,rr in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        ev=targets(rr,lex);assert sum(map(len,ev))>1000
        panel={}
        for name,c in states.items():
            net=Segment(len(lex.words),False).eval().requires_grad_(False);net.load_state_dict(c['state'])
            records={};summary={};ci={}
            for mode in ('correct','local256','local64','wrong_remote','zero_ring'):
                rec=evaluate(net,rr,ev,mode);records[mode]=rec;summary[mode]=summarize(rec)
                if mode!='correct':ci[mode]=paired(records['correct'],rec)
                print('RAW176_METRIC '+json.dumps(dict(domain=domain,model=name,mode=mode,summary=summary[mode],paired_ci=ci.get(mode))),flush=True)
            panel[name]=dict(summary=summary,counterfactual_ci=ci,records=records,optimizer_steps=c['optimizer_steps'])
        comp=paired(panel['raw172']['records']['correct'],panel['raw173_control']['records']['correct'])
        print('RAW176_COMPARE '+json.dumps(dict(domain=domain,raw173_minus_raw172=comp)),flush=True)
        report[domain]=dict(models=panel,comparison_ci=comp)
    assert digest(a.parent)==sha and digest(a.continuation)==sha2
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,continuation_sha256=sha2,reports=report,
        dev_manifest=dm,wiki_sha256=TEST_SHA,training=False,promotion=False),allow_nan=False))
    print('RAW176_FINAL '+json.dumps(dict(training=False,promotion=False,domains=list(report))),flush=True)
if __name__=='__main__':main()
