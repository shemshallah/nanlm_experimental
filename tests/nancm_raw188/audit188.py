"""Raw188: exact complete-word mixture responsibility and context audit.
Frozen checkpoints only. Evaluate the actual transport probability law,
not just the underlying native byte head. Separate lexical identity mass
from escape spelling mass; check the decomposition against the integrated
autoregressive product for every observed complete word.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from audit128 import fixtures,DELIMS
from audit129 import corpus
from audit133 import Lexicon
from audit146 import TEST_SHA
from audit171 import Segment
from audit175 import Trie
from audit176 import H,T,book_panel,external_panel,targets,swap_indices
from audit178 import CachedTransport
from train115 import digest

@torch.no_grad()
def evaluate(net,rows,events,mode,transport):
    offset=H-256 if mode=='local256' else 0
    perm=swap_indices(rows)
    records=[]
    for i in range(0,len(rows),4):
        rr=rows[i:i+4];ee=events[i:i+4]
        raw=[r['raw'] for r in rr]
        if mode=='wrong_remote':
            raw=[rows[perm[i+j]]['raw'][:H-256]+v[H-256:] for j,v in enumerate(raw)]
        assert all(v[H-256:]==r['raw'][H-256:] for v,r in zip(raw,rr))
        x=torch.tensor([list(v[offset:-1]) for v in raw])
        z,_,_,_,law=net.core(x)
        law=law.double().log_softmax(-1)
        native=net.byte(z).double().log_softmax(-1)
        gold=torch.tensor([list(r['raw'][H:]) for r in rr])
        nll=-law[:,H-offset-1:].gather(-1,gold[...,None]).squeeze(-1)
        for j,(r,ev) in enumerate(zip(rr,ee)):
            wr=[]
            if ev:
                starts=[e['start']-offset-1 for e in ev]
                head=net.wordhead(z[j,starts]).double().softmax(-1)
                rank=head[:,1:].topk(5).indices+1
                alpha=net.gate175(z[j,starts]).double().sigmoid().flatten() if transport else torch.zeros(len(ev),dtype=torch.float64)
                escape=1-alpha*(1-head[:,0])
                for k,e in enumerate(ev):
                    s=starts[k];w=e['word'];n=len(w);ident=e['ident']
                    y=torch.tensor(list(w))
                    def mass(p):
                        first=p[j,s,w[0]]
                        suffix=p[j,s+1:s+n].gather(-1,y[1:,None]).sum() if n>1 else first*0
                        end=torch.logsumexp(p[j,s+n,torch.as_tensor(DELIMS)],0)
                        return first,suffix,end
                    first,suffix,end=mass(law)
                    actual=first+suffix+end
                    native_log=sum(mass(native))
                    lexmass=alpha[k]*head[k,ident] if ident else alpha[k]*0
                    escape_log=escape[k].log()+native_log
                    total=torch.logaddexp(lexmass.log(),escape_log)
                    # The integrated transport law must telescope to the
                    # exact prior word mass plus native escape event mass.
                    err=float((actual-total).abs())
                    assert err<2e-4,(mode,w,err,float(actual),float(total))
                    posterior=float((lexmass.log()-total).exp())
                    wr.append(dict(length=e['length'],occurrence=e['occurrence'],known=bool(ident),
                        nll=float(-actual),native_nll=float(-native_log),gain=float(actual-native_log),
                        first=float(-first),suffix=float(-suffix),end=float(-end),
                        gate=float(alpha[k]),escape=float(escape[k]),posterior=posterior,
                        head_nll=float(-head[k,ident].log()),head1=bool(ident and rank[k,0]==ident),
                        head5=bool(ident and (rank[k]==ident).any()),decomposition_error=err))
            records.append(dict(group=r['group'],offset=r['offset'],bits=float(nll[j].sum())/math.log(2),
                bytes=T,events=wr))
    return records

def event_summary(ev):
    if not ev:return dict(n=0)
    keys=('nll','native_nll','gain','first','suffix','end','gate','escape','posterior','head_nll','head1','head5')
    return dict(n=len(ev),known=sum(e['known'] for e in ev),
        **{k:float(np.mean([e[k] for e in ev])) for k in keys},
        max_decomposition_error=max(e['decomposition_error'] for e in ev))

def summarize(rec):
    ev=[e for r in rec for e in r['events']];b=sum(r['bytes'] for r in rec)
    strata={}
    for key,values in [('length',('1-3','4-6','7-20')),('occurrence',('recent','remote_only','absent')),('known',(True,False))]:
        strata[key]={str(v):event_summary([e for e in ev if e[key]==v]) for v in values}
    strata['known_absent']=event_summary([e for e in ev if e['known'] and e['occurrence']=='absent'])
    return dict(passages=len(rec),groups=len({r['group'] for r in rec}),bytes=b,
        bpb=sum(r['bits'] for r in rec)/b,words=event_summary(ev),strata=strata)

def paired(a,b):
    assert len(a)==len(b)
    groups={}
    for x,y in zip(a,b):
        assert (x['group'],x['offset'])==(y['group'],y['offset'])
        assert len(x['events'])==len(y['events'])
        g=groups.setdefault(x['group'],np.zeros(8))
        g[:2]+=[y['bits']-x['bits'],x['bytes']]
        for u,v in zip(x['events'],y['events']):
            assert (u['known'],u['length'],u['occurrence'])==(v['known'],v['length'],v['occurrence'])
            g[2:4]+=[v['nll']-u['nll'],1]
            g[4:6]+=[v['posterior']-u['posterior'],1]
            if u['known'] and u['occurrence']=='absent':g[6:8]+=[v['nll']-u['nll'],1]
    z=np.array(list(groups.values()));rng=np.random.default_rng(18801)
    d=z[rng.integers(len(z),size=(3000,len(z)))].sum(1)
    return {k:np.quantile(d[:,i]/d[:,i+1].clip(min=1),[.025,.975]).tolist()
        for k,i in [('delta_bpb',0),('delta_nll',2),('delta_posterior',4),('delta_known_absent_nll',6)]}

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw180Diagnostic' and ck['native180']['selected']=='word_cycle'
    assert digest(a.wiki)==TEST_SHA
    _,dm=fixtures(a.books);chunks,_,tm=corpus(a.books,6000000)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==ck['native158']['words'] and lex.inputs==ck['native158']['inputs']
    trie=Trie(lex.words)
    variants=[('raw172',ck['native172']['variants']['control'],False),
        ('raw175',ck['native175']['variants']['transport'],True),
        ('raw180',ck['native180']['variants']['word_cycle'],True)]
    report={}
    for domain,rows in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        ev=targets(rows,lex);assert sum(map(len,ev))>1000
        panel={}
        for name,c,transport in variants:
            m=CachedTransport(len(lex.words),trie) if transport else Segment(len(lex.words),False)
            m.load_state_dict(c['state']);m.eval().requires_grad_(False)
            records={};summary={};ci={}
            for mode in ('correct','local256','wrong_remote'):
                rec=evaluate(m,rows,ev,mode,transport)
                records[mode]=rec;summary[mode]=summarize(rec)
                if mode!='correct':ci[mode]=paired(records['correct'],rec)
                print('RAW188_METRIC '+json.dumps(dict(domain=domain,model=name,mode=mode,summary=summary[mode],
                    paired_ci=ci.get(mode)),allow_nan=False),flush=True)
            panel[name]=dict(summary=summary,records=records,context_ci=ci,optimizer_steps=c['optimizer_steps'])
            if name!='raw172':
                cross=paired(panel['raw172']['records']['correct'],records['correct'])
                print('RAW188_COMPARE '+json.dumps(dict(domain=domain,model=name,versus='raw172',**cross)),flush=True)
                panel[name]['versus_raw172']=cross
        report[domain]=panel
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,wiki_sha256=TEST_SHA,report=report,
        dev_manifest=dm,training=False,promotion=False),allow_nan=False))
    print('RAW188_FINAL '+json.dumps(dict(training=False,promotion=False,checkpoint_unchanged=True)),flush=True)
if __name__=='__main__':main()
