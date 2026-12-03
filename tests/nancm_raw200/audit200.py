"""Raw200: frozen conditional-information audit of Raw199.

Decompose standalone information, native lexical ranking and complete-word
event likelihood on identical held-out contexts. No fitting, scale selection,
or modification of either checkpoint. Pair swaps preserve the last two words.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from audit199 import ConditionalTransport
from audit128 import fixtures,DELIMS
from audit129 import corpus
from audit133 import Lexicon
from audit146 import TEST_SHA
from audit175 import Trie
from audit176 import H,book_panel,external_panel,targets
from audit178 import CachedTransport
from audit198 import pairs
from audit156 import D
from train115 import digest

@torch.no_grad()
def extract(parent,field,rows,ev):
    records=[];hist=[];base=[];known=[];escape=[];gold=[]
    maxerr=0.
    for at in range(0,len(rows),4):
        rr=rows[at:at+4];ee=ev[at:at+4]
        x=torch.tensor([list(r['raw'][:-1]) for r in rr])
        z,_,_,_,law=parent.core(x)
        native=parent.byte(z).double().log_softmax(-1)
        actual=law.double().log_softmax(-1)
        node=torch.zeros(len(x),dtype=torch.long)
        nodes=field.trie175.walk(x,node)
        old=torch.cat((node[:,None],nodes[:,:-1]),1)
        prev=torch.cat((torch.full_like(x[:,:1],256),x[:,:-1]),1)
        event=field.letters[prev]&~field.letters[x]
        held,_=field.semantic_field(field.terminal191[old],event,z,None)
        for b,(r,events) in enumerate(zip(rr,ee)):
            events=[e for e in events if e['ident']]
            if not events:continue
            s=torch.tensor([e['start']-1 for e in events]);p=parent.wordhead(z[b,s]).double().log_softmax(-1)
            gate=parent.gate175(z[b,s]).double().sigmoid().flatten()
            mass=gate*(1-p[:,0].exp())
            lp=p[:,1:].log_softmax(-1)
            for k,e in enumerate(events):
                start=e['start']-1;w=e['word'];length=len(w);y=e['ident']-1
                chars=torch.tensor(list(w))
                def word_event(v):
                    return v[b,start:start+length].gather(-1,chars[:,None]).sum()+torch.logsumexp(v[b,start+length,torch.as_tensor(DELIMS)],0)
                lnknown=mass[k].clamp_min(1e-300).log()
                lnescape=(1-mass[k]).clamp_min(1e-15).log()+word_event(native)
                truth=word_event(actual)
                err=float((torch.logaddexp(lnknown+lp[k,y],lnescape)-truth).abs())
                maxerr=max(maxerr,err);assert err<2e-4,err
                hist.append(held[b,start].clone());base.append(lp[k].float());known.append(lnknown.float());escape.append(lnescape.float());gold.append(y)
                records.append(dict(group=r['group'],occurrence=e['occurrence'],length=e['length'],ident=e['ident']))
    assert records
    return dict(h=torch.stack(hist),base=torch.stack(base),known=torch.stack(known),escape=torch.stack(escape),gold=torch.tensor(gold),records=records,maxerr=maxerr)

@torch.no_grad()
def scores(adapter,data,h):
    parts=[]
    for k in range(0,len(h),128):
        s=slice(k,k+128);y=data['gold'][s];base=data['base'][s]
        local,full=adapter.decompose(h[s]);d=full-local
        loc=local.log_softmax(-1);ful=full.log_softmax(-1)
        mix=(base+d).log_softmax(-1)
        row=torch.arange(len(y))
        lnknown=data['known'][s];lnescape=data['escape'][s]
        def nll(v):return -torch.logaddexp(lnknown+v[row,y],lnescape)
        # Report known-class lexical rank, not certified full vocabulary rank.
        parts.append(torch.stack((-loc[row,y],-ful[row,y],nll(base),nll(mix),
            (loc.argmax(-1)==y).float(),(ful.argmax(-1)==y).float(),
            (base.argmax(-1)==y).float(),(mix.argmax(-1)==y).float(),
            (base.topk(5).indices==y[:,None]).any(-1).float(),
            (mix.topk(5).indices==y[:,None]).any(-1).float()),1))
    return torch.cat(parts).double().numpy()

def ci(values,groups):
    grouped={}
    for value,g in zip(values,groups):
        q=grouped.setdefault(g,[0.,0]);q[0]+=float(value);q[1]+=1
    a=np.asarray(list(grouped.values()))
    rng=np.random.default_rng(20001)
    b=a[rng.integers(len(a),size=(2000,len(a)))].sum(1)
    return np.quantile(b[:,0]/b[:,1],[.025,.975]).tolist()

def summarize(values,records):
    groups=[r['group'] for r in records]
    a=values.mean(0);stand=values[:,0]-values[:,1];native=values[:,2]-values[:,3]
    return dict(n=len(values),local_ce=a[0],full_ce=a[1],standalone_gain=float(stand.mean()),
        standalone_ci=ci(stand,groups),native_ce=a[2],integrated_ce=a[3],
        integrated_gain=float(native.mean()),integrated_ci=ci(native,groups),
        local_top1=a[4],full_top1=a[5],native_head1=a[6],integrated_head1=a[7],
        native_head5=a[8],integrated_head5=a[9],
        gain_agreement=float(((stand>0)==(native>0)).mean()))

def panel_summary(v,records):
    out={'all':summarize(v,records)}
    for key,values in [('occurrence',['absent','recent','remote_only']),('length',['1-3','4-6','7-20'])]:
        for value in values:
            ix=[i for i,r in enumerate(records) if r[key]==value]
            if ix:out[key+'_'+value]=summarize(v[ix],[records[i] for i in ix])
    return out

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','progress','books','wiki','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(20000)
    sha=digest(a.parent);psha=digest(a.progress)
    ck=torch.load(a.parent,map_location='cpu',weights_only=True);p=torch.load(a.progress,map_location='cpu',weights_only=True)
    assert p['architecture']=='Raw199ConditionalInformation' and p['completed_steps']==2048
    assert p['identity']['parent_sha256']==sha and digest(a.wiki)==TEST_SHA
    chunks,_,tm=corpus(a.books,6000000);_,dm=fixtures(a.books)
    assert not {r['sha256'] for r in tm+p['identity']['train_manifest']}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==p['identity']['words']==ck['native158']['words']
    trie=Trie(lex.words);state=ck['native189']['variants']['spelling']['state']
    parent=CachedTransport(len(lex.words),trie);parent.load_state_dict(state);parent.eval().requires_grad_(False)
    models={}
    for name,ordered in [('unordered',False),('ordered',True)]:
        m=ConditionalTransport(len(lex.words),trie,ordered)
        missing=m.load_state_dict(state,strict=False)
        assert not missing.unexpected_keys and all(k.startswith('residual193.') for k in missing.missing_keys)
        m.residual193.load_state_dict(p['variants'][name]['residual'])
        m.eval().requires_grad_(False);models[name]=m
    report={}
    for domain,rows in [('books_dev',book_panel(a.books,dm)),('wikitext_test',external_panel(a.wiki))]:
        d=extract(parent,models['ordered'],rows,targets(rows,lex));h=d['h'];rec=d['records'];y=d['gold']
        absent=torch.tensor([r['occurrence']=='absent' for r in rec])
        i,j=pairs(h,y,absent,[r['group'] for r in rec])
        swapped=h.clone();swapped[i]=h[j];swapped[j]=h[i]
        assert torch.equal(swapped[:,-2:],h[:,-2:])
        ix=torch.cat((i,j)).numpy();sr=[rec[k] for k in ix]
        rev=torch.cat((h[:,:-2].flip(-1),h[:,-2:]),1)
        panel=dict(n=len(h),same_suffix_pairs=len(i),max_native_decomposition_error=d['maxerr'],models={})
        for name,m in models.items():
            adapter=m.residual193
            correct=scores(adapter,d,h);reverse=scores(adapter,d,rev)
            assert np.max(np.abs(correct[:,0]-reverse[:,0]))<1e-5
            summary=panel_summary(correct,rec)
            groups=[r['group'] for r in rec]
            summary['reversal']=dict(standalone_nll_increase=float((reverse[:,1]-correct[:,1]).mean()),
                standalone_ci=ci(reverse[:,1]-correct[:,1],groups),
                integrated_nll_increase=float((reverse[:,3]-correct[:,3]).mean()),
                integrated_ci=ci(reverse[:,3]-correct[:,3],groups))
            if len(ix):
                other=scores(adapter,d,swapped)
                assert np.max(np.abs(correct[:,0]-other[:,0]))<1e-5
                summary['same_suffix_swap']=dict(n=len(ix),
                    standalone_nll_increase=float((other[ix,1]-correct[ix,1]).mean()),
                    standalone_ci=ci(other[ix,1]-correct[ix,1],[r['group'] for r in sr]),
                    integrated_nll_increase=float((other[ix,3]-correct[ix,3]).mean()),
                    integrated_ci=ci(other[ix,3]-correct[ix,3],[r['group'] for r in sr]))
            panel['models'][name]=summary
            print('RAW200_FIELD '+json.dumps(dict(domain=domain,model=name,**summary),allow_nan=False),flush=True)
        report[domain]=panel
        print('RAW200_PANEL '+json.dumps(dict(domain=domain,n=panel['n'],same_suffix_pairs=len(i),max_native_decomposition_error=d['maxerr'])),flush=True)
    assert digest(a.parent)==sha and digest(a.progress)==psha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,progress_sha256=psha,report=report,training=False,promotion=False),indent=2,allow_nan=False))
    print('RAW200_FINAL '+json.dumps(dict(training=False,promotion=False,domains=list(report))),flush=True)
if __name__=='__main__':main()
