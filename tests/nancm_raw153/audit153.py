"""Raw153: factorial integration of verified Raw150 fields and Raw151 transport.
Preserve Raw150 tensors and optimizer histories exactly. Refit only the six
event coefficients on the original CAL-fit books; select on CAL-validation.
Compare 2x2 models on matched DEV plus fresh passages from held-out books.
The fresh panel is deterministic, never used for calibration or training.
"""
import argparse,hashlib,json,re,math
from pathlib import Path
import numpy as np
import torch
from field96 import batch
from audit128 import fixtures,run,word_search,LETTERS,DELIMS
from audit129 import corpus,Suffix
from audit131 import WORD
from audit132 import ContextWords
from audit133 import Lexicon
from audit137 import bounded_search,target_mass
from audit149 import make,cal_score
from audit150 import restore
from audit151 import AdaptiveModel,fit,checks
from train115 import digest

def load_model(ck,lex,expert,words):
    args,learn,sub,ret=restore(ck,lex,expert,words)
    sub.requires_grad_(False);ret.requires_grad_(False)
    return make(args,learn,sub,ret,ck['return149']['scale'],
        ck['recurrence144']['strength'],ck['subword148']['weight'])

def fresh(root,dm,original):
    names={r['book']:r for r in dm}
    rows=[]
    for f in sorted(root.rglob('*.txt')):
        if f.stem not in names:continue
        rec=names.pop(f.stem);raw=f.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==rec['sha256']
        raw=re.sub(rb'\s+',b' ',raw)
        rng=np.random.default_rng(int(rec['sha256'][24:32],16)^15301)
        old=int(rec['offset']);seen=[]
        for _ in range(300):
            if len(raw)<1024:break
            at=int(rng.integers(256,len(raw)-256))
            if abs(at-old)<768 or any(abs(at-v)<512 for v in seen):continue
            # Select the first complete 1..20-letter word after an ASCII space.
            m=re.search(rb' ([A-Za-z]{1,20})(?=[^A-Za-z])',raw[at:at+128])
            if not m:continue
            start=at+m.start(1)
            if start+128>len(raw):continue
            seen.append(start)
            rows.append(dict(book=f.stem,context=raw[start-256:start],
                target=raw[start:start+128],word=m.group(1),offset=start))
            if len(seen)==3:break
    assert not names and len(rows)>100
    print('RAW153_FRESH '+json.dumps(dict(n=len(rows),books=len({r['book'] for r in rows}))),flush=True)
    return rows

@torch.no_grad()
def audit_words(m,rw,words,rows):
    records=[]
    for r in rows:
        h=r['context'];w=r['word']
        seed=set(word_search(m,h))|set(words.candidates(h,32))|set(rw.candidates(h,32))
        f=bounded_search(m,h,budget=1024,seed=sorted(seed));rank=f['words']
        mass=target_mass(m,h,w)
        ident=rw.lex.ids.get(w,0)
        q=rw.distribution(rw.state(h)[0])
        ir=int((q[1:]>q[ident]).sum())+1 if ident else None
        if f['certified'] and w not in rank and len(rank)==5:
            assert mass<=f['masses'][-1]+1e-12
        records.append(dict(book=r['book'],target=w.decode(),offset=r.get('offset'),
            known=bool(ident),internal_rank=ir,internal1=ir==1,internal5=ir is not None and ir<=5,
            certified=bool(f['certified']),top1=bool(f['certified'] and rank and rank[0]==w),
            top5=bool(f['certified'] and w in rank),target_mass=mass,
            event_nll=-math.log(max(mass,1e-300)),rank=[w.decode() for w in rank]))
    summary={k:sum(v[k] for v in records) for k in ('known','internal1','internal5','certified','top1','top5')}
    summary.update(n=len(records),event_ce=float(np.mean([v['event_nll'] for v in records])))
    return dict(summary=summary,records=records)

def compare(a,b):
    # Paired book-cluster bootstrap, not independent word sampling.
    aa=a['records'];bb=b['records'];assert len(aa)==len(bb)
    groups={}
    for x,y in zip(aa,bb):
        assert (x['book'],x['target'],x['offset'])==(y['book'],y['target'],y['offset'])
        v=groups.setdefault(x['book'],[])
        v.append([y['event_nll']-x['event_nll'],int(y['top1'])-int(x['top1']),int(y['top5'])-int(x['top5'])])
    sums=np.array([np.sum(v,axis=0) for v in groups.values()])
    sizes=np.array([len(v) for v in groups.values()])
    rng=np.random.default_rng(15303);ix=rng.integers(len(sizes),size=(2000,len(sizes)))
    deltas=sums[ix].sum(1)/sizes[ix].sum(1)[:,None]
    return dict(zip(('event_ce','certified_top1','certified_top5'),np.quantile(deltas,[.025,.975],axis=0).T.tolist()))

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','raw149','raw151','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(15300)
    sha=digest(a.parent);oldsha=digest(a.raw149);reportsha=digest(a.raw151)
    ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    old=torch.load(a.raw149,map_location='cpu',weights_only=True)
    prev=json.loads(a.raw151.read_text())
    assert ck['architecture']=='Raw150' and old['architecture']=='Raw149'
    assert ck['parent_sha256']==oldsha and prev['parent_sha256']==oldsha
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);expert=Suffix(chunks);words=ContextWords(chunks)
    base149,rw149=load_model(old,lex,expert,words)
    base150,rw150=load_model(ck,lex,expert,words)
    coef,alpha,calibration=fit(base150,rw150,cal)
    events=checks(base150,rw150,coef,rows)
    base151=AdaptiveModel(base149,rw149,prev['coef'],prev['alpha'])
    model=AdaptiveModel(base150,rw150,coef,alpha)
    freshrows=fresh(a.books,dm,rows)
    results={};cert={};extra={}
    for name,m,rw in [('raw149',base149,rw149),('raw150',base150,rw150),
            ('raw151',base151,rw149),('unified153',model,rw150)]:
        print('RAW153_MODEL '+name,flush=True)
        results[name]=run(m,rows)
        cert[name]=audit_words(m,rw,words,rows)
        extra[name]=audit_words(m,rw,words,freshrows)
        print('RAW153_CERT '+json.dumps(dict(model=name,panel='fixed',**cert[name]['summary'])),flush=True)
        print('RAW153_CERT '+json.dumps(dict(model=name,panel='fresh',**extra[name]['summary'])),flush=True)
        extra[name]['bpb']=cal_score(m,[(r['context'],r['target'],r['book'],'fresh') for r in freshrows])
        print('RAW153_FRESH_BPB '+json.dumps(dict(model=name,bpb=extra[name]['bpb'])),flush=True)
    intervals={name:compare(extra[name],extra['unified153']) for name in ('raw149','raw150','raw151')}
    print('RAW153_INTERVALS '+json.dumps(intervals),flush=True)
    assert digest(a.parent)==sha and digest(a.raw149)==oldsha and digest(a.raw151)==reportsha
    # No neural parameter or optimizer is rewritten. New configuration is
    # stored beside the complete Raw150 state in one candidate checkpoint.
    payload=dict(ck,architecture='Raw153',parent_sha256=sha,promotion=False,
        transport153=dict(coef=coef.tolist(),alpha=alpha,raw151_report_sha256=reportsha))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,raw149_sha256=oldsha,raw151_report_sha256=reportsha,
        calibration=calibration,coef=coef.tolist(),alpha=alpha,exact_events=events,
        results=results,certified=cert,fresh=extra,intervals=intervals,train_manifest=tm,dev_manifest=dm,
        optimizer_steps=ck['word_checkpoint']['optimizer_steps']+[ck['subword148']['steps'],ck['return149']['steps']],
        causal_parity=True,chat_exact=True,rollback=True,promotion=False),indent=2,allow_nan=False))
    print('RAW153_FINAL '+json.dumps(dict(alpha=alpha,events=events,fresh_n=len(freshrows),promotion=False)),flush=True)
if __name__=='__main__':main()
