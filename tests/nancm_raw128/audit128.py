"""Independent raw-text audit for v126 and v127.
No chat wrappers, no EOT added to book text, no target bytes in the prefix.
Book split matches v127's stable filename hash. Report bounded beam word
accuracy as approximate search, not exact marginal top-k.
"""
import argparse,hashlib,json,re
from pathlib import Path
import numpy as np
import torch
from field125 import Chat125
from field127 import Chat127
from train126 import score
from train119 import generate

LETTERS=np.array(list(b'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'),dtype=np.int64)
DELIMS=np.array([i for i in range(256) if i not in set(LETTERS)],dtype=np.int64)
WORD=re.compile(rb'(?<= )[A-Za-z]{1,20}(?=[^A-Za-z])')

def fixtures(root):
    seen=set();dev=[];sources=[]
    for f in sorted(root.rglob('*.txt')):
        raw=f.read_bytes();sha=hashlib.sha256(raw).hexdigest()
        if sha in seen:continue
        seen.add(sha)
        key=hashlib.sha256(f.stem.encode()).hexdigest()
        if int(key[:8],16)%10!=0:continue
        if len(raw)<2048:continue
        raw=re.sub(rb'\s+',b' ',raw)
        if len(raw)<2048:continue
        # Stable interior positions, not the first four sentences used by v127.
        rng=np.random.default_rng(int(key[8:16],16))
        matches=list(WORD.finditer(raw, max(512,len(raw)//10),len(raw)-256))
        if not matches:continue
        m=matches[int(rng.integers(len(matches)))]
        at=m.start()
        dev.append(dict(book=f.stem,sha=sha,context=raw[at-256:at],target=raw[at:at+128],word=m.group()))
        sources.append(dict(book=f.stem,sha256=sha,offset=at))
    assert len(dev)>=32
    assert len({r['book'] for r in dev})==len(dev)
    return dev,sources

@torch.no_grad()
def word_search(net,prompt,width=5,budget=20):
    state,anchor,q=net.prefill(prompt)
    active=[(0.,b'',state,np.asarray(q))]
    finished={}
    for depth in range(budget+1):
        candidates=[]
        for logp,word,st,q in active:
            if word:
                end=float(q[DELIMS].sum())
                if end>0:finished[word]=logp+np.log(end)
            if depth==budget:continue
            ix=LETTERS[np.argsort(q[LETTERS])[-width:]]
            for b in ix:
                if q[b]>0:candidates.append((logp+np.log(q[b]),word+bytes([b]),st,int(b)))
        candidates.sort(key=lambda x:x[0],reverse=True)
        top=candidates[:width]
        best=sorted(finished.values(),reverse=True)
        if len(best)>=width and (not top or top[0][0]<=best[width-1]):break
        active=[]
        for logp,word,st,b in top:
            nxt,q=net.advance(st,anchor,b)
            active.append((logp,word,nxt,np.asarray(q)))
        if not active:break
    return sorted(finished,key=finished.get,reverse=True)[:width]

@torch.no_grad()
def run(net,rows):
    report={}
    for ctx in (64,256):
        rr=[(r['context'][-ctx:],r['target'],r['book'],'raw_book') for r in rows]
        metrics=score(net,rr)['overall']
        records=[]
        for r in rows[:48]:
            p=r['context'][-ctx:]
            words=word_search(net,p)
            raw,_=generate(net,p,96)
            grams=[raw[j:j+4] for j in range(max(0,len(raw)-3))]
            records.append(dict(book=r['book'],prefix=p.decode(errors='replace'),target=r['word'].decode(),
                beam=[w.decode() for w in words],top1=bool(words and words[0]==r['word']),
                top5=r['word'] in words,raw=raw.decode(errors='replace'),
                repeat=1-len(set(grams))/max(1,len(grams)) if grams else 0.))
        metrics.update(word_n=len(records),word_beam_top1=sum(r['top1'] for r in records)/len(records),
            word_beam_top5=sum(r['top5'] for r in records)/len(records),
            mean_repeat=float(np.mean([r['repeat'] for r in records])))
        report[str(ctx)]=dict(metrics=metrics,records=records)
        print('RAW128_METRIC '+json.dumps(dict(context=ctx,**metrics)),flush=True)
        for r in records[:8]:print('RAW128_GENERATION '+json.dumps(dict(context=ctx,**r)),flush=True)
    return report

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--books',type=Path,required=True);ap.add_argument('--v126',type=Path,required=True)
    ap.add_argument('--v127',type=Path);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    torch.set_num_threads(2)
    rows,sources=fixtures(a.books)
    print('RAW128_DATA '+json.dumps(dict(books=len(rows),target_bytes=sum(len(r['target']) for r in rows))),flush=True)
    results={}
    for label,path,cls in [('v126',a.v126,Chat125),('v127',a.v127,Chat127)]:
        if path is None or not path.exists():continue
        ck=torch.load(path,map_location='cpu',weights_only=True)
        net=cls().eval().requires_grad_(False);net.scale125=1.
        if label=='v127':net.scale127=1.
        net.load_state_dict(ck['chat'+label[1:]])
        # Raw-prefix batch and rollout must agree before reporting metrics.
        from field96 import batch
        with torch.no_grad():
            for r in rows[:3]:
                p=r['context'];y=r['target'][:12];x,t,n=batch([(p,y,'','')])
                law=net(x,n).double().softmax(-1);st,an,q=net.prefill(p)
                for j,b in enumerate(y):
                    np.testing.assert_allclose(q,law[0,len(p)-1+j].numpy(),rtol=2e-4,atol=2e-6)
                    st,q=net.advance(st,an,b)
        print('RAW128_MODEL '+label,flush=True)
        results[label]=run(net,rows)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(book_manifest=sources,search='ASCII-letter word, non-letter termination; beam width 5, max 20 letters; approximate top-k, case sensitive',results=results),indent=2,allow_nan=False))
if __name__=='__main__':main()
