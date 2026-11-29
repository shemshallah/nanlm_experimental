"""Raw137: probability-bounded open-vocabulary word search.

Read-only inference extension for the verified unified Raw134 checkpoint.
A word event is 1..20 ASCII letters followed by any non-letter. Every
unfinished prefix has an admissible upper bound equal to its probability.
A certificate requires the fifth finished probability to strictly exceed
all pending prefix bounds. No target is used by the search.
"""
import argparse,heapq,json,math
from pathlib import Path
import numpy as np
import torch
from field127 import Chat127
from audit128 import fixtures,word_search,LETTERS,DELIMS
from audit129 import corpus,Suffix
from audit130 import Gate
from audit132 import ContextWords
from audit133 import Lexicon,NeuralWords,NeuralMix
from audit134 import Field134
from train115 import digest

@torch.no_grad()
def bounded_search(net,prompt,k=5,maxlen=20,budget=1024,seed=()):
    state,anchor,q=net.prefill(prompt)
    cache={b'':(state,np.asarray(q,dtype=np.float64),1.)}
    done={};calls=0
    def obtain(w):
        nonlocal calls
        if w not in cache:
            if calls>=budget:return None
            parent=obtain(w[:-1])
            if parent is None or calls>=budget:return None
            st,law,prob=parent;b=w[-1]
            nxt,nq=net.advance(st,anchor,b);calls+=1
            cache[w]=(nxt,np.asarray(nq,dtype=np.float64),prob*float(law[b]))
        return cache[w]
    def finish(w,record):
        _,q,p=record
        if w:
            done[w]=p*float(q[DELIMS].sum())
    for w in seed:
        if not w or len(w)>maxlen or any(b not in LETTERS for b in w):continue
        v=obtain(w)
        if v is None:break
        finish(w,v)
    heap=[(-1.,b'')]
    while heap:
        top=heapq.nsmallest(k,done,key=lambda w:(-done[w],w))
        if len(top)==k and done[top[-1]]>-heap[0][0]:break
        neg,w=heapq.heappop(heap)
        rec=obtain(w)
        if rec is None:
            heapq.heappush(heap,(neg,w));break
        st,q,p=rec
        assert abs(p+neg)<1e-10
        assert np.isfinite(q).all() and (q>=0).all() and abs(q.sum()-1)<1e-6
        finish(w,rec)
        if len(w)==maxlen:continue
        for b in LETTERS:
            bound=p*float(q[b])
            if bound>0:heapq.heappush(heap,(-bound,w+bytes([int(b)])))
    top=heapq.nsmallest(k,done,key=lambda w:(-done[w],w))
    remaining=-heap[0][0] if heap else 0.
    certified=(not heap or (len(top)==k and done[top[-1]]>remaining))
    return dict(words=top,masses=[done[w] for w in top],certified=certified,
        calls=calls,frontier_bound=remaining,finished=len(done),frontier=len(heap))

@torch.no_grad()
def target_mass(net,prompt,word):
    """Diagnostic only, after search: probability of the observed word event."""
    st,an,q=net.prefill(prompt);p=1.
    for b in word:
        p*=float(q[b]);st,q=net.advance(st,an,b)
    return p*float(q[DELIMS].sum())

def self_test():
    class Toy:
        def q(self,h):
            q=np.zeros(256)
            if not h:q[97]=.6;q[98]=.3;q[32]=.1
            elif h==b'a':q[97]=.25;q[98]=.25;q[32]=.5
            elif h==b'b':q[97]=.1;q[98]=.2;q[32]=.7
            else:q[32]=1.
            return q
        def prefill(self,p):return b'',None,self.q(b'')
        def advance(self,s,a,b):
            s=s+bytes([b]);return s,self.q(s)
    toy=Toy()
    brute=sorted([(w,target_mass(toy,b'',w)) for w in (b'a',b'b',b'aa',b'ab',b'ba',b'bb')],key=lambda x:(-x[1],x[0]))
    r=bounded_search(toy,b'',k=5,maxlen=2,budget=32,seed=[b'bb'])
    assert r['certified'] and r['words']==[w for w,p in brute[:5]]
    np.testing.assert_allclose(r['masses'],[p for w,p in brute[:5]],atol=1e-15)
    r=bounded_search(toy,b'',k=5,maxlen=2,budget=1)
    assert not r['certified'] and r['calls']<=1
    print('RAW137_PREFLIGHT '+json.dumps(dict(exhaustive_match=True,budget_guard=True,certificate=True)),flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--budget',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2);self_test()
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True);wc=ck['word_checkpoint']
    assert ck['architecture'] in ('Raw134','Raw135')
    net=Chat127().eval().requires_grad_(False);net.load_state_dict(ck['chat_checkpoint']['chat127']);net.scale127=1.
    gate=Gate().eval().requires_grad_(False);gate.load_state_dict(ck['selector_checkpoint']['gate130'])
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    expert=Suffix(chunks);words=ContextWords(chunks);lex=Lexicon(chunks)
    assert lex.words==wc['words'] and lex.inputs==wc['inputs']
    field=Field134(len(lex.inputs),len(lex.words)).eval().requires_grad_(False)
    field.load_state_dict(wc['field134']);field.scale134=1.
    learn=NeuralWords(lex,field)
    model=NeuralMix(net,expert,gate,words,wc['weight131'],learn,wc['weight134'])
    records=[]
    for i,r in enumerate(rows):
        p=r['context'];target=r['word']
        beam=word_search(model,p)
        proposed=set(beam)|set(words.candidates(p,32))|set(learn.candidates(p,32))
        found=bounded_search(model,p,budget=a.budget,seed=sorted(proposed))
        rank=found['words']
        mass=target_mass(model,p,target)
        item=dict(book=r['book'],target=target.decode(),beam=[w.decode() for w in beam],
            ranked=[w.decode() for w in rank],masses=found['masses'],target_mass=mass,
            beam1=bool(beam and beam[0]==target),beam5=target in beam,
            top1=bool(rank and rank[0]==target),top5=target in rank,
            target_excluded_by_certified_rank=bool(found['certified'] and target not in rank),
            candidate_hit=target in proposed,certified=found['certified'],calls=found['calls'],
            frontier_bound=found['frontier_bound'],finished=found['finished'],frontier=found['frontier'])
        if found['certified'] and target not in rank and len(rank)==5:
            assert mass<=found['masses'][-1]+1e-12
        records.append(item)
        if i==0 or (i+1)%8==0:
            print('RAW137_PROGRESS '+json.dumps(dict(n=i+1,certified=sum(z['certified'] for z in records),
                beam5=sum(z['beam5'] for z in records),top5=sum(z['top5'] for z in records))),flush=True)
    summary={k:sum(r[k] for r in records) for k in ('beam1','beam5','top1','top5','candidate_hit','certified','target_excluded_by_certified_rank','calls')}
    summary['n']=len(records);summary['budget_per_word']=a.budget
    summary['matched48']={k:sum(r[k] for r in records[:48]) for k in ('beam1','beam5','top1','top5','certified')}
    summary['matched48']['n']=48
    assert digest(a.parent)==sha
    print('RAW137_FINAL '+json.dumps(summary),flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,summary=summary,records=records,dev_manifest=dm,
        definition='1..20 ASCII letters followed by nonletter; certified if no unexplored prefix can outrank kth word',
        promotion=False),indent=2,allow_nan=False))
if __name__=='__main__':main()
