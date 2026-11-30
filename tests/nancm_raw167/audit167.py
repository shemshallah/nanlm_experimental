"""Raw167: matched ordinary-word event discrimination from verified Raw162.
No added inference machinery. Train the actual byte law to rank gold words
over native greedy and auxiliary-head competitors, including OOV targets.
All four native optimizer histories restored independently in both arms.
"""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from audit128 import fixtures,run,LETTERS,DELIMS
from audit129 import corpus
from audit131 import WORD
from audit133 import Lexicon
from audit135 import expanded
from audit153 import fresh
from audit156 import sample,word_panel,audit,stochastic
from audit157 import parity
from audit158 import word_batch,event_scores,event_check
from audit162 import SupervisedRing,objective
from audit166 import make,steps,pointers,gen_panel
from train126 import score
from train115 import digest

@torch.no_grad()
def native_competitors(net,z,st,maxlen=16):
    # Start from the highest-probability letter in the native byte law.
    # Two different first letters yield distinct candidate words.
    letters=torch.as_tensor(LETTERS,device=z.device)
    delim=torch.as_tensor(DELIMS,device=z.device)
    first=letters[net.byte(z).index_select(-1,letters).topk(2).indices].reshape(-1)
    state=tuple(s.repeat_interleave(2,0) for s in st)
    words=[bytearray([int(v)]) for v in first]
    alive=torch.ones(len(words),dtype=torch.bool,device=z.device)
    token=first[:,None]
    for _ in range(maxlen-1):
        h,state=net.encode(token,state)
        law=net.byte(h[:,-1]).softmax(-1)
        lp,ix=law.index_select(-1,letters).max(-1)
        end=law.index_select(-1,delim).sum(-1)
        alive=alive&(lp>end)
        token=letters[ix][:,None]
        for j,b in enumerate(token[:,0].tolist()):
            if bool(alive[j]):words[j].append(b)
        if not alive.any():break
    return [bytes(w) for w in words]

def ranked_objective(net,source,lex,rng,broad):
    h,gold=word_batch(source,rng,n=12,context=256)
    z,st=net.encode(h);z=z[:,-1];logits=net.byte(z)
    truth=event_scores(net,logits,st,gold)
    ce=-truth.mean()
    if not broad:return ce,ce.detach()*0.,0
    with torch.no_grad():
        native=native_competitors(net,z,st)
        top=net.wordhead(z)[:,1:].topk(4).indices
        candidates=[];owners=[]
        for i,w in enumerate(gold):
            words=list(dict.fromkeys(native[2*i:2*i+2]+[lex.words[j] for j in top[i].tolist()]))
            words=[v for v in words if v!=w][:4]
            assert words
            candidates.extend(words);owners.extend([i]*len(words))
    ix=torch.tensor(owners,device=z.device)
    state=tuple(s.index_select(0,ix) for s in st)
    wrong=event_scores(net,logits.index_select(0,ix),state,candidates)
    # Smooth pairwise ranking on exact autoregressive event probabilities.
    # No conditioning on target during inference, no target in negatives.
    gap=truth.index_select(0,ix)-wrong
    rank=F.softplus(.1-gap).mean()
    return ce,rank,int((gap.detach()<0).sum())

def calibration_words(cal):
    rows=[]
    for h,t,key,_ in cal:
        raw=h+t
        m=next((m for m in WORD.finditer(raw) if m.start()>=256 and m.end()<len(raw)),None)
        if m is not None:
            rows.append(dict(book=key,context=raw[m.start()-256:m.start()],word=m.group()))
    assert len(rows)>20
    return rows

@torch.no_grad()
def word_ce(net,rows):
    from audit137 import target_mass
    return float(np.mean([-math.log(max(target_mass(net,r['context'],r['word']),1e-300)) for r in rows]))

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(16700);rng=np.random.default_rng(16702)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw162Candidate'
    nc=ck['native158'];rc=ck['ring162']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    parent=SupervisedRing(len(lex.words)).eval().requires_grad_(False)
    parent.load_state_dict(dict(nc['state'],**rc['state']))
    arms=[make(nc,rc,lex),make(nc,rc,lex)]
    assert not pointers(arms[0][1])&pointers(arms[1][1])
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():assert all(torch.equal(m(x),parent(x)) for m,o in arms)
    source=[c for c in more if len(c)>2305];assert source
    event_check(parent,source,lex,rng)
    trace=[];tokens=0;rank_events=0;t0=time.perf_counter()
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,6,768 if i%4==0 else 512)
        stats=[]
        for j,(m,opts) in enumerate(arms):
            loss,r=objective(m,x,y,w,lex)
            if i%2==0:
                erng=np.random.default_rng(16710+i)
                ce,rank,violations=ranked_objective(m,source,lex,erng,j==1)
                loss=loss+.08*ce+(.15*rank if j else 0.)
                r.update(event_ce=float(ce.detach()),rank=float(rank.detach()),violations=violations)
                if j:rank_events+=12
            for o in opts:o.zero_grad()
            assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            for o in opts:o.step()
            stats.append(r)
        tokens+=y.numel()
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            rec=dict(step=i+1,tokens_each=tokens,control=stats[0],ranked=stats[1],rank_events=rank_events,
                combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW167_TRACE '+json.dumps(rec),flush=True)
    expected=[s+a.steps for s in nc['optimizer_steps']+[rc['steps']]]
    for m,opts in arms:
        assert steps(opts)==expected
        m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    cr=calibration_words(cal);cv={}
    variants=[('raw162',parent),('control',arms[0][0]),('ranked',arms[1][0])]
    for name,m in variants:
        cv[name]=dict(byte=score(m,cal)['overall'],cert=audit(m,cr),event_ce=word_ce(m,cr),
            generation=gen_panel(m,cal))
    def safe(v,r):
        return v['byte']['bpb']<=r['byte']['bpb']+.005 and v['generation']['repetition']<=r['generation']['repetition']+.015
    ref=cv['control'];new=cv['ranked']
    selected='ranked' if safe(new,ref) and new['cert']['top1']>=ref['cert']['top1'] and new['cert']['top5']>=ref['cert']['top5'] and new['event_ce']<ref['event_ce']-.02 else 'control'
    if not safe(cv[selected],cv['raw162']):selected='raw162'
    print('RAW167_SELECT '+json.dumps(dict(selected=selected,cal={k:dict(bpb=v['byte']['bpb'],cert=v['cert'],event_ce=v['event_ce'],
        repetition=v['generation']['repetition']) for k,v in cv.items()})),flush=True)
    fr=fresh(a.books,dm,rows);results={}
    for name,m in variants:
        print('RAW167_MODEL '+name,flush=True)
        fixed=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        ce=word_ce(m,fr);samples=stochastic(m,rows)
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,event_ce=ce,samples=samples)
        print('RAW167_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte,event_ce=ce)),flush=True)
        for v in samples[:3]:print('RAW167_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    assert digest(a.parent)==sha
    payload=dict(ck,architecture='Raw167Diagnostic',parent_sha256=sha,promotion=False,
        native167=dict(selected=selected,variants={name:dict(state=m.state_dict(),
            optimizers=[o.state_dict() for o in opts],optimizer_steps=expected)
            for name,(m,opts) in zip(('control','ranked'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        optimizer_steps=expected,promotion=False),indent=2,allow_nan=False))
    print('RAW167_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,tokens_each=tokens,
        rank_events=rank_events,optimizer_steps=expected,promotion=False)),flush=True)
if __name__=='__main__':main()
