"""Raw164: coverage-aware associative generalization.
Matched continuation from verified Raw161. Compare exact recurrence
supervision against graded contextual supervision, with identical data,
optimizer histories and inference architecture. No model promotion.
Coverage categories use targets ONLY as offline labels; predictions
remain the native causal byte law.
"""
import argparse,copy,hashlib,json,math,re,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from audit128 import fixtures,run,DELIMS
from audit129 import corpus
from audit131 import WORD
from audit133 import Lexicon
from audit135 import expanded
from audit153 import fresh
from audit156 import sample,word_panel,audit,stochastic
from audit157 import parity
from audit158 import event_check
from audit161 import Ring,N
from train126 import score
from train115 import digest

CLASSES=('two_word_match','one_word_match','different_context','absent')

def labels164(x,y,lex):
    B,T=x.shape
    positive=torch.zeros(B,T,N,dtype=torch.bool)
    kind=torch.full((B,T),-1,dtype=torch.long)
    gold=torch.full((B,T),-100,dtype=torch.long)
    events=[]
    for b in range(B):
        raw=bytes(x[b].tolist()+[int(y[b,-1])])
        seq=list(WORD.finditer(raw))
        words=[m.group() for m in seq];lower=[w.lower() for w in words]
        for j,m in enumerate(seq):
            s,e=m.start()-1,m.end()-1
            if j<2 or s<0 or e>=T or m.end()>=len(raw):continue
            matches=[k for k in range(max(2,j-N),j) if words[k]==words[j]]
            two=[k for k in matches if lower[k-2:k]==lower[j-2:j]]
            one=[k for k in matches if lower[k-1]==lower[j-1]]
            use=two or one or matches
            c=0 if two else 1 if one else 2 if matches else 3
            kind[b,s]=c
            for k in use:positive[b,s,N-j+k]=True
            gold[b,s]=lex.ids.get(words[j],0)
            events.append((b,s,e,c))
    return positive,kind,gold,events

def event_loss(logits,y,events):
    if not events:return logits.new_empty(0)
    p=logits.log_softmax(-1)
    observed=p.gather(-1,y[...,None]).squeeze(-1)
    cum=F.pad(observed.cumsum(1),(1,0))
    b,s,e,c=torch.as_tensor(events,device=y.device).T
    d=torch.as_tensor(DELIMS,device=y.device)
    return -(cum[b,e]-cum[b,s]+torch.logsumexp(p[b,e][:,d],-1))

def loss_for(net,x,y,w,lex,broad):
    z,_,r,lp=net.features(x)
    logits=net.byte(z)
    bc=F.cross_entropy(logits.transpose(1,2),y)
    mask=w>=0;wc=F.cross_entropy(net.wordhead(z[mask]),w[mask])
    pos,kind,gold,events=labels164(x,y,lex)
    zero=logits.sum()*0
    loss=bc+.35*wc
    rec=dict(byte=float(bc.detach()),word=float(wc.detach()),counts=[])
    for c,weight in enumerate((1.,.4,.15)):
        m=(kind==c)&(gold>0)
        rec['counts'].append(int(m.sum()))
        if not m.any() or (c>0 and not broad):continue
        a=-torch.logsumexp(lp[m][:,:N].masked_fill(~pos[m],-1e9),-1).mean()
        v=F.cross_entropy(net.wordhead(r[m]),gold[m])
        loss=loss+weight*(.35*a+.15*v)
    # Both arms get the same negative-memory training and native event loss.
    absent=kind==3
    if absent.any():loss=loss-.04*lp[absent][:,-1].mean()
    exact=[e for e in events if e[3]==0]
    ev=event_loss(logits,y,exact)
    if len(ev):loss=loss+.08*ev.mean()
    return loss,rec

@torch.no_grad()
def panel(net,raw,lex):
    out={}
    for mode in ('correct','wrong','zero'):
        net.mode161=mode
        stats=[dict(n=0,known=0,address1=0,address5=0,read1=0,read5=0,
            read_ce=0.,native_ce=0.,null_mass=0.,first1=0) for _ in CLASSES]
        bits=0.;nbyte=0
        for b in raw.split(4):
            x=b[:,:-1];y=b[:,1:]
            pos,kind,gold,events=labels164(x,y,lex)
            z,_,r,lp=net.features(x)
            logit=net.byte(z)
            bits+=float(F.cross_entropy(logit.transpose(1,2),y,reduction='sum'))/math.log(2)
            nbyte+=y.numel()
            ce=event_loss(logit,y,events)
            if events:
                ec=torch.tensor([e[3] for e in events])
            for c,s in enumerate(stats):
                m=kind==c
                n=int(m.sum())
                if not n:continue
                s['n']+=n
                s['native_ce']+=float(ce[ec==c].sum())
                s['null_mass']+=float(lp[m][:,-1].exp().sum())
                s['first1']+=int((logit[m].argmax(-1)==y[m]).sum())
                if c<3:
                    ix=lp[m].topk(5).indices
                    hits=F.pad(pos[m],(0,1),value=False).gather(1,ix)
                    s['address1']+=int(hits[:,0].sum())
                    s['address5']+=int(hits.any(-1).sum())
                m=m&(gold>0)
                if not m.any():continue
                g=gold[m];v=net.wordhead(r[m]);rank=v[:,1:].topk(5).indices+1
                s['known']+=len(g)
                s['read1']+=int((rank[:,0]==g).sum())
                s['read5']+=int((rank==g[:,None]).any(-1).sum())
                s['read_ce']+=float(F.cross_entropy(v,g,reduction='sum'))
        for s in stats:
            s['native_ce']/=max(1,s['n']);s['null_mass']/=max(1,s['n']);s['read_ce']/=max(1,s['known'])
        out[mode]=dict(bpb=bits/nbyte,bytes=nbyte,classes=dict(zip(CLASSES,stats)))
        print('RAW164_COVERAGE '+json.dumps(dict(mode=mode,**out[mode])),flush=True)
    net.mode161='correct'
    return out

def heldout(root,dm):
    names={v['book']:v for v in dm};raw=[]
    for f in sorted(root.rglob('*.txt')):
        if f.stem not in names:continue
        r=names.pop(f.stem);s=f.read_bytes();assert hashlib.sha256(s).hexdigest()==r['sha256']
        s=re.sub(rb'\s+',b' ',s)
        if len(s)<1537:continue
        rng=np.random.default_rng(int(r['sha256'][16:24],16)^16401)
        for _ in range(4):
            at=int(rng.integers(0,len(s)-1537+1));raw.append(s[at:at+1537])
    assert not names and len(raw)>100
    return torch.tensor([list(v) for v in raw])

def make(nc,rc,lex):
    m=Ring(len(lex.words));m.load_state_dict(dict(nc['state'],**rc['state']))
    for name,p in m.named_parameters():p.requires_grad_('161' in name)
    ps=[p for p in m.parameters() if p.requires_grad]
    o=torch.optim.AdamW(ps,lr=.001)
    o.load_state_dict(copy.deepcopy(rc['optimizer']))
    assert all(int(o.state[p]['step'])==rc['steps'] for p in ps)
    o.param_groups[0]['lr']=.0006
    return m,o,ps

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(16400);rng=np.random.default_rng(16402)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw161Candidate'
    nc=ck['native158'];rc=ck['ring161']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    parent=Ring(len(lex.words)).eval().requires_grad_(False)
    parent.load_state_dict(dict(nc['state'],**rc['state']))
    arms=[make(nc,rc,lex),make(nc,rc,lex)]
    def pointers(o):
        return {v.untyped_storage().data_ptr() for st in o.state.values() for v in st.values() if torch.is_tensor(v)}
    assert not pointers(arms[0][1])&pointers(arms[1][1])
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():
        assert all(torch.equal(m(x),parent(x)) for m,o,ps in arms)
    source=[c for c in more if len(c)>2305];assert source
    trace=[];tokens=0;t0=time.perf_counter()
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,6,1024 if i%4==0 else 512)
        stats=[]
        for j,(m,o,ps) in enumerate(arms):
            loss,r=loss_for(m,x,y,w,lex,j==1)
            o.zero_grad();assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in ps)
            torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True);o.step()
            stats.append(r)
        tokens+=y.numel()
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            rec=dict(step=i+1,tokens_each=tokens,exact=stats[0],graded=stats[1],
                combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW164_TRACE '+json.dumps(rec),flush=True)
    for m,o,ps in arms:
        assert all(int(o.state[p]['step'])==rc['steps']+a.steps for p in ps)
        assert all(torch.equal(v,m.state_dict()[k]) for k,v in nc['state'].items())
        m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    # Calibration selection is independent of all held-out diagnostic labels.
    cv=[score(m,cal)['overall'] for m,o,ps in arms]
    selected='graded' if cv[1]['bpb']<cv[0]['bpb']-.002 else 'exact'
    print('RAW164_SELECT '+json.dumps(dict(exact=cv[0],graded=cv[1],selected=selected)),flush=True)
    fr=fresh(a.books,dm,rows);raw=heldout(a.books,dm);results={}
    for name,m in [('raw161',parent),('exact',arms[0][0]),('graded',arms[1][0])]:
        print('RAW164_MODEL '+name,flush=True)
        result=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        coverage=panel(m,raw,lex);samples=stochastic(m,rows)
        results[name]=dict(fixed=result,field=field,cert=cert,fresh=freshbyte,coverage=coverage,samples=samples)
        print('RAW164_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte)),flush=True)
    assert digest(a.parent)==sha
    payload=dict(ck,architecture='Raw164Diagnostic',parent_sha256=sha,promotion=False,
        ring164=dict(selected=selected,variants={name:dict(state={k:v for k,v in m.state_dict().items() if '161' in k},
            optimizer=o.state_dict(),steps=rc['steps']+a.steps) for name,(m,o,ps) in zip(('exact','graded'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        frozen_parent_exact=True,promotion=False),indent=2,allow_nan=False))
    print('RAW164_FINAL '+json.dumps(dict(steps_each=a.steps,tokens_each=tokens,selected=selected,promotion=False)),flush=True)
if __name__=='__main__':main()
