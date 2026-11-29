"""Raw140: prompt-conditioned span probability transport, an experimental chat audit.

Learn a ranking distribution on real Dolly TRAIN responses. Only input
context spans are candidates. Non-extractive responses train an escape
hypothesis. A Bayesian mixture with the inherited open language law keeps
arbitrary generation possible. The verified Raw135 package is read-only.
"""
import argparse,json,math,re
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import EOT,batch,load_data
from field127 import Chat127
from audit128 import fixtures
from audit129 import corpus,Suffix
from audit130 import Gate
from audit132 import ContextWords
from audit133 import Lexicon,NeuralWords,NeuralMix
from audit134 import Field134
from train115 import digest
from train126 import sample,score,generations
from train119 import natural,evaluate
from train118 import recover_pairs

TOKEN=re.compile(rb'[A-Za-z0-9]+')
MARK=b'\nContext: '
END=b'\nAssistant: '
STOP=b' \t\r\n.,;:!?"\'()[]{}'
def parts(p):
    if not p.startswith(b'User: ') or not p.endswith(END) or p.count(MARK)!=1 or p.count(END)!=1:return None
    q,c=p[6:-len(END)].split(MARK,1)
    return q,c

class Spans:
    def __init__(self,lex,field):
        self.lex=lex;self.emb=field.embed.weight.detach().numpy()
    def vec(self,tokens):
        ids=[self.lex.inputs.get(t,0) for t in tokens]
        ids=[i for i in ids if i]
        return self.emb[ids].mean(0) if ids else np.zeros(self.emb.shape[1],dtype=np.float32)
    @staticmethod
    def sim(a,b):
        return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-9))
    @lru_cache(maxsize=1024)
    def get(self,p):
        z=parts(p)
        if z is None:return (),np.zeros((0,25),np.float32)
        q,c=z;qt=TOKEN.findall(q.lower());qs=set(qt);qv=self.vec(qt)
        tokens=list(re.finditer(rb'\S+',c))
        feats={};count=len(tokens)
        def tf(s):
            ts=TOKEN.findall(s.lower());return ts,set(ts)
        qwords=[float(v in qs) for v in (b'who',b'what',b'when',b'where',b'which',b'how',b'many',b'name')]
        # Escape shares question features with every span, but is distinct.
        escape=[1.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.]+qwords
        for i,m in enumerate(tokens):
            left=c[tokens[max(0,i-5)].start():m.start()]
            lt,ls=tf(left);lv=self.vec(lt)
            for j in range(i,min(i+12,count)):
                end=tokens[j].end()
                span=c[m.start():end]
                if len(span)>128:break
                right=c[end:tokens[min(count-1,j+5)].end()]
                rt,rs=tf(right);rv=self.vec(rt)
                for a in (span,span.strip(STOP)):
                    if not a or EOT in a:continue
                    t,ss=tf(a)
                    if not ss:continue
                    f=[0.,(j-i+1)/12,len(a)/128,i/max(1,count),j/max(1,count),
                       len(qs&ss)/max(1,len(ss)),len(qs&ss)/max(1,len(qs)),
                       len(qs&ls)/max(1,len(qs)),len(qs&rs)/max(1,len(qs)),
                       self.sim(qv,self.vec(t)),self.sim(qv,lv),self.sim(qv,rv),
                       float(a[:1].isupper()),float(any(48<=b<=57 for b in a)),
                       float(a[-1:] in (b'.',b'!',b'?')),
                       float(a.lower() in q.lower()),float(i==0 or j==count-1)]+qwords
                    key=a+bytes([EOT])
                    # The same answer occurring twice is one event. Keep
                    # the occurrence with strongest lexical contextual match.
                    if key not in feats or f[7]+f[8]>feats[key][7]+feats[key][8]:feats[key]=f
        words=tuple(sorted(feats))
        return words,np.asarray([escape]+[feats[w] for w in words],np.float32)

class Ranker(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(25,64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,x):return self.net(x).squeeze(-1)

def expanded_context_data(path):
    """Use the same instruction split as load_data, but admit longer genuine
    contexts for this dedicated span experiment. No answer-based cropping."""
    import hashlib
    train=[];dev=[];seen=set()
    for line in path.read_bytes().splitlines():
        r=json.loads(line);instruction=r['instruction'].strip();context=r.get('context','').strip();answer=r['response'].strip()
        if not instruction or not context or not answer:continue
        key=hashlib.sha256(' '.join(instruction.lower().split()).encode()).hexdigest()
        if key in seen:continue
        seen.add(key)
        p=('User: '+instruction+'\nContext: '+context+'\nAssistant: ').encode()
        y=answer.encode()+bytes([EOT])
        if len(p)>768 or len(y)>256 or len(p)+len(y)>1024 or EOT in p or EOT in y[:-1]:continue
        if parts(p) is None:continue
        (dev if int(key[:8],16)%10==0 else train).append((p,y,key,r.get('category','unknown')))
    return train,dev

def examples(rows,spans):
    out=[]
    for p,y,key,cat in rows:
        if parts(p) is None:continue
        words,f=spans.get(p)
        if not words:continue
        out.append((p,y,key,cat,words,torch.from_numpy(f),words.index(y)+1 if y in words else 0))
    return out

@torch.no_grad()
def ranking(ranker,rows):
    n=len(rows);hit=sum(r[-1]>0 for r in rows)
    top1=top5=escape=0;ce=0.
    for *_,f,idx in rows:
        z=ranker(f);ce+=float(-z.log_softmax(0)[idx]);rank=z.argsort(descending=True)[:5].tolist()
        top1+=int(idx>0 and rank[0]==idx);top5+=int(idx>0 and idx in rank);escape+=int(rank[0]==0 and idx==0)
    return dict(n=n,exact_span_coverage=hit,top1=top1,top5=top5,correct_escape=escape,ce=ce/max(n,1))

class Transport(nn.Module):
    def __init__(self,base,spans,ranker,alpha):
        super().__init__();self.base=base;self.spans=spans;self.ranker=ranker;self.alpha=alpha
    @lru_cache(maxsize=256)
    @torch.no_grad()
    def prior(self,p):
        words,f=self.spans.get(p)
        if not words:return (),np.empty(0),0.
        q=self.ranker(torch.from_numpy(f)).double().softmax(0).numpy()
        mass=float(q[1:].sum())
        return words,q[1:]/max(mass,1e-300),mass
    def start(self,p):
        words,weights,mass=self.prior(p)
        return words,weights,0,self.alpha*mass
    def source(self,rec,p):
        words,weights,j,g=rec
        if not g:return p
        q=np.zeros(256)
        for w,a in zip(words,weights):q[w[j]]+=a
        return q/q.sum()
    def law(self,rec,p):
        g=rec[3]
        if not g:return p
        return (1-g)*p+g*self.source(rec,p)
    def update(self,rec,p,b):
        words,weights,j,g=rec
        if not g or b==EOT:return (),np.empty(0),0,0.
        ix=[i for i,w in enumerate(words) if w[j]==b]
        z=float(weights[ix].sum())
        if z<=0:return (),np.empty(0),0,0.
        joint=g*z;g=joint/max((1-g)*float(p[b])+joint,1e-300)
        return tuple(words[i] for i in ix),weights[ix]/z,j+1,min(1.,g)
    @torch.no_grad()
    def forward(self,x,plen):
        z=self.base(x,plen)
        if self.alpha==0.:return z
        out=z.clone();p=z.double().softmax(-1).numpy()
        for i,n in enumerate(plen.tolist()):
            raw=bytes(x[i].tolist());rec=self.start(raw[:n])
            if not rec[3]:continue
            for j in range(n-1,x.shape[1]):
                q=self.law(rec,p[i,j])
                out[i,j]=torch.from_numpy(np.log(q.clip(1e-300))).to(z.dtype)
                if j+1<x.shape[1]:rec=self.update(rec,p[i,j],raw[j+1])
        return out
    @torch.no_grad()
    def prefill(self,prompt):
        st,an,q=self.base.prefill(prompt);rec=self.start(prompt)
        return (st,q,rec),an,self.law(rec,q)
    @torch.no_grad()
    def advance(self,state,anchor,b):
        st,p,rec=state;rec=self.update(rec,p,b)
        st,q=self.base.advance(st,anchor,b)
        return (st,q,rec),self.law(rec,q)

def preflight():
    class Toy:
        @staticmethod
        def get(p):return (b'a'+bytes([EOT]),b'ab'+bytes([EOT])),np.zeros((3,25),np.float32)
    ranker=Ranker().eval()
    for p in ranker.parameters():nn.init.zeros_(p)
    m=Transport(nn.Identity(),Toy(),ranker,.6)
    rec=m.start(b'toy');base=np.full(256,1/256.)
    for w in (b'a'+bytes([EOT]),b'ab'+bytes([EOT]),b'c'+bytes([EOT])):
        r=rec;mass=1.
        for b in w:
            q=m.law(r,base);assert abs(q.sum()-1)<1e-12
            mass*=q[b];r=m.update(r,base,b)
        expected=(1-rec[3])*(1/256.)**len(w)+(rec[3]/2 if w.startswith(b'a') else 0.)
        np.testing.assert_allclose(mass,expected,atol=1e-12)
    print('RAW140_PREFLIGHT '+json.dumps(dict(exact_event_mixture=True,escape=True)),flush=True)

@torch.no_grad()
def fit_alpha(model,rows):
    losses=[]
    for alpha in (0.,.1,.25,.5,.75,.9):
        model.alpha=alpha
        result=score(model,[r[:4] for r in rows])['overall']
        losses.append(dict(alpha=alpha,**result))
    best=min(losses,key=lambda r:(r['bpb'],r['alpha']))
    print('RAW140_CAL '+json.dumps(dict(selected=best,grid=losses)),flush=True)
    return best['alpha'],losses

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','data','replay-report','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(14001);preflight();torch.manual_seed(14001)
    rng=np.random.default_rng(14002);sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    wc=ck['word_checkpoint'];assert ck['architecture']=='Raw135'
    net=Chat127().eval().requires_grad_(False);net.load_state_dict(ck['chat_checkpoint']['chat127']);net.scale127=1.
    gate=Gate().eval().requires_grad_(False);gate.load_state_dict(ck['selector_checkpoint']['gate130'])
    rawrows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==wc['words'] and lex.inputs==wc['inputs']
    field=Field134(len(lex.inputs),len(lex.words)).eval().requires_grad_(False)
    field.load_state_dict(wc['field134']);field.scale134=1.
    base=NeuralMix(net,Suffix(chunks),gate,ContextWords(chunks),wc['weight131'],NeuralWords(lex,field),wc['weight134'])
    train,dev,manifest=load_data(a.data);assert manifest['sha256']==ck['chat_checkpoint']['data_sha256']
    # Split TRAIN by normalized context, not answer or category. Exclude
    # context duplicates across the original instruction-based split.
    def key(p):return b' '.join(parts(p)[1].lower().split())
    et,ed=expanded_context_data(a.data)
    # Exclude even contexts from the original short held-out set.
    dev_context={key(p) for p,*_ in dev+ed if parts(p) is not None}
    dev_keys={r[2] for r in dev+ed}
    tr=[r for r in et if key(r[0]) not in dev_context and r[2] not in dev_keys]
    print('RAW140_ELIGIBLE '+json.dumps(dict(expanded_train=len(et),expanded_dev=len(ed),eligible_train=len(tr),
        original_context_dev=sum(parts(r[0]) is not None for r in dev))),flush=True)
    import hashlib
    group=lambda r:int(hashlib.sha256(key(r[0])).hexdigest()[:8],16)%5
    sp=Spans(lex,field)
    fit=examples(sample([r for r in tr if group(r)!=0],14003,768),sp)
    cal=examples(sample([r for r in tr if group(r)==0],14004,128),sp)
    hold=examples(sample(ed,14006,128),sp)
    print('RAW140_SPLIT '+json.dumps(dict(fit=len(fit),cal=len(cal),hold=len(hold))),flush=True)
    assert len(fit)>100 and len(cal)>20 and len(hold)>20
    assert not {key(r[0]) for r in fit}&{key(r[0]) for r in cal}
    assert not {key(r[0]) for r in fit+cal}&{key(r[0]) for r in hold}
    ranker=Ranker();opt=torch.optim.AdamW(ranker.parameters(),lr=.002)
    before=ranking(ranker,cal)
    print('RAW140_DATA '+json.dumps(dict(fit=len(fit),cal=len(cal),dev=len(hold),fit_exact=sum(r[-1]>0 for r in fit),cal_before=before)),flush=True)
    for i in range(a.steps):
        rows=[fit[j] for j in rng.integers(len(fit),size=12)]
        loss=torch.stack([-ranker(r[-2]).log_softmax(0)[r[-1]] for r in rows]).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(ranker.parameters(),1.,error_if_nonfinite=True);opt.step()
        if (i+1)%256==0:print('RAW140_TRACE '+json.dumps(dict(step=i+1,loss=float(loss.detach()))),flush=True)
    ranker.eval().requires_grad_(False)
    results=dict(cal=ranking(ranker,cal),dev=ranking(ranker,hold))
    print('RAW140_RANK '+json.dumps(results),flush=True)
    model=Transport(base,sp,ranker,0.)
    alpha,grid=fit_alpha(model,cal);model.alpha=alpha
    with torch.no_grad():
        for r in hold[:5]:
            p,t=r[:2];x,y,n=batch([(p,t[:24],'','')]);model.alpha=0.
            assert torch.equal(model(x,n),base(x,n));model.alpha=alpha
            law=model(x,n).double().softmax(-1);st,an,q=model.prefill(p)
            for j,b in enumerate(t[:24]):
                np.testing.assert_allclose(q,law[0,len(p)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and abs(q.sum()-1)<1e-6
                st,q=model.advance(st,an,b)
        for r in rawrows[:5]:
            x,y,n=batch([(r['context'],r['target'][:24],'','')]);assert torch.equal(model(x,n),base(x,n))
    general=sample(dev,12623,256);nd=natural(dev,12622,128);gen=sample(dev,12624,24)
    context=[r[:4] for r in hold];ctx_gen=sample(context,14005,48)
    human={}
    for label,m in [('inherited',base),('span140',model)]:
        result=dict(single=score(m,general),multi=score(m,nd),context=score(m,context),
                    generation=generations(m,gen),context_generation=generations(m,ctx_gen))
        human[label]=result
        print('RAW140_HUMAN '+json.dumps(dict(label=label,**{k:result[k]['overall'] for k in ('single','multi','context')},
            generation={k:dict(n=len(result[k]),exact=sum(r['exact'] for r in result[k]),eot=sum(r['eot'] for r in result[k]),
                repeat=float(np.mean([r['repeated_4gram'] for r in result[k]]))) for k in ('generation','context_generation')})),flush=True)
        for r in result['context_generation'][:8]:print('RAW140_GENERATION '+json.dumps(dict(label=label,**r)),flush=True)
    report=json.loads(a.replay_report.read_text())
    panels={k:recover_pairs(v['final']) for k,v in report['relational'].items()}
    rel={}
    for name,pairs in panels.items():
        # For panels without the span syntax, the complete probability
        # law is identical by construction, not merely matched accuracy.
        active=any(parts(r[0]) is not None for pair in pairs for r in pair)
        if active:
            b=evaluate(base,pairs);f=evaluate(model,pairs)
            rel[name]=dict(baseline=b['overall'],final=f['overall'])
        else:rel[name]=dict(exact_bypass=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(ranker140=ranker.state_dict(),optimizer140=opt.state_dict(),alpha=alpha,
        parent_sha256=sha,steps=a.steps),a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,ranking=results,alpha=alpha,grid=grid,
        human=human,relational=rel,raw_exact=True,causal_parity=True,promotion=False),indent=2,allow_nan=False))
    print('RAW140_FINAL '+json.dumps(dict(alpha=alpha,raw_exact=True,causal_parity=True)),flush=True)
if __name__=='__main__':main()
