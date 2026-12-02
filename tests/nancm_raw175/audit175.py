"""Raw175: jointly trained exact lexical probability transport.
Explicit bounded learned-vocabulary component plus full-support native
byte escape. At each delimiter the native word head defines a new
mixture; Bayes-condition on actual observed spelling. No target inputs,
hard lexical constraint, beam or inference reranking. CPU pilot.
"""
import argparse,bisect,copy,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from audit128 import fixtures,run
from audit129 import corpus
from audit133 import Lexicon
from audit135 import expanded
from audit153 import fresh
from audit156 import D,sample,word_panel,audit
from audit157 import parity
from audit162 import oracle_panel
from audit166 import steps,pointers,self_test,negative_mask,unlikelihood
from audit167 import calibration_words,word_ce
from audit170 import future_labels,future_eval
from audit171 import Segment,objective,event_check,rollout,gen_panel
from train126 import score
from train115 import digest

LETTERS=list(b'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')
class Trie:
    def __init__(self,words):
        assert words==sorted(words) and all(w and all(b in LETTERS for b in w) for w in words)
        nodes=[None,b''];index={b'':1}
        for w in words:
            for k in range(1,len(w)+1):
                p=w[:k]
                if p not in index:index[p]=len(nodes);nodes.append(p)
        self.next=np.zeros((len(nodes),256),dtype=np.int32)
        lo=np.zeros((len(nodes),53),dtype=np.int64)
        hi=np.zeros_like(lo)
        for i,p in enumerate(nodes[1:],1):
            for j,b in enumerate(LETTERS):
                v=p+bytes([b]);self.next[i,b]=index.get(v,0)
                if self.next[i,b]:
                    lo[i,j]=bisect.bisect_left(words,v)
                    hi[i,j]=bisect.bisect_left(words,v+b'\xff')
            j=bisect.bisect_left(words,p)
            if j<len(words) and words[j]==p:lo[i,52]=j;hi[i,52]=j+1
        self.lo=torch.from_numpy(lo);self.hi=torch.from_numpy(hi)
        self.letters=np.zeros(256,dtype=bool);self.letters[LETTERS]=True
        self.n=len(words)
    def walk(self,x,node):
        raw=x.detach().cpu().numpy();n=node.detach().cpu().numpy().copy()
        out=np.empty(raw.shape,dtype=np.int64)
        for t in range(raw.shape[1]):
            b=raw[:,t];n=np.where(self.letters[b],self.next[n,b],1);out[:,t]=n
        return torch.from_numpy(out).to(x.device)

class Transport(Segment):
    def __init__(self,nwords,trie):
        super().__init__(nwords,False)
        self.trie175=trie
        self.gate175=nn.Linear(D,1)
        nn.init.zeros_(self.gate175.weight);nn.init.constant_(self.gate175.bias,-3.)
        self.mode175='correct'
        self.register_buffer('letters175',torch.tensor(LETTERS),persistent=False)
        self.register_buffer('other175',(~self.letters[:256]).nonzero().flatten(),persistent=False)
    def core(self,x,state=None,remote=True):
        z,st,r,lp,base=super().core(x,None if state is None else state[:13],remote)
        B,T=x.shape
        if state is None:
            q0=z.new_zeros(B,self.trie175.n,dtype=torch.float64)
            e0=z.new_zeros(B,dtype=torch.float64)
            prev=z.new_full((B,256),-math.log(256),dtype=torch.float64)
            node=torch.zeros(B,dtype=torch.long,device=x.device)
        else:q0,e0,prev,node=state[13:]
        boundary=~self.letters[x]
        ix=torch.arange(1,T+1,device=x.device)[None].expand(B,T)
        last=torch.where(boundary,ix,0).cummax(1).values
        # One distribution per observed delimiter, not per byte.
        bz=z[boundary]
        q=self.wordhead(bz).double().softmax(-1)[:,1:]*self.gate175(bz).double().sigmoid()
        if self.mode175=='shuffled':q=q.roll(137,-1)
        table=torch.cat((q0,q),0)
        lut=torch.zeros_like(x)
        lut[boundary]=torch.arange(B,B+len(q),device=x.device)
        row=torch.cat((torch.arange(B,device=x.device)[:,None],lut),1).gather(1,last)
        cumulative=F.pad(table.cumsum(-1),(1,0))
        nodes=self.trie175.walk(x,node)
        # Sorted prefix ranges give exact next-letter and termination mass.
        lo=self.trie175.lo[nodes];hi=self.trie175.hi[nodes]
        mass=(cumulative[row[...,None],hi]-cumulative[row[...,None],lo]).clamp_min(0.)
        prefix=mass.sum(-1)
        native=base.double().log_softmax(-1)
        past=torch.cat((prev[:,None],native[:,:-1]),1)
        observed=past.gather(-1,x[...,None]).squeeze(-1).masked_fill(boundary,0.)
        sums=F.pad(observed.cumsum(1),(1,0))
        evidence=sums[:,1:]-sums.gather(1,last)+torch.where(last==0,e0[:,None],0.)
        # Escape includes class zero and the (1-alpha) native mass.
        logb=(1-table.sum(-1)).clamp_min(1e-15).log()[row]+evidence
        weight=torch.sigmoid(prefix.clamp_min(1e-300).log()-logb)
        weight=torch.where(prefix>0,weight,0.)
        cond=mass/prefix.clamp_min(1e-300)[...,None]
        wordlaw=torch.zeros_like(native)
        wordlaw[...,self.letters175]=cond[...,:52]
        wordlaw[...,self.other175]=cond[...,52:]*native[...,self.other175].softmax(-1)
        law=((1-weight[...,None])*native.exp()+weight[...,None]*wordlaw).clamp_min(1e-300).log().to(base.dtype)
        if self.mode175=='disabled':law=base
        return z,(*st,table[row[:,-1]],evidence[:,-1],native[:,-1],nodes[:,-1]),r,lp,law

def recover(c,lex,transport,trie):
    m=Transport(len(lex.words),trie) if transport else Segment(len(lex.words),False)
    r=m.load_state_dict(c['state'],strict=not transport)
    assert not r.unexpected_keys and all('175' in n for n in r.missing_keys)
    tags=('157','158','161','170','175')
    groups=[[p for n,p in m.named_parameters() if not any(t in n for t in tags)]]
    groups.extend([[p for n,p in m.named_parameters() if t in n] for t in tags[:(5 if transport else 4)]])
    assert sum(map(len,groups))==len(list(m.parameters()))
    opt=torch.optim.AdamW(groups[0],lr=.0002)
    for group in groups[1:3]:opt.add_param_group(dict(params=group,lr=.0002))
    opts=[opt,torch.optim.AdamW(groups[3],lr=.0004),torch.optim.AdamW(groups[4],lr=.0005)]
    for o,s in zip(opts,c['optimizers']):o.load_state_dict(copy.deepcopy(s))
    assert steps(opts)==c['optimizer_steps']
    for o,lr in zip(opts,(.0002,.0004,.0005)):
        for g in o.param_groups:g['lr']=lr
    if transport:opts.append(torch.optim.AdamW(groups[5],lr=.001))
    return m,opts

@torch.no_grad()
def preflight(m,parent):
    x=torch.tensor([list((b'The river rose. Xylophonic zzzword. '*9)[:270])]*3)
    law=m(x)
    torch.testing.assert_close(law.double().exp().sum(-1),torch.ones_like(law[...,0],dtype=torch.float64),rtol=1e-5,atol=2e-6)
    st=None;parts=[]
    for b in x.split(17,1):
        _,st,_,_,p=m.core(b,st);parts.append(p)
    torch.testing.assert_close(law,torch.cat(parts,1),rtol=3e-4,atol=7e-5)
    changed=x.clone();changed[:,151:]=torch.randint(0,256,changed[:,151:].shape)
    torch.testing.assert_close(law[:,:151],m(changed)[:,:151],rtol=3e-4,atol=7e-5)
    m.mode175='disabled';assert torch.equal(m(x),parent(x));m.mode175='correct'
    print('RAW175_PREFLIGHT '+json.dumps(dict(normalized=True,causal=True,mixed_chunk=True,disabled_exact=True)),flush=True)

@torch.no_grad()
def transport_ablation(m,rows):
    rr=[(r['context'],r['target'],r['book'],'fresh') for r in rows]
    out={}
    for mode in ('correct','shuffled','disabled'):
        m.mode175=mode;out[mode]=dict(metrics=score(m,rr)['overall'],cert=audit(m,rows),event_ce=word_ce(m,rows))
    m.mode175='correct'
    print('RAW175_ABLATION '+json.dumps(out),flush=True)
    return out

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=512);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(17500);rng=np.random.default_rng(17501)
    self_test();sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw172Diagnostic'
    assert ck['native172']['selected']=='control'
    cycle=ck['native172']['variants']['control']
    nc=ck['native158'];rc=ck['ring162']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    parent=Segment(len(lex.words),False).eval().requires_grad_(False)
    parent.load_state_dict(cycle['state'])
    trie=Trie(lex.words)
    arms=[recover(cycle,lex,False,trie),recover(cycle,lex,True,trie)]
    assert not pointers(arms[0][1])&pointers(arms[1][1])
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():
        assert torch.equal(arms[0][0](x),parent(x))
        arms[1][0].mode175='disabled'
        assert torch.equal(arms[1][0](x),parent(x))
        arms[1][0].mode175='correct'
    parity(arms[1][0]); preflight(arms[1][0],parent)
    source=[c for c in more if len(c)>2305];assert source
    trace=[];tokens=0;t0=time.perf_counter();teacher_neg=roll_neg=0
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,6,768 if i%4==0 else 512)
        stats=[]
        for j,(m,opts) in enumerate(arms):
            loss,z,law,r=objective(m,x,y,w,lex)
            gold=future_labels(x,y,lex);mask=gold>=0;n=int(mask.sum())
            future=F.cross_entropy(m.wordhead(m.future170(z[mask])),gold[mask])
            loss=loss+.12*future
            r.update(future_ce=float(future.detach()),future_events=n)
            if True:
                mask=negative_mask(x,y)
                ul,n=unlikelihood(law,mask)
                loss=loss+.15*ul;teacher_neg+=n
                r.update(teacher_cycle=float(ul.detach()),teacher_neg=n)
                if i%16==0:
                    prompt=x[:4,:128]
                    generated=rollout(m,prompt,48)
                    seq=torch.cat((prompt,generated),1)
                    # Only self-generated repetitions after prompt count.
                    # The last logit predicts a future byte; it is also
                    # a valid excessive-cycle completion candidate.
                    neg=negative_mask(generated)
                    p=m(seq)[:,128:]
                    u,n=unlikelihood(p,neg)
                    loss=loss+.12*u;roll_neg+=n
                    r.update(rollout_cycle=float(u.detach()),rollout_neg=n)
            for o in opts:o.zero_grad()
            assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            for o in opts:o.step()
            stats.append(r)
        tokens+=y.numel()
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            with torch.no_grad():
                for (m,o),r in zip(arms,stats):r['cal']=score(m,cal[:12])['overall']
            rec=dict(step=i+1,tokens_each=tokens,control=stats[0],transport=stats[1],
                teacher_neg=teacher_neg,rollout_neg=roll_neg,combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW175_TRACE '+json.dumps(rec),flush=True)
    expected=[s+a.steps for s in cycle['optimizer_steps']]
    assert teacher_neg>0 and roll_neg>0
    for j,(m,opts) in enumerate(arms):
        assert steps(opts)==expected+([a.steps] if j else [])
        m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    # Preserve the trained state before expensive independent audits.
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(ck,architecture='Raw175PreAudit',parent_sha256=sha,
        variants={name:dict(state=m.state_dict(),optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','transport'),arms)}),a.out.with_name('raw175-preaudit.pt'))
    # Calibration only: compare both arms with frozen starting model.
    cv={};fr=fresh(a.books,dm,rows);cr=calibration_words(cal)
    variants=[('raw172_control',parent),('control',arms[0][0]),('transport',arms[1][0])]
    for name,m in variants:
        cv[name]=dict(metrics=score(m,cal)['overall'],generation=gen_panel(m,cal),cert=audit(m,cr),event_ce=word_ce(m,cr))
    ref=cv['control'];new=cv['transport'];base=cv['raw172_control']
    selected='transport' if (new['metrics']['bpb']<=ref['metrics']['bpb']+.005 and
        new['generation']['repetition']<=ref['generation']['repetition']+.015 and
        new['cert']['top1']>=ref['cert']['top1'] and new['event_ce']<ref['event_ce']-.02) else 'control'
    if (cv[selected]['metrics']['bpb']>base['metrics']['bpb']+.005 or
        cv[selected]['generation']['repetition']>base['generation']['repetition']+.015):selected='raw172_control'
    print('RAW175_SELECT '+json.dumps(dict(selected=selected,cal={k:dict(bpb=v['metrics']['bpb'],
        repetition=v['generation']['repetition'],cert=v['cert'],event_ce=v['event_ce']) for k,v in cv.items()})),flush=True)
    results={}
    for name,m in variants:
        print('RAW175_MODEL '+name,flush=True)
        fixed=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        gen=gen_panel(m,[(r['context'],r['target'],r['book'],'dev') for r in rows],48)
        # Preserve retrieval ability as an independent regression gate.
        oracle=oracle_panel(m,a.books,dm,lex)
        ce=word_ce(m,fr)
        for v in oracle.values():
            v['base_first_byte_top1']=v.pop('first_byte_top1');v['base_first_byte_bpb']=v.pop('first_byte_bpb')
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,generation=gen,oracle=oracle,event_ce=ce)
        print('RAW175_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte,
            generation_repetition=gen['repetition'],event_ce=ce,retrieval={k:v for k,v in oracle['native'].items() if not k.startswith('base_first_byte')})),flush=True)
        for v in gen['records'][:4]:print('RAW175_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    assert digest(a.parent)==sha
    ablation=transport_ablation(arms[1][0],fr)
    future_panel={name:future_eval(m,rows,lex) for name,m in variants}
    print('RAW175_FUTURE '+json.dumps(future_panel),flush=True)
    payload=dict(ck,architecture='Raw175Diagnostic',parent_sha256=sha,promotion=False,
        native175=dict(selected=selected,variants={name:dict(state=m.state_dict(),
            optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','transport'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,future_panel=future_panel,ablation=ablation,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        optimizer_steps=[expected,expected+[a.steps]],promotion=False),indent=2,allow_nan=False))
    print('RAW175_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,tokens_each=tokens,
        teacher_neg=teacher_neg,rollout_neg=roll_neg,optimizer_steps=[expected,expected+[a.steps]],promotion=False)),flush=True)
if __name__=='__main__':main()
