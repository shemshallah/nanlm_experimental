"""Raw145: nonlinear signed expansion of the unified Raw144 word field.
All three inherited Adam groups resume. New signed hidden states share the
original vocabulary readout. Preserve Raw144's recurrence correction.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import batch
from field127 import Chat127
from audit128 import fixtures,run,word_search
from audit129 import corpus,Suffix
from audit130 import Gate
from audit131 import WordMix
from audit132 import ContextWords
from audit133 import Lexicon,calibrate
from audit135 import expanded,fresh_rows,prefix_groups,prefix_loss
from audit137 import bounded_search
from audit142 import Field142,LongWords,Stream,panel48,measure,SHORT,LONG
from audit144 import Repair
from train115 import digest

class Field145(Field142):
    def __init__(self,nin,nout):
        super().__init__(nin,nout)
        self.scale145=1.
        self.expand145=nn.Linear(384,384)
        self.exchange145=nn.Linear(384,384,bias=False)
        self.norm145=nn.LayerNorm(384)
        self.out145=nn.Linear(384,192,bias=False)
        nn.init.zeros_(self.out145.weight)
    def residual145(self,x):
        h,_=self.gru(self.embed(x))
        z=self.expand145(torch.cat((h[:,-1],h.mean(1)),dim=-1))
        w=self.exchange145.weight
        w=w/w.abs().sum(-1,keepdim=True).clamp_min(1.)
        p,n=(z+.5*F.linear(z.tanh(),w)).chunk(2,-1)
        s=self.norm145(torch.cat((p.tanh()*torch.sigmoid(p-n),n.tanh()*torch.sigmoid(n-p)),-1))
        return F.linear(self.out145(s).tanh(),self.read.weight)
    def forward(self,x):
        z=super().forward(x)
        if not self.scale145:return z
        if not self.enabled142 or x.shape[1]<=SHORT:
            return z+self.scale145*self.residual145(x[:,-SHORT:].clamp_min(0))
        lengths=(x>=0).sum(-1).clamp_min(SHORT)
        if int(lengths.min())==LONG:return z+self.scale145*self.residual145(x)
        r=torch.zeros_like(z)
        for l in lengths.unique().tolist():
            ix=torch.where(lengths==l)[0]
            r=r.index_copy(0,ix,self.residual145(x[ix,-l:].clamp_min(0)))
        return z+self.scale145*r

def preflight():
    torch.manual_seed(14500)
    p=Field142(31,31).eval();q=Field145(31,31).eval()
    load=q.load_state_dict(p.state_dict(),strict=False)
    assert not load.unexpected_keys and all('145' in k for k in load.missing_keys)
    x=torch.randint(0,32,(4,LONG));x[0,:-SHORT]=-1
    assert torch.equal(p(x),q(x))
    q.scale145=0.;assert torch.equal(p(x),q(x));q.scale145=1.
    F.cross_entropy(q(x),torch.arange(4)).backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for n,v in q.named_parameters() if '145' in n)
    print('RAW145_PREFLIGHT '+json.dumps(dict(zero_init=True,rollback=True,gradient=True)),flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=4096);a=ap.parse_args()
    torch.set_num_threads(2);preflight();torch.manual_seed(14501);rng=np.random.default_rng(14502)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw144';wc=ck['word_checkpoint']
    net=Chat127().eval().requires_grad_(False);net.load_state_dict(ck['chat_checkpoint']['chat127']);net.scale127=1.
    gate=Gate().eval().requires_grad_(False);gate.load_state_dict(ck['selector_checkpoint']['gate130'])
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    expert=Suffix(chunks);words=ContextWords(chunks);lex=Lexicon(chunks)
    assert lex.words==wc['words'] and lex.inputs==wc['inputs']
    more,em=expanded(a.books,tm,96000000)
    assert not {r['sha256'] for r in em}&{r['sha256'] for r in dm}
    stream=Stream(lex,more,LONG);replay=Stream(lex,chunks,SHORT)
    print('RAW145_DATA '+json.dumps(dict(train_books=len(em),expanded_bytes=sum(map(len,more)),long_windows=len(stream),replay_windows=len(replay))),flush=True)
    del more
    old=Field142(len(lex.inputs),len(lex.words)).eval().requires_grad_(False)
    old.load_state_dict(wc['field142']);old.scale134=1.
    field=Field145(len(lex.inputs),len(lex.words))
    load=field.load_state_dict(wc['field142'],strict=False)
    assert load.missing_keys and all('145' in k for k in load.missing_keys) and not load.unexpected_keys
    oldparams=[p for n,p in field.named_parameters() if '134' not in n and '142' not in n and '145' not in n]
    attnparams=[p for n,p in field.named_parameters() if '134' in n]
    opt=torch.optim.AdamW(oldparams,lr=.002,weight_decay=.01)
    opt.add_param_group({'params':attnparams,'lr':.001,'weight_decay':.01})
    opt.add_param_group({'params':[field.position142],'lr':.0005,'weight_decay':.01})
    opt.load_state_dict(wc['optimizer142'])
    expected=wc['optimizer_steps']
    for group,step in zip(opt.param_groups,expected):
        assert all(int(opt.state[p]['step'])==step for p in group['params'])
    opt.param_groups[0]['lr']=.0004;opt.param_groups[1]['lr']=.00025
    opt.param_groups[2]['lr']=.00025
    opt.add_param_group({'params':[p for n,p in field.named_parameters() if '145' in n],'lr':.0006,'weight_decay':.01})
    cp=panel48(lex,cal);dp=panel48(lex,[(r['context'],r['target'],r['book'],'dev') for r in rows])
    fp=panel48(lex,fresh_rows(a.books,rows,dm))
    panels=[('cal',cp),('dev',dp),('fresh',fp)]
    with torch.no_grad():assert torch.equal(old(dp[0][:16]),field(dp[0][:16]))
    before={k:measure(old,p,True) for k,p in panels}
    initial={k:measure(field,p,True) for k,p in panels}
    print('RAW145_BASE '+json.dumps(dict(inherited=before,zero_init=initial)),flush=True)
    g1,s1=prefix_groups(lex,1);g2,s2=prefix_groups(lex,2);trace=[]
    for i in range(a.steps):
        # Long contexts learn from expanded corpus; short replay uses the
        # original 12-word route, not truncated long-state approximations.
        x,y=stream.sample(rng,64);rx,ry=replay.sample(rng,32)
        z=field(x);rz=field(rx)
        ce=F.cross_entropy(z,y);short_ce=F.cross_entropy(rz,ry)
        p1=prefix_loss(z,y,g1,s1);p2=prefix_loss(z,y,g2,s2)
        with torch.no_grad():teacher=old(rx).softmax(-1)
        keep=F.kl_div(rz.log_softmax(-1),teacher,reduction='batchmean')
        known=y!=0
        wrong=z.masked_fill(F.one_hot(y,z.shape[-1]).bool(),-1e9).amax(-1)
        gold=z.gather(1,y[:,None]).squeeze(1)
        rank=F.softplus(wrong[known]-gold[known]).mean() if known.any() else ce*0.
        loss=ce+.5*short_ce+.12*p1+.08*p2+.08*keep+.08*rank
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(field.parameters(),1.,error_if_nonfinite=True);opt.step()
        if i==0 or (i+1)%512==0 or i+1==a.steps:
            item=dict(step=i+1,long_ce=float(ce.detach()),short_ce=float(short_ce.detach()),
                prefix1=float(p1.detach()),prefix2=float(p2.detach()),retain=float(keep.detach()),rank=float(rank.detach()))
            trace.append(item);print('RAW145_TRACE '+json.dumps(item),flush=True)
    field.eval().requires_grad_(False)
    for group,step in zip(opt.param_groups,expected+[0]):
        assert all(int(opt.state[p]['step'])==step+a.steps for p in group['params'])
    final={k:measure(field,p,True) for k,p in panels}
    short_final={k:measure(field,p,False) for k,p in panels}
    print('RAW145_WORD '+json.dumps(dict(baseline=before,untrained_long=initial,final=final,short_after=short_final)),flush=True)
    inherited=LongWords(lex,old);learn=LongWords(lex,field)
    w131=wc['weight131'];oldweight=wc['weight142'];strength=ck['recurrence144']['strength']
    prior=WordMix(net,expert,gate,words,w131)
    baseline=Repair(net,expert,gate,words,w131,inherited,oldweight,strength=strength)
    weight,grid=calibrate(prior,learn,cal)
    model=Repair(net,expert,gate,words,w131,learn,weight,strength=strength)
    with torch.no_grad():
        for r in rows[:5]:
            h=r['context'];t=r['target'][:32];x,y,n=batch([(h,t,'','')])
            law=model(x,n).double().softmax(-1);st,an,q=model.prefill(h)
            for j,b in enumerate(t):
                np.testing.assert_allclose(q,law[0,len(h)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and abs(q.sum()-1)<1e-6
                st,q=model.advance(st,an,b)
        x,y,n=batch([(b'User: Color?\nAssistant: ',b'Blue.','a','chat')])
        assert torch.equal(model(x,n),baseline(x,n))
    results={};cert={}
    for label,m,l in [('repair144',baseline,inherited),('deep145',model,learn)]:
        print('RAW145_MODEL '+label,flush=True);results[label]=run(m,rows)
        records=[]
        for r in rows:
            h=r['context'];seed=set(word_search(m,h))|set(words.candidates(h,32))|set(l.candidates(h,32))
            f=bounded_search(m,h,budget=1024,seed=sorted(seed));rank=f['words']
            records.append(dict(book=r['book'],target=r['word'].decode(),rank=[w.decode() for w in rank],
                certified=f['certified'],top1=bool(rank and rank[0]==r['word']),top5=r['word'] in rank))
        stats={k:sum(r[k] for r in records) for k in ('certified','top1','top5')};stats['n']=len(records)
        print('RAW145_CERT '+json.dumps(dict(label=label,**stats)),flush=True)
        cert[label]=dict(summary=stats,records=records)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(ck);payload.update(architecture='Raw145',parent_sha256=sha,
        word_checkpoint=dict(field145=field.state_dict(),optimizer145=opt.state_dict(),words=lex.words,inputs=lex.inputs,
            weight131=w131,weight145=weight,horizon=LONG,optimizer_steps=[v+a.steps for v in expected+[0]]))
    torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,weight=weight,grid=grid,trace=trace,
        word=dict(baseline=before,untrained_long=initial,final=final,short_after=short_final),
        results=results,certified=cert,expanded_manifest=em,train_manifest=tm,dev_manifest=dm,
        causal_parity=True,chat_exact=True,initial_rollback=True,optimizer_history=True,promotion=False),
        indent=2,allow_nan=False))
    print('RAW145_FINAL '+json.dumps(dict(weight=weight,steps=a.steps,optimizer_steps=[v+a.steps for v in expected+[0]],
        causal_parity=True,chat_exact=True)),flush=True)
if __name__=='__main__':main()
