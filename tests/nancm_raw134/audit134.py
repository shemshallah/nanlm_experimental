"""Raw134: signed contextual attention over the recovered Raw133 word field.

Old tensors and Adam moments are retained exactly. The new pathway learns
context-dependent residuals through the existing vocabulary readout. The
training corpus and vocabulary are unchanged; CAL selects the byte transport
weight, and a larger book-disjoint DEV panel evaluates whole-word predictions.
"""
import argparse,copy,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import batch
from field127 import Chat127
from audit128 import fixtures,run
from audit129 import corpus,Suffix
from audit130 import Gate,Unified
from audit131 import WORD,WordMix
from audit132 import ContextWords
from audit133 import Lexicon,Field,NeuralWords,NeuralMix,calibrate,search_audit,HORIZON
from train115 import digest

class Field134(Field):
    def __init__(self,nin,nout):
        super().__init__(nin,nout)
        self.scale134=0.
        self.query134=nn.Linear(192,96,bias=False)
        self.key134=nn.Linear(192,96,bias=False)
        self.value134=nn.Linear(192,192,bias=False)
        self.position134=nn.Parameter(torch.zeros(HORIZON))
        self.cross134=nn.Linear(192,192,bias=False)
        self.gate134=nn.Linear(384,192)
        self.norm134=nn.LayerNorm(192)
        self.out134=nn.Linear(192,192,bias=False)
        nn.init.zeros_(self.out134.weight)
    def forward(self,x):
        logits=super().forward(x)
        if self.scale134==0.:return logits
        states,_=self.gru(self.embed(x));last=states[:,-1]
        q=self.query134(last);k=self.key134(states)
        score=torch.einsum('bd,btd->bt',q,k)/math.sqrt(96.)+self.position134
        attn=score.softmax(-1)
        memory=torch.einsum('bt,btd->bd',attn,self.value134(states))
        w=self.cross134.weight
        w=w/w.abs().sum(-1,keepdim=True).clamp_min(1.)
        p,n=(memory+.5*F.linear(memory.tanh(),w)).chunk(2,-1)
        signed=self.norm134(torch.cat((p.tanh()*torch.sigmoid(p-n),n.tanh()*torch.sigmoid(n-p)),-1))
        gate=self.gate134(torch.cat((last,memory),-1)).sigmoid()
        residual=self.out134(signed*gate).tanh()
        # The shared vocabulary readout makes the new pathway a correction
        # to the inherited field rather than an independent answer generator.
        return logits+self.scale134*F.linear(residual,self.read.weight)

def word_panel(lex,rows):
    xx=[];yy=[];books=[]
    for row in rows:
        h,t,key,*_=row
        raw=h+t;matches=list(WORD.finditer(raw))
        for i,m in enumerate(matches):
            if m.start()<len(h) or m.end()>=len(raw) or i<HORIZON:continue
            if not 1<=len(m.group())<=20:continue
            xx.append(lex.encode([z.group() for z in matches[i-HORIZON:i]]))
            yy.append(lex.ids.get(m.group(),0));books.append(key)
    assert len(xx)>500 and len(set(books))>20
    return torch.tensor(xx),torch.tensor(yy),books

@torch.no_grad()
def measure(field,panel):
    x,y,books=panel;known=y!=0
    z=torch.cat([field(v) for v in x.split(128)])
    r=torch.cat([field(v.flip(-1)) for v in x.split(128)])
    top=z[:,1:].topk(5,dim=-1).indices+1
    hit1=(top[:,0]==y)&known;hit5=(top==y[:,None]).any(-1)&known
    return dict(n=len(y),books=len(set(books)),known=int(known.sum()),
        top1=int(hit1.sum()),top5=int(hit5.sum()),ce=float(F.cross_entropy(z,y)),
        reverse_ce=float(F.cross_entropy(r,y)),
        known_ce=float(F.cross_entropy(z[known],y[known])))

def preflight():
    torch.manual_seed(13400)
    p=Field(63,63).eval()
    m=Field134(63,63).eval()
    load=m.load_state_dict(p.state_dict(),strict=False)
    assert not load.unexpected_keys and all('134' in n for n in load.missing_keys)
    x=torch.randint(0,64,(4,HORIZON))
    assert torch.equal(p(x),m(x))
    m.scale134=1.;assert torch.equal(p(x),m(x))
    for n,w in m.named_parameters():w.requires_grad_('134' in n)
    opt=torch.optim.AdamW([w for w in m.parameters() if w.requires_grad],lr=.001)
    for _ in range(2):
        opt.zero_grad();F.cross_entropy(m(x),torch.arange(4)).backward();opt.step()
    assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in m.parameters() if w.requires_grad)
    m.scale134=0.;assert torch.equal(p(x),m(x))
    print('RAW134_PREFLIGHT '+json.dumps(dict(zero_init=True,rollback=True,gradient=True)),flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','selector','word-parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=4096);a=ap.parse_args()
    torch.set_num_threads(2);preflight();torch.manual_seed(13401);rng=np.random.default_rng(13402)
    ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    gc=torch.load(a.selector,map_location='cpu',weights_only=True)
    wc=torch.load(a.word_parent,map_location='cpu',weights_only=True)
    assert wc['parent_sha256']==digest(a.parent)==gc['parent_sha256']
    assert wc['selector_sha256']==digest(a.selector)
    net=Chat127().eval().requires_grad_(False);net.load_state_dict(ck['chat127']);net.scale127=1.
    gate=Gate().eval().requires_grad_(False);gate.load_state_dict(gc['gate130'])
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    expert=Suffix(chunks);words=ContextWords(chunks);lex=Lexicon(chunks)
    assert lex.words==wc['words'] and lex.inputs==wc['inputs']
    xx,yy=lex.training(chunks)
    old=Field(len(lex.inputs),len(lex.words)).eval().requires_grad_(False);old.load_state_dict(wc['field133'])
    field=Field134(len(lex.inputs),len(lex.words))
    load=field.load_state_dict(wc['field133'],strict=False)
    assert not load.unexpected_keys and all('134' in n for n in load.missing_keys)
    oldparams=[p for n,p in field.named_parameters() if '134' not in n]
    newparams=[p for n,p in field.named_parameters() if '134' in n]
    opt=torch.optim.AdamW(oldparams,lr=.002,weight_decay=.01)
    opt.load_state_dict(wc['optimizer133']);oldopt=copy.deepcopy(opt.state_dict())
    assert all(int(opt.state[p]['step'])==wc['steps'] for p in oldparams)
    for p in oldparams:p.requires_grad_(False)
    opt.add_param_group({'params':newparams,'lr':.001,'weight_decay':.01})
    field.scale134=1.
    cp=word_panel(lex,cal)
    dp=word_panel(lex,[(r['context'],r['target'],r['book'],'dev') for r in rows])
    print('RAW134_BASE '+json.dumps(dict(cal=measure(old,cp),dev=measure(old,dp))),flush=True)
    trace=[]
    for i in range(a.steps):
        ix=rng.integers(len(yy),size=128)
        x=torch.from_numpy(xx[ix]).long();y=torch.from_numpy(yy[ix]).long()
        z=field(x)
        with torch.no_grad():teacher=old(x).softmax(-1)
        ce=F.cross_entropy(z,y)
        retain=F.kl_div(z.log_softmax(-1),teacher,reduction='batchmean')
        # Hard negatives arise from reordered *observed* context only. Use
        # a capped pairwise margin on known targets, not synthetic labels.
        zr=field(x.flip(-1));known=(y!=0)&(x!=x.flip(-1)).any(-1)
        true_lp=z.log_softmax(-1).gather(1,y[:,None]).squeeze(1)
        wrong_lp=zr.log_softmax(-1).gather(1,y[:,None]).squeeze(1)
        contrast=F.relu(.5-true_lp[known]+wrong_lp[known]).mean() if known.any() else ce*0.
        loss=ce+.08*retain+.04*contrast
        opt.zero_grad(set_to_none=True);assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(newparams,1.,error_if_nonfinite=True);opt.step()
        if i==0 or (i+1)%512==0 or i+1==a.steps:
            rec=dict(step=i+1,ce=float(ce.detach()),retain=float(retain.detach()),contrast=float(contrast.detach()))
            trace.append(rec);print('RAW134_TRACE '+json.dumps(rec),flush=True)
    field.eval().requires_grad_(False)
    after=opt.state_dict()
    assert after['param_groups'][0]==oldopt['param_groups'][0]
    for key,st in oldopt['state'].items():
        for k,v in st.items():
            w=after['state'][key][k];assert torch.equal(v,w) if torch.is_tensor(v) else v==w
    assert all(int(opt.state[p]['step'])==a.steps for p in newparams)
    for n,w in old.state_dict().items():assert torch.equal(w,field.state_dict()[n])
    field.scale134=0.
    with torch.no_grad():assert torch.equal(field(dp[0][:16]),old(dp[0][:16]))
    field.scale134=1.
    word_results=dict(baseline=dict(cal=measure(old,cp),dev=measure(old,dp)),
                      final=dict(cal=measure(field,cp),dev=measure(field,dp)))
    print('RAW134_WORD '+json.dumps(word_results),flush=True)
    inherited=NeuralWords(lex,old);new=NeuralWords(lex,field)
    w131=wc['weight131'];w133=wc['weight133']
    prior=WordMix(net,expert,gate,words,w131)
    base=NeuralMix(net,expert,gate,words,w131,inherited,w133)
    weight,grid=calibrate(prior,new,cal)
    model=NeuralMix(net,expert,gate,words,w131,new,weight)
    # Do not equate the new calibrated transport weight with architecture
    # rollback: the exact inherited word law is also checked independently.
    rollback=NeuralMix(net,expert,gate,words,w131,new,w133)
    field.scale134=0.;new.distribution.cache_clear()
    with torch.no_grad():
        for r in rows[:5]:
            p=r['context'];y=r['target'][:24];x,t,n=batch([(p,y,'','')])
            assert torch.equal(rollback(x,n),base(x,n))
    field.scale134=1.;new.distribution.cache_clear()
    with torch.no_grad():
        for r in rows[:5]:
            p=r['context'];y=r['target'][:24];x,t,n=batch([(p,y,'','')])
            law=model(x,n).double().softmax(-1);st,an,q=model.prefill(p)
            for j,b in enumerate(y):
                np.testing.assert_allclose(q,law[0,len(p)-1+j].numpy(),rtol=3e-4,atol=3e-6)
                assert np.isfinite(q).all() and abs(q.sum()-1)<1e-6
                st,q=model.advance(st,an,b)
        chat=[(b'User: What is the color of grass?\nAssistant: ',b'Green.','a','chat'),
              (b'User: A=red B=blue. Return B.\nAssistant: ',b'blue','b','chat')]
        x,y,p=batch(chat);assert torch.equal(model(x,p),base(x,p))
    results={}
    for label,m in [('neural133',base),('attention134',model)]:
        print('RAW134_MODEL '+label,flush=True);results[label]=run(m,rows)
    search=search_audit(model,words,new,rows)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    # Single portable state package; the deterministic corpus tables are
    # rebuilt from the recorded manifest, not silently replaced.
    torch.save(dict(architecture='Raw134',chat_checkpoint=ck,selector_checkpoint=gc,
        word_checkpoint=dict(field134=field.state_dict(),optimizer134=after,words=lex.words,inputs=lex.inputs,
        weight131=w131,weight134=weight,inherited_steps=wc['steps'],additional_steps=a.steps),
        parent_sha256=digest(a.word_parent),chat_sha256=digest(a.parent),selector_sha256=digest(a.selector)),a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(weight131=w131,weight133=w133,weight134=weight,grid=grid,trace=trace,
        word=word_results,results=results,search=search,train_manifest=tm,dev_manifest=dm,
        optimizer_history=True,causal_parity=True,exact_rollback=True,promotion=False),indent=2,allow_nan=False))
    print('RAW134_FINAL '+json.dumps(dict(weight=weight,steps=a.steps,inherited_steps=wc['steps'],
        new_parameters=sum(p.numel() for p in newparams),optimizer_history=True,exact_rollback=True)),flush=True)
if __name__=='__main__':main()
