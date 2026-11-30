"""Raw159: native top-down word intent, matched training control.
The previous delimiter predicts a latent intent that is held during spelling.
Both decoder heads read one latent representation, no vocabulary lookup
at inference. Compare added geometry against continued Raw158 training on
identical batches and objectives. Preserve every inherited AdamW group.
"""
import argparse,copy,hashlib,json,math,re,time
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
from audit156 import D,Signed,sample,word_panel,audit,stochastic
from audit157 import parity,controls
from audit158 import Predictive,rank_loss,event_check
from train126 import score
from train115 import digest

class Intent(Predictive):
    def __init__(self,nwords):
        super().__init__(nwords)
        self.intent159=nn.Sequential(nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D),nn.LayerNorm(D))
        self.couple159=nn.Linear(3*D,D)
        self.signed159=Signed(D)
        self.gate159=nn.Linear(2*D,D)
        self.out159=nn.Linear(D,D,bias=False)
        nn.init.zeros_(self.out159.weight)
        self.enabled159=True
        self.intent_mode159='correct'
    def encode(self,x,state=None,remote=True):
        old=None if state is None else state[:8]
        previous=self.emb.weight.new_zeros((len(x),D)) if state is None else state[8]
        z,old=super().encode(x,old,remote)
        # A delimiter is consumed before predicting the first letter.
        # Hold exactly that latent through all bytes of the unfinished word.
        boundary=~self.letters[x]
        idx=torch.arange(1,x.shape[1]+1,device=x.device)[None].expand_as(x)
        seen=torch.where(boundary,idx,0).cummax(1).values
        candidates=self.intent159(z)
        choices=torch.cat((previous[:,None],candidates),1)
        intent=choices.gather(1,seen[...,None].expand(-1,-1,D))
        final=intent[:,-1]
        if self.intent_mode159=='zero':intent=torch.zeros_like(intent)
        elif self.intent_mode159=='wrong':intent=intent.roll(1,0)
        r=self.signed159(self.couple159(torch.cat((z,intent,z*intent),-1)))
        g=self.gate159(torch.cat((z,intent),-1)).sigmoid()
        if self.enabled159:z=z+self.out159(r*g)
        return z,(*old,final)

def make_optimizer(net,checkpoint,new):
    groups=[]
    for tag in ('base','157','158'):
        ps=[p for n,p in net.named_parameters() if
            (tag=='base' and not any(t in n for t in ('157','158','159'))) or
            (tag!='base' and tag in n)]
        assert ps
        groups.append(ps)
    opt=torch.optim.AdamW(groups[0],lr=.0008)
    for ps in groups[1:]:opt.add_param_group(dict(params=ps,lr=.0008))
    opt.load_state_dict(copy.deepcopy(checkpoint['optimizer']))
    for g,s in zip(opt.param_groups,checkpoint['optimizer_steps']):
        assert all(int(opt.state[p]['step'])==s for p in g['params'])
        g['lr']=.0008
    if new:opt.add_param_group(dict(params=[p for n,p in net.named_parameters() if '159' in n],
        lr=.001,weight_decay=.01))
    return opt

def loss_for(net,x,y,w):
    z,_=net.encode(x);p=net.byte(z);m=w>=0
    wp=net.wordhead(z[m]);gold=w[m]
    bc=F.cross_entropy(p.flatten(0,1),y.flatten())
    wc=F.cross_entropy(wp,gold)
    return bc+.35*wc,bc,wc

@torch.no_grad()
def intent_ablation(net,rows):
    rr=[(r['context'],r['target'],r['book'],'fresh') for r in rows]
    out={}
    for mode in ('correct','zero','wrong'):
        net.intent_mode159=mode
        out[mode]=score(net,rr)['overall']
    net.intent_mode159='correct'
    net.enabled159=False
    out['residual_disabled']=score(net,rr)['overall']
    net.enabled159=True
    return out

def steps_of(opt):
    steps=[]
    for g in opt.param_groups:
        v={int(opt.state[p]['step']) for p in g['params']};assert len(v)==1
        steps.append(v.pop())
    return steps

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(15900);rng=np.random.default_rng(15901)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw158Candidate';nc=ck['native158']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    parent=Predictive(len(lex.words)).eval().requires_grad_(False);parent.load_state_dict(nc['state'])
    control=Predictive(len(lex.words));control.load_state_dict(nc['state'])
    candidate=Intent(len(lex.words));load=candidate.load_state_dict(nc['state'],strict=False)
    assert not load.unexpected_keys and all('159' in k for k in load.missing_keys)
    x=torch.randint(0,256,(3,129))
    with torch.no_grad():assert torch.equal(candidate(x),parent(x)) and torch.equal(control(x),parent(x))
    parity(candidate)
    source=[c for c in more if len(c)>1281];assert source
    event_check(candidate,source,lex,rng)
    opts=[make_optimizer(control,nc,False),make_optimizer(candidate,nc,True)]
    def storage_ids(o):
        return {v.untyped_storage().data_ptr() for s in o.state.values() for v in s.values() if torch.is_tensor(v)}
    assert not storage_ids(opts[0])&storage_ids(opts[1]), 'optimizer state aliasing'
    print('RAW159_OPT_ISOLATION '+json.dumps(dict(steps=[steps_of(o) for o in opts[:1]],independent=True)),flush=True)
    models=[control,candidate]
    trace=[];tokens=0;t0=time.perf_counter()
    for i in range(a.steps):
        length=256 if i%4 else 768
        x,y,w=sample(source,lex,rng,8,length)
        stats=[]
        for j,(net,opt) in enumerate(zip(models,opts)):
            loss,bc,wc=loss_for(net,x,y,w)
            # Same random histories per model. Each chooses its own model-
            # dependent hard negatives, as in Raw158. No teacher forcing at
            # deployment; ranking uses the native autoregressive event law.
            if i%8==0:
                r=np.random.default_rng(15910+i)
                ev,rank=rank_loss(net,source,lex,r)
                loss=loss+.025*ev+.1*rank
            opt.zero_grad();assert torch.isfinite(loss);loss.backward()
            if i==0:assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
            stats.append(dict(byte_ce=float(bc.detach()),word_ce=float(wc.detach())))
        tokens+=y.numel()
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            with torch.no_grad():
                for net,stat in zip(models,stats):stat['cal']=score(net,cal[:12])['overall']
            r=dict(step=i+1,tokens_each=tokens,control=stats[0],intent=stats[1],
                combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(r);print('RAW159_TRACE '+json.dumps(r),flush=True)
    control.eval().requires_grad_(False);candidate.eval().requires_grad_(False)
    parity(candidate);event_check(candidate,source,lex,rng)
    expected=[v+a.steps for v in nc['optimizer_steps']]
    actual=[steps_of(o) for o in opts]
    print('RAW159_OPT_FINAL '+json.dumps(dict(actual=actual,expected=[expected,expected+[a.steps]])),flush=True)
    assert actual==[expected,expected+[a.steps]]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(control=control.state_dict(),intent=candidate.state_dict(),optimizers=[o.state_dict() for o in opts],optimizer_steps=actual,parent_sha256=sha),a.out.with_name('raw159-trained-before-audit.pt'))
    # Calibration decision before evaluating held-out books.
    calrows=cal[12:];assert len(calrows)>20
    cv=[score(m,calrows)['overall'] for m in models]
    selected='intent' if cv[1]['bpb']<cv[0]['bpb']-.002 else 'control'
    print('RAW159_SELECT '+json.dumps(dict(control=cv[0],intent=cv[1],selected=selected)),flush=True)
    fr=fresh(a.books,dm,rows)
    results={}
    for name,net in [('parent',parent),('control',control),('intent',candidate)]:
        fixed=run(net,rows)
        field=word_panel(net,lex,fr)
        cert=dict(fixed=audit(net,rows),fresh=audit(net,fr))
        freshbyte=score(net,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        samples=stochastic(net,rows)
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,samples=samples)
        print('RAW159_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte)),flush=True)
        for v in samples[:3]:print('RAW159_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    ablation=intent_ablation(candidate,fr)
    print('RAW159_ABLATION '+json.dumps(ablation),flush=True)
    assert digest(a.parent)==sha
    # Store both outcomes for reproducibility without promoting either.
    # Only the CAL-selected path is the candidate's continuation state.
    choice=0 if selected=='control' else 1
    payload=dict(ck,architecture='Raw159Candidate',parent_sha256=sha,promotion=False,
        native159=dict(state=models[choice].state_dict(),optimizer=opts[choice].state_dict(),
            optimizer_steps=actual[choice],variant=selected,words=lex.words,inputs=lex.inputs))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    torch.save(dict(state=models[1-choice].state_dict(),optimizer=opts[1-choice].state_dict(),
        optimizer_steps=actual[1-choice],variant='intent' if choice==0 else 'control'),a.out.with_name('raw159-control-comparison.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,
        results=results,ablation=ablation,optimizer_steps=actual,train_manifest=tm,expanded_manifest=em,
        dev_manifest=dm,causal=True,chunk_parity=True,initial_rollback=True,promotion=False),indent=2,allow_nan=False))
    print('RAW159_FINAL '+json.dumps(dict(selected=selected,steps=a.steps,tokens_each=tokens,
        optimizer_steps=actual,promotion=False)),flush=True)
if __name__=='__main__':main()
