"""Raw163: native retrieval-to-spelling integration.
Continue Raw162 only after successful checkpoint recovery. Preserve all
Raw158 weights and optimizer state. Use actual normalized complete-word
event loss on eligible repeated events, not merely the auxiliary word head.
No oracle addresses at deployment. Report eligible and ordinary events.
"""
import argparse,json,math,time,hashlib,re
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
from audit156 import D,Signed,sample,word_panel,audit,stochastic
from audit157 import parity
from audit158 import event_check
from audit161 import N,labels
from audit162 import SupervisedRing,targets
from train126 import score
from train115 import digest

class Spelling(SupervisedRing):
    def __init__(self,nwords):
        super().__init__(nwords)
        self.couple163=nn.Linear(3*D+4,D)
        self.signed163=Signed(D)
        self.gate163=nn.Linear(2*D+4,D)
        self.out163=nn.Linear(D,D,bias=False)
        nn.init.zeros_(self.out163.weight)
        self.enabled163=True
    def features(self,x,state=None,remote=True):
        z,st,r,lp=super().features(x,state,remote)
        p=lp.exp()
        evidence=torch.stack((p[...,-1],p[...,:N].amax(-1),
            p[...,:N].topk(5,dim=-1).values.sum(-1),
            -(p*lp).sum(-1)/math.log(N+1)),-1)
        u=self.signed163(self.couple163(torch.cat((z,r,z*r,evidence),-1)))
        g=self.gate163(torch.cat((z,r,evidence),-1)).sigmoid()
        if self.enabled163:z=z+self.out163(u*g)
        return z,st,r,lp

def spans(x,y,lex,positive,absent):
    # Event starts at m.start()-1, letters occupy [s,e), termination at e.
    # Labels are used only for the objective/diagnostics, never the encoder.
    eligible=[];ordinary=[]
    for b in range(len(x)):
        raw=bytes(x[b].tolist()+[int(y[b,-1])])
        for m in WORD.finditer(raw):
            s,e=m.start()-1,m.end()-1
            if s<0 or e>=x.shape[1] or m.end()>=len(raw):continue
            if positive[b,s]:eligible.append((b,s,e))
            elif absent[b,s]:ordinary.append((b,s,e))
    return eligible,ordinary

def event_nll(logits,y,events):
    if not events:return logits.new_empty((0,))
    logp=logits.log_softmax(-1)
    observed=logp.gather(-1,y[...,None]).squeeze(-1)
    cum=F.pad(observed.cumsum(1),(1,0))
    b,s,e=torch.as_tensor(events,device=y.device).T
    delim=torch.as_tensor(DELIMS,device=y.device)
    end=torch.logsumexp(logp[b,e][:,delim],-1)
    return -(cum[b,e]-cum[b,s]+end)

def loss_for(net,x,y,w,lex):
    net.capture162=True
    z,_,r,lp=net.features(x)
    writes=net.writes162;net.capture162=False;net.writes162=None
    logits=net.byte(z)
    bc=F.cross_entropy(logits.transpose(1,2),y)
    mask=w>=0;wc=F.cross_entropy(net.wordhead(z[mask]),w[mask])
    pos,gold=labels(x,y,lex);active=gold>=0
    written,absent=targets(x,y,lex);wm=written>=0
    good,ordinary=spans(x,y,lex,active,absent)
    zero=logits.sum()*0.
    if active.any():
        addr=-torch.logsumexp(lp[active][:,:N].masked_fill(~pos[active],-1e9),-1).mean()
        retrieval=F.cross_entropy(net.wordhead(r[active]),gold[active])
    else:addr=zero;retrieval=zero
    stored=F.cross_entropy(net.wordhead(net.signed161(net.read161(writes[wm]))),written[wm]) if wm.any() else zero
    null=-lp[absent][:,-1].mean() if absent.any() else zero
    nll=event_nll(logits,y,good)
    event=nll.mean() if len(nll) else zero
    contrast=zero
    if good and len(x)>1:
        # Same bytes and inherited states. Only associative query is swapped.
        net.mode161='wrong'
        try:
            with torch.no_grad():wrong=event_nll(net(x),y,good)
        finally:net.mode161='correct'
        contrast=F.relu(.15+nll-wrong).mean()
    loss=bc+.35*wc+.30*addr+.15*retrieval+.20*stored+.04*null+.12*event+.08*contrast
    return loss,dict(byte_ce=float(bc.detach()),word_ce=float(wc.detach()),
        address_ce=float(addr.detach()),storage_ce=float(stored.detach()),
        event_ce=float(event.detach()),contrast=float(contrast.detach()),events=len(good))

@torch.no_grad()
def panel(net,root,dm,lex):
    names={v['book']:v for v in dm};raw=[]
    for f in sorted(root.rglob('*.txt')):
        if f.stem not in names:continue
        r=names.pop(f.stem);s=f.read_bytes();assert hashlib.sha256(s).hexdigest()==r['sha256']
        s=re.sub(rb'\s+',b' ',s)
        if len(s)<1537:continue
        rng=np.random.default_rng(int(r['sha256'][16:24],16)^16301)
        for _ in range(4):
            at=int(rng.integers(0,len(s)-1537+1));raw.append(s[at:at+1537])
    assert not names and len(raw)>100
    full=torch.tensor([list(v) for v in raw]);results={}
    for mode in ('correct','wrong','zero'):
        net.mode161=mode
        n=ordinary_n=0;goodloss=ordinaryloss=bits=0.;bytes_n=0
        for b in full.split(4):
            x=b[:,:-1];y=b[:,1:];p,g=labels(x,y,lex);_,absent=targets(x,y,lex)
            good,ordinary=spans(x,y,lex,g>=0,absent)
            logits=net(x)
            goodloss+=float(event_nll(logits,y,good).sum());n+=len(good)
            ordinaryloss+=float(event_nll(logits,y,ordinary).sum());ordinary_n+=len(ordinary)
            bits+=float(F.cross_entropy(logits.transpose(1,2),y,reduction='sum'))/math.log(2)
            bytes_n+=y.numel()
        results[mode]=dict(events=n,event_ce=goodloss/max(1,n),absent_events=ordinary_n,
            absent_event_ce=ordinaryloss/max(1,ordinary_n),bpb=bits/bytes_n,bytes=bytes_n)
        print('RAW163_PANEL '+json.dumps(dict(mode=mode,**results[mode])),flush=True)
    net.mode161='correct';assert results['correct']['events']>100
    return results

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1536);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(16300);rng=np.random.default_rng(16302)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw162Candidate'
    nc=ck['native158'];rc=ck['ring162']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    full=dict(nc['state'],**rc['state'])
    parent=SupervisedRing(len(lex.words)).eval().requires_grad_(False);parent.load_state_dict(full)
    net=Spelling(len(lex.words));load=net.load_state_dict(full,strict=False)
    assert not load.unexpected_keys and all('163' in k for k in load.missing_keys)
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():assert torch.equal(net(x),parent(x))
    parity(net)
    for name,p in net.named_parameters():p.requires_grad_('161' in name or '163' in name)
    old=[p for name,p in net.named_parameters() if '161' in name]
    new=[p for name,p in net.named_parameters() if '163' in name]
    opt=torch.optim.AdamW(old,lr=.0006);opt.load_state_dict(rc['optimizer'])
    assert all(int(opt.state[p]['step'])==rc['steps'] for p in old)
    opt.param_groups[0]['lr']=.00035
    opt.add_param_group(dict(params=new,lr=.001,weight_decay=.01))
    source=[c for c in more if len(c)>2305];assert source
    event_check(net,source,lex,rng)
    trace=[];tokens=hits=0;t0=time.perf_counter()
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,6,1024 if i%4==0 else 512)
        loss,r=loss_for(net,x,y,w,lex)
        opt.zero_grad();assert torch.isfinite(loss);loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in old+new)
        torch.nn.utils.clip_grad_norm_(old+new,1.,error_if_nonfinite=True);opt.step()
        hits+=r['events'];tokens+=y.numel()
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            r.update(step=i+1,tokens=tokens,event_count=hits,bytes_per_second=tokens/(time.perf_counter()-t0))
            trace.append(r);print('RAW163_TRACE '+json.dumps(r),flush=True)
    assert hits>100
    assert all(int(opt.state[p]['step'])==rc['steps']+a.steps for p in old)
    assert all(int(opt.state[p]['step'])==a.steps for p in new)
    assert all(torch.equal(v,net.state_dict()[k]) for k,v in nc['state'].items())
    net.eval().requires_grad_(False);parity(net);event_check(net,source,lex,rng)
    fr=fresh(a.books,dm,rows);results={}
    for name,m in [('raw162',parent),('spelling163',net)]:
        print('RAW163_MODEL '+name,flush=True)
        fixed=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        samples=stochastic(m,rows);controls=panel(m,a.books,dm,lex)
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,samples=samples,controls=controls)
        print('RAW163_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte)),flush=True)
        for v in samples[:3]:print('RAW163_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    net.enabled163=False
    ablation=score(net,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
    net.enabled163=True
    print('RAW163_ABLATION '+json.dumps(ablation),flush=True)
    assert digest(a.parent)==sha
    steps=[rc['steps']+a.steps,a.steps]
    payload=dict(ck,architecture='Raw163Candidate',parent_sha256=sha,promotion=False,
        ring163=dict(state={k:v for k,v in net.state_dict().items() if '161' in k or '163' in k},
            optimizer=opt.state_dict(),optimizer_steps=steps))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,results=results,ablation=ablation,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        frozen_parent_exact=True,promotion=False),indent=2,allow_nan=False))
    print('RAW163_FINAL '+json.dumps(dict(steps=a.steps,optimizer_steps=steps,
        events=hits,tokens=tokens,promotion=False)),flush=True)
if __name__=='__main__':main()
