"""Raw168: tied predictive word geometry, native byte decoding.
A causal distribution over learned word classes forms a continuous
predictive plan at each delimiter. Carry its expected classifier geometry
through spelling, rather than a generic hidden-state projection (Raw159).
No dictionary strings, word trie, hard selection or probability mixture
during inference. Matched joint training from verified Raw162.
"""
import argparse,copy,json,math,time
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
from audit157 import parity
from audit158 import word_batch,event_scores,event_check
from audit162 import SupervisedRing,objective
from audit166 import make,steps,pointers,gen_panel
from audit167 import calibration_words,word_ce
from train126 import score
from train115 import digest

class Grounded(SupervisedRing):
    def __init__(self,nwords):
        super().__init__(nwords)
        self.plan168=nn.Linear(D,D,bias=False)
        self.interact168=nn.Linear(3*D+2,D)
        self.signed168=Signed(D)
        self.gate168=nn.Linear(2*D+2,D)
        self.out168=nn.Linear(D,D,bias=False)
        nn.init.zeros_(self.out168.weight)
        self.enabled168=True
        self.mode168='correct'
    def features(self,x,state=None,remote=True):
        B,T=x.shape
        z,st,r,lp=super().features(x,None if state is None else state[:13],remote)
        previous=z.new_zeros(B,D+2) if state is None else state[13]
        boundary=~self.letters[x]
        idx=torch.arange(1,T+1,device=x.device)[None].expand(B,T)
        seen=torch.where(boundary,idx,0).cummax(1).values
        # The word head is evaluated ONLY at causal delimiter positions.
        # Classifier rows are learned neural parameters, not literal words.
        p=self.wordhead(z[boundary]).softmax(-1)
        plan=self.plan168(p@F.normalize(self.wordhead.weight,dim=-1,eps=1e-6))
        entropy=-(p*p.clamp_min(1e-30).log()).sum(-1)/math.log(p.shape[-1])
        signal=torch.cat((plan,p[:,:1],entropy[:,None]),-1)
        dense=z.new_zeros(B,T,D+2)
        dense[boundary]=signal
        held=torch.cat((previous[:,None],dense),1).gather(1,seen[...,None].expand(B,T,D+2))
        final=held[:,-1]
        if self.mode168=='wrong':held=held.roll(1,0)
        elif self.mode168=='zero':held=torch.zeros_like(held)
        v,conf=held[...,:D],held[...,D:]
        u=self.signed168(self.interact168(torch.cat((z,v,z*v,conf),-1)))
        gate=self.gate168(torch.cat((z,v,conf),-1)).sigmoid()
        if self.enabled168:z=z+self.out168(u*gate)
        return z,(*st,final),r,lp

def candidate(nc,rc,lex):
    net=Grounded(len(lex.words))
    result=net.load_state_dict(dict(nc['state'],**rc['state']),strict=False)
    assert not result.unexpected_keys and all('168' in k for k in result.missing_keys)
    groups=[[p for n,p in net.named_parameters() if not any(t in n for t in ('157','158','161','168'))]]
    groups.extend([[p for n,p in net.named_parameters() if t in n] for t in ('157','158','161','168')])
    assert sum(map(len,groups))==len(list(net.parameters()))
    opt=torch.optim.AdamW(groups[0],lr=.0002)
    for g in groups[1:3]:opt.add_param_group(dict(params=g,lr=.0002))
    opt.load_state_dict(copy.deepcopy(nc['optimizer']))
    ring=torch.optim.AdamW(groups[3],lr=.0004)
    ring.load_state_dict(copy.deepcopy(rc['optimizer']))
    for g in opt.param_groups:g['lr']=.0002
    ring.param_groups[0]['lr']=.0004
    assert steps([opt,ring])==nc['optimizer_steps']+[rc['steps']]
    new=torch.optim.AdamW(groups[4],lr=.001,weight_decay=.01)
    return net,[opt,ring,new]

@torch.no_grad()
def test(net,parent):
    x=torch.tensor([list((b'The river rose. The river fell. '*10)[:256])]*3)
    assert torch.equal(net(x),parent(x))
    z,st=net.encode(x);parts=[];s=None
    for b in x.split(17,1):
        p,s=net.encode(b,s);parts.append(p)
    torch.testing.assert_close(z,torch.cat(parts,1),rtol=3e-4,atol=5e-5)
    for a,b in zip(st,s):torch.testing.assert_close(a,b,rtol=3e-4,atol=5e-5)
    # Test no-delimiter chunks and inherited plan carry.
    _,s=net.encode(torch.tensor([list(b'The ')]))
    _,t=net.encode(torch.tensor([list(b'river')]),s)
    assert torch.equal(s[-1],t[-1])
    print('RAW168_PREFLIGHT '+json.dumps(dict(initial_exact=True,wrap_chunk=True,plan_carry=True)),flush=True)

@torch.no_grad()
def diagnostic(net,rows):
    rr=[(r['context'],r['target'],r['book'],'fresh') for r in rows]
    results={}
    for mode in ('correct','wrong','zero','disabled'):
        net.enabled168=mode!='disabled';net.mode168=mode if mode!='disabled' else 'correct'
        results[mode]=score(net,rr)['overall']
    net.enabled168=True;net.mode168='correct'
    print('RAW168_ABLATION '+json.dumps(results),flush=True)
    return results

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(16800);rng=np.random.default_rng(16802)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw162Candidate'
    nc=ck['native158'];rc=ck['ring162']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    parent=SupervisedRing(len(lex.words)).eval().requires_grad_(False)
    parent.load_state_dict(dict(nc['state'],**rc['state']))
    arms=[make(nc,rc,lex),candidate(nc,rc,lex)]
    assert not pointers(arms[0][1])&pointers(arms[1][1])
    test(arms[1][0],parent);parity(arms[1][0])
    source=[c for c in more if len(c)>2305];assert source
    event_check(arms[1][0],source,lex,rng)
    trace=[];tokens=0;t0=time.perf_counter()
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,6,768 if i%4==0 else 512)
        stats=[]
        for j,(m,opts) in enumerate(arms):
            loss,r=objective(m,x,y,w,lex)
            # Equal whole-word supervision for both arms; only geometry differs.
            if i%4==0:
                erng=np.random.default_rng(16810+i)
                h,gold=word_batch(source,erng,n=12,context=256)
                z,st=m.encode(h)
                ce=-event_scores(m,m.byte(z[:,-1]),st,gold).mean()
                loss=loss+.08*ce;r['event_ce']=float(ce.detach())
            for o in opts:o.zero_grad()
            assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            for o in opts:o.step()
            stats.append(r)
        tokens+=y.numel()
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            rec=dict(step=i+1,tokens_each=tokens,control=stats[0],grounded=stats[1],
                combined_bytes_per_second=2*tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW168_TRACE '+json.dumps(rec),flush=True)
    expected=[s+a.steps for s in nc['optimizer_steps']+[rc['steps']]]
    assert steps(arms[0][1])==expected and steps(arms[1][1])==expected+[a.steps]
    for m,o in arms:m.eval().requires_grad_(False);parity(m);event_check(m,source,lex,rng)
    variants=[('raw162',parent),('control',arms[0][0]),('grounded',arms[1][0])]
    cr=calibration_words(cal);cv={}
    for name,m in variants:
        cv[name]=dict(byte=score(m,cal)['overall'],cert=audit(m,cr),event_ce=word_ce(m,cr),
            generation=gen_panel(m,cal))
    def safe(v,r):
        return v['byte']['bpb']<=r['byte']['bpb']+.005 and v['generation']['repetition']<=r['generation']['repetition']+.015
    ref,new=cv['control'],cv['grounded']
    selected='grounded' if safe(new,ref) and new['cert']['top1']>=ref['cert']['top1'] and new['cert']['top5']>=ref['cert']['top5'] and new['event_ce']<ref['event_ce']-.02 else 'control'
    if not safe(cv[selected],cv['raw162']):selected='raw162'
    print('RAW168_SELECT '+json.dumps(dict(selected=selected,cal={k:dict(bpb=v['byte']['bpb'],cert=v['cert'],event_ce=v['event_ce'],repetition=v['generation']['repetition']) for k,v in cv.items()})),flush=True)
    fr=fresh(a.books,dm,rows);results={}
    for name,m in variants:
        print('RAW168_MODEL '+name,flush=True)
        fixed=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        ce=word_ce(m,fr);samples=stochastic(m,rows)
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,event_ce=ce,samples=samples)
        print('RAW168_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte,event_ce=ce)),flush=True)
        for v in samples[:3]:print('RAW168_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    ablation=diagnostic(arms[1][0],fr)
    assert digest(a.parent)==sha
    payload=dict(ck,architecture='Raw168Diagnostic',parent_sha256=sha,promotion=False,
        native168=dict(selected=selected,variants={name:dict(state=m.state_dict(),
            optimizers=[o.state_dict() for o in opts],optimizer_steps=steps(opts))
            for name,(m,opts) in zip(('control','grounded'),arms)}))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,calibration=cv,selected=selected,results=results,
        ablation=ablation,train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        optimizer_steps=[expected,expected+[a.steps]],promotion=False),indent=2,allow_nan=False))
    print('RAW168_FINAL '+json.dumps(dict(selected=selected,steps_each=a.steps,tokens_each=tokens,
        optimizer_steps=[expected,expected+[a.steps]],promotion=False)),flush=True)
if __name__=='__main__':main()
