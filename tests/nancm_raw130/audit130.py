"""Raw130: trainable three-way causal selector and soft repetition energy.
Uses frozen v127 lineage (including exact v126), Raw129 corpus tables,
Dolly TRAIN, non-DEV book calibration and synthetic TRAIN replay.
No DEV-driven fitting or hard token blocking.
"""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import EOT,batch,load_data
from field125 import Chat125
from field127 import Chat127
from train126 import sample,score,generations
from train119 import natural,evaluate,generate
from train118 import recover_pairs
from train115 import values,digest
from curriculum125 import curriculum125
from curriculum124 import train_words124
from audit128 import fixtures,run
from audit129 import corpus,Suffix,Mix

def repeatmask(history):
    mask=np.zeros(256,dtype=np.float32)
    if len(history)<4:return mask
    suffix=history[-3:]
    for j in range(len(history)-3):
        if history[j:j+3]==suffix:mask[history[j+3]]=1.
    return mask

def feature(q,rep,chat,step):
    ent=-(q*np.log(np.maximum(q,1e-30))).sum(-1)/math.log(256)
    overlap=[np.minimum(q[i],q[j]).sum() for i,j in ((0,1),(0,2),(1,2))]
    return np.array([float(chat),min(step,256)/256,*ent,*q.max(-1),*overlap,
                     *(q*rep).sum(-1),rep.mean()],dtype=np.float32)

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(15,48),nn.GELU(),nn.Linear(48,4))
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():self.net[-1].bias.copy_(torch.tensor([0.,-1.,1.,-3.]))
    def forward(self,feat,q,rep):
        z=self.net(feat)
        w=z[...,:3].softmax(-1)
        p=(w[...,None]*q).sum(-2)
        strength=4*z[...,3:4].sigmoid()
        p=p*torch.exp(-strength*rep)
        return p/p.sum(-1,keepdim=True),w,strength

class Unified(nn.Module):
    def __init__(self,base,expert,gate):
        super().__init__();self.base=base;self.expert=expert;self.gate=gate;self.enabled=True
    def distributions(self,x,plen):
        logits=Chat125.forward(self.base,x,plen)
        other=self.base.residual127(x,logits)
        return logits,logits.double().softmax(-1).numpy(),other.double().softmax(-1).numpy()
    def inputs(self,q0,q1,prompt,history):
        q=np.stack((q0,q1,self.expert.prob((prompt+history)[-5:],8.))).astype(np.float32)
        rep=repeatmask(history)
        f=feature(q,rep,prompt.startswith(b'User: '),len(history))
        return f,q,rep
    @torch.no_grad()
    def law(self,q0,q1,prompt,history):
        if not self.enabled:return q0
        f,q,r=self.inputs(q0,q1,prompt,history)
        p,_,_=self.gate(torch.from_numpy(f),torch.from_numpy(q),torch.from_numpy(r))
        out=p.double().numpy();return out/out.sum()
    @torch.no_grad()
    def forward(self,x,plen):
        if not self.enabled:return Chat125.forward(self.base,x,plen)
        logits,q0,q1=self.distributions(x,plen);out=logits.clone()
        for i,n in enumerate(plen.tolist()):
            raw=bytes(x[i].tolist());p=raw[:n]
            for j in range(n-1,x.shape[1]):
                q=self.law(q0[i,j],q1[i,j],p,raw[n:j+1])
                out[i,j]=torch.from_numpy(np.log(np.maximum(q,1e-300))).to(out.dtype)
        return out
    @torch.no_grad()
    def prefill(self,prompt):
        st,an,q0=Chat125.prefill(self.base,prompt)
        h,s=self.base.gru127(self.base.embed127(torch.tensor(list(prompt))[None]))
        z=torch.as_tensor(q0)[None].clamp_min(1e-300).log()
        q1=self.base.revise127(h[:,-1],z).softmax(-1)[0].numpy()
        return (st,s,prompt,b''),an,self.law(q0,q1,prompt,b'')
    @torch.no_grad()
    def advance(self,state,anchor,b):
        st,s,prompt,history=state
        st,q0=Chat125.advance(self.base,st,anchor,b)
        h,s=self.base.gru127(self.base.embed127(torch.tensor([[b]])),s)
        z=torch.as_tensor(q0)[None].clamp_min(1e-300).log()
        q1=self.base.revise127(h[:,-1],z).softmax(-1)[0].numpy()
        history=history+bytes([b])
        return (st,s,prompt,history),self.law(q0,q1,prompt,history)

@torch.no_grad()
def cache(model,rows,kind):
    feat=[];dist=[];rep=[];target=[]
    for i in range(0,len(rows),8):
        rr=rows[i:i+8];x,y,p=batch(rr);_,q0,q1=model.distributions(x,p)
        for k,(prompt,t,*_) in enumerate(rr):
            for j,b in enumerate(t):
                f,q,r=model.inputs(q0[k,len(prompt)-1+j],q1[k,len(prompt)-1+j],prompt,t[:j])
                if kind=='negative' and not r[b]:continue
                feat.append(f);dist.append(q);rep.append(r);target.append(b)
    assert feat,kind
    return tuple(torch.from_numpy(np.asarray(x)) for x in (feat,dist,rep,target))

def take(pack,rng,n):
    ix=torch.tensor(rng.integers(len(pack[0]),size=n))
    return tuple(x[ix] for x in pack)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','parent-metrics','data','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(13001);rng=np.random.default_rng(13002)
    ck=torch.load(a.parent,map_location='cpu',weights_only=True);sha=digest(a.parent)
    report=json.loads(a.parent_metrics.read_text())
    assert report['report_stage']=='final' and report['parent_sha256']==ck['parent_sha256']
    base=Chat127().eval().requires_grad_(False);base.load_state_dict(ck['chat127']);base.scale127=1.
    parent=Chat125().eval().requires_grad_(False);parent.scale125=1.
    parent.load_state_dict({n:w for n,w in ck['chat127'].items() if '127' not in n})
    rows,devmanifest=fixtures(a.books);chunks,cal,manifest=corpus(a.books,6000000)
    assert not {r['sha256'] for r in manifest}&{r['sha256'] for r in devmanifest}
    expert=Suffix(chunks);gate=Gate();model=Unified(base,expert,gate)
    train,dev,dmanifest=load_data(a.data);assert dmanifest['sha256']==ck['data_sha256']
    panels={k:recover_pairs(v['final']) for k,v in report['reports'].items()}
    heldout=set().union(*(values(v) for v in panels.values()))
    replay=curriculum125(13011,256,False,heldout,train_words124(train))
    panels['fresh130']=curriculum125(13007,64,True,heldout|values(replay))
    assert not values(replay)&(heldout|values(panels['fresh130']))
    human=sample(train,13021,192)+natural(train,13022,96)
    bad=[]
    for p,y,key,cat in sample(human,13023,48)+cal[:24]:
        src=Mix(parent,expert,.9,8.) if cat=='calibration' else parent
        raw,_=generate(src,p,96);raw=raw.removesuffix(bytes([EOT]))
        if any(repeatmask(raw[:j])[b] for j,b in enumerate(raw)):bad.append((p,raw,key,cat))
    packs={'raw':cache(model,cal,'raw'),'human':cache(model,human,'human'),
           'memory':cache(model,[r for pair in replay for r in pair],'memory'),
           'negative':cache(model,bad,'negative')}
    print('RAW130_DATA '+json.dumps({k:len(v[0]) for k,v in packs.items()}),flush=True)
    opt=torch.optim.AdamW(gate.parameters(),lr=.003,weight_decay=.01)
    trace=[]
    for i in range(a.steps):
        loss=0.;stats={}
        for k,pack in packs.items():
            f,q,r,t=take(pack,rng,256)
            p,w,s=gate(f,q,r);prob=p.gather(-1,t[:,None]).squeeze(-1)
            if k=='negative':term=-torch.log1p(-prob.clamp(max=1-1e-6)).mean();loss=loss+.12*term
            else:
                term=-prob.clamp_min(1e-30).log().mean();loss=loss+term
                if k=='memory':
                    loss=loss+2.*F.kl_div(p.clamp_min(1e-30).log(),q[:,0],reduction='batchmean')
            stats[k]=float(term.detach());stats[k+'_weights']=w.detach().mean(0).tolist()
            stats[k+'_penalty']=float(s.detach().mean())
        opt.zero_grad();assert torch.isfinite(loss);loss.backward();opt.step()
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            stats['step']=i+1;trace.append(stats);print('RAW130_TRACE '+json.dumps(stats),flush=True)
    gate.eval().requires_grad_(False)
    for r in rows[:3]:
        p=r['context'];y=r['target'][:12];x,t,n=batch([(p,y,'','')])
        model.enabled=False;assert torch.equal(model(x,n),parent(x,n));model.enabled=True
        law=model(x,n).double().softmax(-1);st,an,q=model.prefill(p)
        for j,b in enumerate(y):
            np.testing.assert_allclose(q,law[0,len(p)-1+j].numpy(),rtol=3e-4,atol=3e-6)
            assert np.isfinite(q).all() and abs(q.sum()-1)<1e-6
            st,q=model.advance(st,an,b)
    raw={}
    for label,net in [('v126',parent),('v127',base),('static',Mix(parent,expert,.9,8.)),('adaptive',model)]:
        print('RAW130_MODEL '+label,flush=True);raw[label]=run(net,rows)
    general=sample(dev,12623,256);nd=natural(dev,12622,128);gen=sample(dev,12624,24)
    human_results={}
    for label,net in [('v126',parent),('v127',base),('adaptive',model)]:
        s=dict(single=score(net,general),multi=score(net,nd),generation=generations(net,gen))
        summary=dict(label=label,single=s['single']['overall'],multi=s['multi']['overall'],
            eot=sum(r['eot'] for r in s['generation']),repeat=float(np.mean([r['repeated_4gram'] for r in s['generation']])))
        print('RAW130_HUMAN '+json.dumps(summary),flush=True)
        human_results[label]=s
    rel={}
    for name,rr in panels.items():
        b=evaluate(parent,rr);f=evaluate(model,rr);rel[name]=dict(baseline=b,final=f)
        print('RAW130_REPLAY '+json.dumps(dict(panel=name,baseline=b['overall'],final=f['overall'])),flush=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(gate130=gate.state_dict(),optimizer130=opt.state_dict(),parent_sha256=sha,steps=a.steps),a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,raw=raw,human=human_results,relational=rel,
        train_manifest=manifest,dev_manifest=devmanifest,causal_parity=True,exact_rollback=True,promotion=False),indent=2,allow_nan=False))
    print('RAW130_FINAL '+json.dumps(dict(causal_parity=True,exact_rollback=True,steps=a.steps)),flush=True)
if __name__=='__main__':main()
