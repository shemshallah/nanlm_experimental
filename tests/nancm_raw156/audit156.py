"""Raw156 CPU structural pilot: native multiscale signed recurrent field.
No suffix table, dictionary lookup, beam, or probability mixture in native
byte inference. Word head is auxiliary, shares the same concept state.
Associative diagonal recurrence supports parallel training and chunk carry.
Preserve parent checkpoint and all optimizer histories; no promotion.
"""
import argparse,hashlib,json,math,re,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from audit128 import fixtures,run,word_search
from audit129 import corpus
from audit131 import WORD
from audit133 import Lexicon
from audit135 import expanded
from audit137 import bounded_search
from audit153 import fresh
from train126 import score
from train115 import digest

D=128
WIDTH=64

def scan(a,b,initial):
    # Composition (a2,b2) o (a1,b1) = (a2*a1, b2+a2*b1).
    # Hillis-Steele scan, no division by small cumulative decay.
    n=a.shape[1];k=1
    while k<n:
        a,b=torch.cat((a[:,:k],a[:,k:]*a[:,:-k]),1),torch.cat((b[:,:k],b[:,k:]+a[:,k:]*b[:,:-k]),1)
        k*=2
    return b+a*initial[:,None]

class Signed(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.exchange=nn.Linear(d,d,bias=False)
        self.norm=nn.LayerNorm(d)
    def forward(self,x):
        p,n=(x+.5*self.exchange(x.tanh())).chunk(2,-1)
        return self.norm(torch.cat((p.tanh()*torch.sigmoid(p-n),n.tanh()*torch.sigmoid(n-p)),-1))

class Clock(nn.Module):
    def __init__(self,d,periods):
        super().__init__()
        self.write=nn.Linear(d,d)
        self.gate=nn.Linear(d,d)
        rates=torch.tensor(periods).float().repeat_interleave(d//len(periods))
        self.speed=nn.Parameter(torch.log(torch.expm1(1/rates)))
        self.signed=Signed(d)
    def forward(self,x,event,h):
        # Event-gated retention. Identity transition when no write occurs.
        rate=F.softplus(self.speed)[None,None,:]
        a=torch.exp(-rate*event*torch.sigmoid(self.gate(x))*2.)
        v=self.write(x).tanh()
        s=scan(a,(1-a)*v,h)
        return self.signed(s),s[:,-1]

class Native(nn.Module):
    def __init__(self,nwords):
        super().__init__()
        self.emb=nn.Embedding(257,WIDTH)
        self.local=nn.Linear(2*WIDTH,D)
        self.fast=Clock(D,[2.,8.,32.,128.])
        self.word_input=nn.Linear(2*D,D)
        self.word=Clock(D,[1.,4.,16.,64.])
        self.abstract_input=nn.Linear(2*D,D)
        self.abstract=Clock(D,[8.,32.,128.,512.])
        self.combine=nn.Linear(4*D,D)
        self.atoms=nn.Linear(D,64)
        self.basis=nn.Parameter(torch.randn(64,D)*.03)
        self.readnorm=nn.LayerNorm(D)
        self.byte=nn.Linear(D,256)
        self.wordhead=nn.Linear(D,nwords+1)
        letters=torch.zeros(257,dtype=torch.bool)
        letters[list(b'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')]=True
        self.register_buffer('letters',letters)
    def initial(self,x):
        h=self.emb.weight.new_zeros((len(x),D))
        return (torch.full((len(x),1),256,dtype=torch.long,device=x.device),h,h,h)
    def encode(self,x,state=None,remote=True):
        prev,hf,hw,ha=self.initial(x) if state is None else state
        prior=torch.cat((prev,x[:,:-1]),1)
        local=self.local(torch.cat((self.emb(prior),self.emb(x)),-1)).tanh()
        boundary=(self.letters[prior]&~self.letters[x])[...,None].to(local.dtype)
        fast,hf=self.fast(local,torch.ones_like(boundary),hf)
        w,hw=self.word(self.word_input(torch.cat((local,fast),-1)).tanh(),boundary,hw)
        a,ha=self.abstract(self.abstract_input(torch.cat((fast,w),-1)).tanh(),boundary,ha)
        if not remote:a=torch.zeros_like(a)
        z=self.combine(torch.cat((local,fast,w,a),-1))
        # Learned abstract signed coordinates, shared by both linguistic heads.
        u=self.atoms(z).tanh()
        z=self.readnorm(z+u@self.basis)
        return z,(x[:,-1:],hf,hw,ha)
    def forward(self,x,plen=None):
        z,_=self.encode(x)
        return self.byte(z)
    @torch.no_grad()
    def prefill(self,prompt):
        x=torch.tensor(list(prompt),device=self.emb.weight.device)[None]
        z,st=self.encode(x)
        return st,None,self.byte(z[:,-1]).double().softmax(-1)[0].cpu().numpy()
    @torch.no_grad()
    def advance(self,state,anchor,b):
        x=torch.tensor([[b]],device=self.emb.weight.device)
        z,st=self.encode(x,state)
        return st,self.byte(z[:,-1]).double().softmax(-1)[0].cpu().numpy()

def preflight(net):
    x=torch.randint(0,256,(3,97));z,st=net.encode(x)
    parts=[];s=None
    for v in x.split(13,dim=1):
        y,s=net.encode(v,s);parts.append(y)
    torch.testing.assert_close(z,torch.cat(parts,1),rtol=2e-4,atol=3e-5)
    for u,v in zip(st,s):torch.testing.assert_close(u,v,rtol=2e-4,atol=3e-5)
    changed=x.clone();changed[:,51:]=torch.randint(0,256,changed[:,51:].shape)
    zz,_=net.encode(changed)
    torch.testing.assert_close(z[:,:51],zz[:,:51],rtol=2e-4,atol=3e-5)
    h=b'The river flowed through the ';s,a,q=net.prefill(h)
    for byte in b'valley.':
        np.testing.assert_allclose(q,net(torch.tensor([list(h)]))[0,-1].double().softmax(-1).detach().numpy(),rtol=3e-4,atol=3e-6)
        s,q=net.advance(s,a,byte);h+=bytes([byte])
    print('RAW156_PREFLIGHT '+json.dumps(dict(chunk_parity=True,causality=True,rollout=True)),flush=True)

def sample(chunks,lex,rng,n,length):
    raw=[];labels=[]
    for _ in range(n):
        c=chunks[int(rng.integers(len(chunks)))];at=int(rng.integers(0,len(c)-length-1))
        r=c[at:at+length+1];raw.append(np.frombuffer(r,dtype=np.uint8).copy())
        y=np.full(length,-100,np.int64)
        for m in WORD.finditer(r):
            if m.start()>0 and m.end()<len(r):y[m.start()-1]=lex.ids.get(m.group(),0)
        labels.append(y)
    x=torch.tensor(np.stack(raw),dtype=torch.long)
    return x[:,:-1],x[:,1:],torch.tensor(np.stack(labels))

@torch.no_grad()
def word_panel(net,lex,rows):
    n=one=five=known=0;loss=0.
    for i in range(0,len(rows),8):
        rr=rows[i:i+8];x=torch.tensor([list(r['context']+r['target'][:-1]) for r in rr])
        z,_=net.encode(x)
        a=[];gold=[]
        for j,r in enumerate(rr):
            raw=r['context']+r['target'];h=len(r['context'])
            for m in WORD.finditer(raw):
                if m.start()<h or m.end()>=len(raw):continue
                a.append(z[j,m.start()-1]);gold.append(lex.ids.get(m.group(),0))
        if not a:continue
        p=net.wordhead(torch.stack(a));y=torch.tensor(gold)
        rank=p[:,1:].topk(5).indices+1
        n+=len(y);known+=int((y!=0).sum());one+=int((rank[:,0]==y).sum());five+=int((rank==y[:,None]).any(-1).sum())
        loss+=float(F.cross_entropy(p,y,reduction='sum'))
    return dict(n=n,known=known,top1=one,top5=five,ce=loss/n)

@torch.no_grad()
def long_control(net,root,dm):
    names={r['book']:r for r in dm};raws=[];keys=[]
    for f in sorted(root.rglob('*.txt')):
        if f.stem not in names:continue
        rec=names.pop(f.stem);raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==rec['sha256']
        raw=re.sub(rb'\s+',b' ',raw)
        if len(raw)<1153:continue
        rng=np.random.default_rng(int(rec['sha256'][16:24],16)^15601)
        at=int(rng.integers(1024,len(raw)-128))
        raws.append(raw[at-1024:at+128]);keys.append(f.stem)
    assert not names and len(raws)>30
    x=torch.tensor([list(r) for r in raws]);wrong=x.clone()
    wrong[:,:768]=x.roll(1,0)[:,:768]
    def calc(a,remote):
        loss=0.;n=0
        for b in a.split(8):
            z,_=net.encode(b[:,:-1],remote=remote)
            p=net.byte(z[:,1023:]);y=b[:,1024:]
            loss+=float(F.cross_entropy(p.flatten(0,1),y.flatten(),reduction='sum'))/math.log(2)
            n+=y.numel()
        return loss/n
    return dict(books=len(keys),correct=calc(x,True),unrelated_prefix=calc(wrong,True),abstract_disabled=calc(x,False))

@torch.no_grad()
def audit(net,rows):
    records=[]
    for r in rows:
        h=r['context'];w=r['word'];seed=word_search(net,h)
        f=bounded_search(net,h,budget=1024,seed=seed)
        rank=f['words']
        records.append(dict(book=r['book'],certified=bool(f['certified']),top1=bool(f['certified'] and rank and rank[0]==w),top5=bool(f['certified'] and w in rank)))
    return dict(n=len(records),**{k:sum(v[k] for v in records) for k in ('certified','top1','top5')})

@torch.no_grad()
def stochastic(net,rows):
    out=[];rng=np.random.default_rng(15603)
    for r in rows[:8]:
        s,a,q=net.prefill(r['context']);raw=bytearray()
        for _ in range(128):
            b=int(rng.choice(256,p=q/q.sum()));raw.append(b);s,q=net.advance(s,a,b)
        out.append(dict(book=r['book'],text=bytes(raw).decode(errors='replace')))
    return out

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(15600);rng=np.random.default_rng(15601)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw154'
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);net=Native(len(lex.words));preflight(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
    before=score(net,[(r['context'],r['target'],r['book'],'dev') for r in rows])['overall']
    print('RAW156_INITIAL '+json.dumps(dict(params=sum(p.numel() for p in net.parameters()),metrics=before)),flush=True)
    source=[c for c in more if len(c)>1025];assert source
    trace=[];tokens=0;t0=time.perf_counter()
    first=torch.tensor([256]+[w[0] for w in lex.words])
    for i in range(a.steps):
        length=256 if i%4 else 768
        x,y,w=sample(source,lex,rng,16,length);z,_=net.encode(x)
        bp=net.byte(z);mask=w>=0;wp=net.wordhead(z[mask]);gold=w[mask]
        bc=F.cross_entropy(bp.flatten(0,1),y.flatten())
        wc=F.cross_entropy(wp,gold)
        # Both heads share latent states; match first-byte marginals on
        # known words without using the target spelling at inference.
        known=gold!=0
        probs=wp.softmax(-1)[:,1:];marg=wp.new_zeros((len(wp),256)).scatter_add(1,first[1:].expand(len(wp),-1),probs)
        firstloss=-marg[known,y[mask][known]].clamp_min(1e-30).log().mean() if known.any() else wc*0
        loss=bc+.35*wc+.08*firstloss
        opt.zero_grad();assert torch.isfinite(loss);loss.backward()
        if i==0:
            for name,p in net.named_parameters():assert p.grad is not None and torch.isfinite(p.grad).all(),name
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
        tokens+=y.numel()
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            rec=dict(step=i+1,byte_ce=float(bc.detach()),word_ce=float(wc.detach()),tokens=tokens,bytes_per_second=tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW156_TRACE '+json.dumps(rec),flush=True)
    net.eval().requires_grad_(False);preflight(net)
    result=run(net,rows);freshrows=fresh(a.books,dm,rows)
    field=word_panel(net,lex,freshrows);long=long_control(net,a.books,dm)
    print('RAW156_FIELD '+json.dumps(field),flush=True);print('RAW156_LONG '+json.dumps(long),flush=True)
    certified=audit(net,rows);print('RAW156_CERT '+json.dumps(certified),flush=True)
    samples=stochastic(net,rows)
    for v in samples:print('RAW156_SAMPLE '+json.dumps(v),flush=True)
    assert digest(a.parent)==sha
    payload=dict(ck,architecture='Raw156Candidate',parent_sha256=sha,promotion=False,
        native156=dict(state=net.state_dict(),optimizer=opt.state_dict(),steps=a.steps,words=lex.words,inputs=lex.inputs))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,initial=before,trace=trace,results=result,field=field,long=long,
        certified=certified,samples=samples,train_manifest=tm,expanded_manifest=em,dev_manifest=dm,
        causal=True,chunk_parity=True,promotion=False),indent=2,allow_nan=False))
    print('RAW156_FINAL '+json.dumps(dict(steps=a.steps,tokens=tokens,promotion=False)),flush=True)
if __name__=='__main__':main()
