"""Raw157: native associative memory and local causal geometry.
Continue Raw156 with restored AdamW, exact zero-init inheritance, two
new residual fields feeding the SAME byte and word heads. No lookup,
external word search or probability mixture in the native inference law.
"""
import argparse,json,math,time,hashlib,re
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
from audit156 import Native,D,WIDTH,scan,Signed,sample,word_panel,audit,stochastic
from train126 import score
from train115 import digest

K=16
V=32
LOCAL=8

class Associative(Native):
    def __init__(self,nwords):
        super().__init__(nwords)
        self.local157=nn.Conv1d(WIDTH,D,LOCAL)
        self.norm157=nn.LayerNorm(D)
        self.key157=nn.Linear(D,K)
        self.query157=nn.Linear(D,K)
        self.value157=nn.Linear(D,V)
        self.write157=nn.Linear(D,1)
        self.decay157=nn.Parameter(torch.linspace(-5.,-2.,K))
        self.read157=nn.Linear(V,D)
        self.signed157=Signed(D)
        self.gate157=nn.Linear(2*D,D)
        self.out157=nn.Linear(D,D,bias=False)
        nn.init.zeros_(self.out157.weight)
        self.memory157=True
        self.enabled157=True
    def encode(self,x,state=None,remote=True):
        if state is None:
            old=None
            hist=torch.full((len(x),LOCAL-1),256,dtype=torch.long,device=x.device)
            mem=self.emb.weight.new_zeros((len(x),K*V))
        else:
            old,hist,mem=state[:4],state[4],state[5]
        z,old=super().encode(x,old,remote=remote)
        tokens=torch.cat((hist,x),1)
        local=self.local157(self.emb(tokens).transpose(1,2)).transpose(1,2)
        v=self.norm157(z+local.tanh())
        prior=tokens[:,LOCAL-2:-1]
        event=(self.letters[prior]&~self.letters[x])[...,None].to(v.dtype)
        k=F.normalize(self.key157(v),dim=-1,eps=1e-6)
        q=F.normalize(self.query157(v),dim=-1,eps=1e-6)
        value=self.value157(v).tanh()
        # Signed low-rank outer-product updates, with independent retention
        # per key coordinate. Carry is fixed size and associative.
        a=torch.exp(-F.softplus(self.decay157)[None,None,:]*event)
        outer=k[...,None]*value[...,None,:]
        b=.1*self.write157(v).sigmoid()[...,None]*event[...,None]*outer
        aa=a[...,None].expand(-1,-1,-1,V).reshape(len(x),x.shape[1],K*V)
        m=scan(aa,b.flatten(-2),mem)
        read=torch.einsum('btk,btkv->btv',q,m.reshape(len(x),x.shape[1],K,V))
        if not self.memory157:read=torch.zeros_like(read)
        r=self.signed157(v+self.read157(read))
        g=self.gate157(torch.cat((z,r),-1)).sigmoid()
        if self.enabled157:z=z+self.out157(r*g)
        return z,(*old,tokens[:,-(LOCAL-1):],m[:,-1])

def parity(net):
    x=torch.randint(0,256,(3,97));z,s=net.encode(x);parts=[];st=None
    for c in x.split(13,dim=1):
        p,st=net.encode(c,st);parts.append(p)
    torch.testing.assert_close(z,torch.cat(parts,1),rtol=3e-4,atol=5e-5)
    for a,b in zip(s,st):torch.testing.assert_close(a,b,rtol=3e-4,atol=5e-5)
    other=x.clone();other[:,51:]=torch.randint(0,256,other[:,51:].shape)
    p,_=net.encode(other)
    torch.testing.assert_close(z[:,:51],p[:,:51],rtol=3e-4,atol=5e-5)
    h=b'The river flowed through the ';st,an,q=net.prefill(h)
    for b in b'valley.':
        v=net(torch.tensor([list(h)]))[0,-1].double().softmax(-1).detach().numpy()
        np.testing.assert_allclose(q,v,rtol=3e-4,atol=4e-6)
        st,q=net.advance(st,an,b);h+=bytes([b])
    print('RAW157_PARITY '+json.dumps(dict(chunk=True,causal=True,rollout=True)),flush=True)

@torch.no_grad()
def controls(net,root,dm):
    names={v['book']:v for v in dm};raw=[]
    for f in sorted(root.rglob('*.txt')):
        if f.stem not in names:continue
        r=names.pop(f.stem);s=f.read_bytes();assert hashlib.sha256(s).hexdigest()==r['sha256']
        s=re.sub(rb'\s+',b' ',s)
        if len(s)<1153:continue
        rng=np.random.default_rng(int(r['sha256'][16:24],16)^15601)
        at=int(rng.integers(1024,len(s)-128));raw.append(s[at-1024:at+128])
    assert not names and len(raw)>30
    x=torch.tensor([list(v) for v in raw])
    wrong=x.clone();wrong[:,:768]=x.roll(1,0)[:,:768]
    def calc(a,remote=True,memory=True):
        net.memory157=memory;loss=0.;n=0
        for b in a.split(4):
            z,_=net.encode(b[:,:-1],remote=remote)
            p=net.byte(z[:,1023:]);y=b[:,1024:]
            loss+=float(F.cross_entropy(p.flatten(0,1),y.flatten(),reduction='sum'))/math.log(2)
            n+=y.numel()
        net.memory157=True
        return loss/n
    return dict(books=len(raw),correct=calc(x),unrelated_prefix=calc(wrong),
        memory_disabled=calc(x,memory=False),abstract_disabled=calc(x,remote=False),
        both_disabled=calc(x,remote=False,memory=False))

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=4096);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(15700);rng=np.random.default_rng(15701)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw156Candidate'
    native=ck['native156'];rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==native['words'] and lex.inputs==native['inputs']
    parent=Native(len(lex.words)).eval().requires_grad_(False);parent.load_state_dict(native['state'])
    net=Associative(len(lex.words));load=net.load_state_dict(native['state'],strict=False)
    assert not load.unexpected_keys and all('157' in k for k in load.missing_keys)
    x=torch.randint(0,256,(4,128))
    with torch.no_grad():assert torch.equal(net(x),parent(x))
    parity(net)
    inherited=[p for n,p in net.named_parameters() if '157' not in n]
    new=[p for n,p in net.named_parameters() if '157' in n]
    opt=torch.optim.AdamW(inherited,lr=.0015,weight_decay=.01);opt.load_state_dict(native['optimizer'])
    assert all(int(opt.state[p]['step'])==native['steps'] for p in inherited)
    opt.param_groups[0]['lr']=.001
    opt.add_param_group(dict(params=new,lr=.0015,weight_decay=.01))
    # Long windows expose the new memory to real document-local repetitions.
    source=[c for c in more if len(c)>1025];assert source
    trace=[];tokens=0;t0=time.perf_counter()
    first=torch.tensor([256]+[w[0] for w in lex.words])
    probe=cal[:12]
    for i in range(a.steps):
        length=256 if i%4 else 1024
        x,y,w=sample(source,lex,rng,12,length)
        z,_=net.encode(x);bp=net.byte(z);mask=w>=0;wp=net.wordhead(z[mask]);gold=w[mask]
        bc=F.cross_entropy(bp.flatten(0,1),y.flatten());wc=F.cross_entropy(wp,gold)
        known=gold!=0
        probs=wp.softmax(-1)[:,1:]
        marg=wp.new_zeros((len(wp),256)).scatter_add(1,first[1:].expand(len(wp),-1),probs)
        firstloss=-marg[known,y[mask][known]].clamp_min(1e-30).log().mean() if known.any() else wc*0
        # Direct word discrimination, with a moderate margin term. No
        # target-dependent selection or changes to inference probabilities.
        competitor=wp[:,1:].masked_fill(F.one_hot(gold,wp.shape[-1]).bool()[:,1:],-1e9).amax(-1)
        rank=F.softplus(competitor[known]-wp.gather(1,gold[:,None]).squeeze(1)[known]).mean() if known.any() else wc*0
        loss=bc+.35*wc+.08*firstloss+.05*rank
        opt.zero_grad();assert torch.isfinite(loss);loss.backward()
        if i==0:assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step();tokens+=y.numel()
        if i==0 or (i+1)%512==0 or i+1==a.steps:
            with torch.no_grad():calmetric=score(net,probe)['overall']
            rec=dict(step=i+1,byte_ce=float(bc.detach()),word_ce=float(wc.detach()),rank=float(rank.detach()),
                tokens=tokens,bytes_per_second=tokens/(time.perf_counter()-t0),cal=calmetric)
            trace.append(rec);print('RAW157_TRACE '+json.dumps(rec),flush=True)
    actual=[]
    for group in opt.param_groups:
        steps={int(opt.state[p]['step']) for p in group['params']};assert len(steps)==1;actual.append(steps.pop())
    assert actual==[native['steps']+a.steps,a.steps]
    net.eval().requires_grad_(False);parity(net)
    result=run(net,rows);freshrows=fresh(a.books,dm,rows)
    field=word_panel(net,lex,freshrows);long=controls(net,a.books,dm)
    print('RAW157_FIELD '+json.dumps(field),flush=True);print('RAW157_LONG '+json.dumps(long),flush=True)
    certified=dict(fixed=audit(net,rows),fresh=audit(net,freshrows))
    print('RAW157_CERT '+json.dumps(certified),flush=True)
    samples=stochastic(net,rows)
    for v in samples:print('RAW157_SAMPLE '+json.dumps(v),flush=True)
    assert digest(a.parent)==sha
    payload=dict(ck,architecture='Raw157Candidate',parent_sha256=sha,promotion=False,
        native157=dict(state=net.state_dict(),optimizer=opt.state_dict(),optimizer_steps=actual,
            words=lex.words,inputs=lex.inputs))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,results=result,field=field,long=long,
        certified=certified,samples=samples,optimizer_steps=actual,train_manifest=tm,expanded_manifest=em,dev_manifest=dm,
        causal=True,chunk_parity=True,initial_rollback=True,promotion=False),indent=2,allow_nan=False))
    print('RAW157_FINAL '+json.dumps(dict(steps=a.steps,tokens=tokens,optimizer_steps=actual,
        params=sum(p.numel() for p in net.parameters()),promotion=False)),flush=True)
if __name__=='__main__':main()
