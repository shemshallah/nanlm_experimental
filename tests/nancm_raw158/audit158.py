"""Raw158: predictive lagged association + native word-event gradients.

Recover Raw157, retain both AdamW groups. New memory binds the previous
boundary's key to the current completed word representation. The byte
decoder itself learns to prefer the true complete word over hard negatives.
All deployment probabilities remain the native 256-way softmax.
"""
import argparse,json,math,time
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
from audit156 import D,scan,Signed,sample,word_panel,audit,stochastic
from audit157 import Associative,parity,controls
from train126 import score
from train115 import digest

K=16
V=32

class Predictive(Associative):
    def __init__(self,nwords):
        super().__init__(nwords)
        self.key158=nn.Linear(D,K)
        self.query158=nn.Linear(D,K)
        self.value158=nn.Linear(D,V)
        self.write158=nn.Linear(D,1)
        self.decay158=nn.Parameter(torch.linspace(-6.,-2.,K))
        self.read158=nn.Linear(V,D)
        self.signed158=Signed(D)
        self.gate158=nn.Linear(2*D,D)
        self.out158=nn.Linear(D,D,bias=False)
        nn.init.zeros_(self.out158.weight)
        self.enabled158=True
        self.memory158=True
    def encode(self,x,state=None,remote=True):
        if state is None:
            old=None
            prev=torch.full((len(x),1),256,dtype=torch.long,device=x.device)
            last=self.emb.weight.new_zeros((len(x),K))
            mem=self.emb.weight.new_zeros((len(x),K*V))
        else:
            old,prev,last,mem=state[:6],state[0],state[6],state[7]
        z,old=super().encode(x,old,remote)
        prior=torch.cat((prev,x[:,:-1]),1)
        event=self.letters[prior]&~self.letters[x]
        keys=F.normalize(self.key158(z),dim=-1,eps=1e-6)
        queries=F.normalize(self.query158(z),dim=-1,eps=1e-6)
        indices=torch.arange(1,x.shape[1]+1,device=x.device)[None].expand_as(x)
        seen=torch.where(event,indices,0).cummax(1).values
        previous=torch.cat((torch.zeros_like(seen[:,:1]),seen[:,:-1]),1)
        allkeys=torch.cat((last[:,None],keys),1)
        pk=allkeys.gather(1,previous[...,None].expand(-1,-1,K))
        last=allkeys.gather(1,seen[:,-1:,None].expand(-1,-1,K))[:,0]
        v=self.value158(z).tanh()
        e=event[...,None].to(z.dtype)
        a=torch.exp(-F.softplus(self.decay158)[None,None,:]*e)
        b=.1*self.write158(z).sigmoid()[...,None]*e[...,None]*(pk[...,None]*v[...,None,:])
        aa=a[...,None].expand(-1,-1,-1,V).reshape(len(x),x.shape[1],K*V)
        m=scan(aa,b.flatten(-2),mem)
        read=torch.einsum('btk,btkv->btv',queries,m.reshape(len(x),x.shape[1],K,V))
        if not self.memory158:read=torch.zeros_like(read)
        r=self.signed158(self.read158(read))
        g=self.gate158(torch.cat((z,r),-1)).sigmoid()
        if self.enabled158:z=z+self.out158(r*g)
        return z,(*old,last,m[:,-1])

def word_batch(source,rng,n=8,context=256):
    histories=[];gold=[]
    for _ in range(n):
        for _attempt in range(50):
            c=source[int(rng.integers(len(source)))]
            at=int(rng.integers(context,len(c)-256))
            raw=c[at:at+256]
            m=next((m for m in WORD.finditer(raw) if m.start()>0 and 1<=len(m.group())<=20 and m.end()<len(raw)),None)
            if m is not None:break
        else:raise RuntimeError('No complete word')
        off=at+m.start()
        histories.append(np.frombuffer(c[off-context:off],np.uint8).copy());gold.append(m.group())
    return torch.tensor(np.stack(histories),dtype=torch.long),gold

def event_scores(net,logits,states,words):
    # Each candidate starts from an identical carried causal prefix state.
    # P(word)=product of next-byte masses times total nonletter termination.
    lengths=torch.tensor([len(w) for w in words],device=logits.device)
    width=int(lengths.max())
    x=torch.zeros((len(words),width),dtype=torch.long,device=logits.device)
    for i,w in enumerate(words):x[i,:len(w)]=torch.tensor(list(w),device=x.device)
    z,_=net.encode(x,states)
    following=net.byte(z).log_softmax(-1)
    predictions=torch.cat((logits.log_softmax(-1)[:,None],following[:,:-1]),1)
    values=predictions.gather(-1,x[...,None]).squeeze(-1)
    mask=torch.arange(width,device=x.device)[None]<lengths[:,None]
    end=following[torch.arange(len(words),device=x.device),lengths-1]
    delimiters=torch.as_tensor(DELIMS,device=x.device)
    return (values*mask).sum(-1)+torch.logsumexp(end[:,delimiters],-1)

def rank_loss(net,source,lex,rng):
    h,gold=word_batch(source,rng)
    z,st=net.encode(h)
    logits=net.byte(z[:,-1])
    top=net.wordhead(z[:,-1]).detach()[:,1:].topk(3).indices
    choices=[]
    for row,w in zip(top.tolist(),gold):
        negatives=[lex.words[i] for i in row if lex.words[i]!=w][:2]
        assert len(negatives)==2
        choices.extend([w,*negatives])
    state=tuple(s.repeat_interleave(3,0) for s in st)
    scores=event_scores(net,logits.repeat_interleave(3,0),state,choices).reshape(-1,3)
    # Length is not normalized: these are actual normalized word-event masses.
    true=scores[:,0];wrong=scores[:,1:].amax(-1)
    return -true.mean(),F.softplus(wrong-true).mean()

@torch.no_grad()
def event_check(net,source,lex,rng):
    h,words=word_batch(source,rng,3)
    z,st=net.encode(h)
    actual=event_scores(net,net.byte(z[:,-1]),st,words)
    from audit137 import target_mass
    for i,w in enumerate(words):
        exact=target_mass(net,bytes(h[i].tolist()),w)
        np.testing.assert_allclose(float(actual[i]),math.log(max(exact,1e-300)),rtol=2e-5,atol=5e-5)
    print('RAW158_EVENT_PARITY '+json.dumps(dict(events=len(words),native_word_event=True)),flush=True)

def remote_loss(net,source,rng):
    x,y,_=sample(source,NoneLex(),rng,4,1024)
    # Compare only the new associative state from an unrelated document
    # while preserving the complete inherited local and recurrent state.
    _,st=net.encode(x[:,:768])
    wrong=(*st[:7],st[7].roll(1,0))
    good,_=net.encode(x[:,768:],st)
    bad,_=net.encode(x[:,768:],wrong)
    target=y[:,-128:]
    def nll(z):
        p=net.byte(z[:,-128:])
        return F.cross_entropy(p.transpose(1,2),target,reduction='none').mean(-1)
    a,b=nll(good),nll(bad)
    # Contrast with detached wrong state score to avoid rewarding damage.
    return a.mean(),F.relu(.025+a-b.detach()).mean()

class NoneLex:
    ids={}

@torch.no_grad()
def predictive_control(net,root,dm):
    import hashlib,re
    names={v['book']:v for v in dm};seq=[]
    for f in sorted(root.rglob('*.txt')):
        if f.stem not in names:continue
        r=names.pop(f.stem);raw=f.read_bytes();assert hashlib.sha256(raw).hexdigest()==r['sha256']
        raw=re.sub(rb'\s+',b' ',raw)
        if len(raw)<1153:continue
        rng=np.random.default_rng(int(r['sha256'][16:24],16)^15601)
        at=int(rng.integers(1024,len(raw)-128));seq.append(raw[at-1024:at+128])
    assert not names and len(seq)>30
    x=torch.tensor([list(v) for v in seq]);out=np.zeros(3);n=0
    for block in x.split(4):
        if len(block)<2:continue
        _,st=net.encode(block[:,:768])
        altered=(*st[:7],st[7].roll(1,0))
        for j,s in enumerate((st,altered,(*st[:7],torch.zeros_like(st[7])))):
            z,_=net.encode(block[:,768:-1],s)
            p=net.byte(z[:,255:]);y=block[:,1024:]
            out[j]+=float(F.cross_entropy(p.flatten(0,1),y.flatten(),reduction='sum'))/math.log(2)
        n+=y.numel()
    return dict(bytes=n,correct=float(out[0]/n),swapped=float(out[1]/n),zero_initial_memory=float(out[2]/n))

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=2048);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(15800);rng=np.random.default_rng(15801)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw157Candidate'
    nc=ck['native157'];rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    old=Associative(len(lex.words)).eval().requires_grad_(False);old.load_state_dict(nc['state'])
    net=Predictive(len(lex.words));load=net.load_state_dict(nc['state'],strict=False)
    assert not load.unexpected_keys and all('158' in k for k in load.missing_keys)
    x=torch.randint(0,256,(3,128))
    with torch.no_grad():assert torch.equal(net(x),old(x))
    parity(net)
    groups=[[p for k,p in net.named_parameters() if '157' not in k and '158' not in k],
        [p for k,p in net.named_parameters() if '157' in k],
        [p for k,p in net.named_parameters() if '158' in k]]
    opt=torch.optim.AdamW(groups[0],lr=.001)
    opt.add_param_group(dict(params=groups[1],lr=.0015))
    opt.load_state_dict(nc['optimizer'])
    for group,step in zip(opt.param_groups,nc['optimizer_steps']):
        assert all(int(opt.state[p]['step'])==step for p in group['params'])
        group['lr']=.0008
    opt.add_param_group(dict(params=groups[2],lr=.001,weight_decay=.01))
    source=[c for c in more if len(c)>1281]
    event_check(net,source,lex,rng)
    trace=[];tokens=0;t0=time.perf_counter()
    for i in range(a.steps):
        length=256 if i%4 else 1024
        x,y,w=sample(source,lex,rng,12,length)
        z,_=net.encode(x);bp=net.byte(z);mask=w>=0;wp=net.wordhead(z[mask]);gold=w[mask]
        bc=F.cross_entropy(bp.flatten(0,1),y.flatten());wc=F.cross_entropy(wp,gold)
        loss=bc+.35*wc;ev=rank=contrast=0.
        if i%8==0:
            ev,rank=rank_loss(net,source,lex,rng);loss=loss+.025*ev+.1*rank
        elif i%8==4:
            remote,contrast=remote_loss(net,source,rng);loss=loss+.1*remote+.25*contrast
        opt.zero_grad();assert torch.isfinite(loss);loss.backward()
        if i==0:assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step();tokens+=y.numel()
        if i==0 or (i+1)%256==0 or i+1==a.steps:
            with torch.no_grad():cm=score(net,cal[:12])['overall']
            rec=dict(step=i+1,byte_ce=float(bc.detach()),word_ce=float(wc.detach()),tokens=tokens,
                bytes_per_second=tokens/(time.perf_counter()-t0),cal=cm)
            trace.append(rec);print('RAW158_TRACE '+json.dumps(rec),flush=True)
    steps=[]
    for group in opt.param_groups:
        s={int(opt.state[p]['step']) for p in group['params']};assert len(s)==1;steps.append(s.pop())
    assert steps==[v+a.steps for v in nc['optimizer_steps']]+[a.steps]
    net.eval().requires_grad_(False);parity(net);event_check(net,source,lex,rng)
    result=run(net,rows);fr=fresh(a.books,dm,rows)
    field=word_panel(net,lex,fr);long=controls(net,a.books,dm);pred=predictive_control(net,a.books,dm)
    print('RAW158_FIELD '+json.dumps(field),flush=True)
    print('RAW158_LONG '+json.dumps(long),flush=True)
    print('RAW158_PREDICTIVE '+json.dumps(pred),flush=True)
    cert=dict(fixed=audit(net,rows),fresh=audit(net,fr))
    print('RAW158_CERT '+json.dumps(cert),flush=True)
    samples=stochastic(net,rows)
    for v in samples:print('RAW158_SAMPLE '+json.dumps(v),flush=True)
    assert digest(a.parent)==sha
    payload=dict(ck,architecture='Raw158Candidate',parent_sha256=sha,promotion=False,
        native158=dict(state=net.state_dict(),optimizer=opt.state_dict(),optimizer_steps=steps,words=lex.words,inputs=lex.inputs))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,results=result,field=field,long=long,predictive=pred,
        certified=cert,samples=samples,optimizer_steps=steps,train_manifest=tm,expanded_manifest=em,dev_manifest=dm,
        causal=True,chunk_parity=True,initial_rollback=True,promotion=False),indent=2,allow_nan=False))
    print('RAW158_FINAL '+json.dumps(dict(steps=a.steps,tokens=tokens,optimizer_steps=steps,promotion=False)),flush=True)
if __name__=='__main__':main()
