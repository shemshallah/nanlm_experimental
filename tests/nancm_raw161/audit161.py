"""Raw161: explicitly supervised, bounded signed associative event memory.
Raw158 frozen; Raw160 remains a reference, not a promoted ancestor.
Native causal inference, no dictionary or corpus lookup. The ring stores
learned key/value vectors at completed word events, and retrieves by a
signed learned address. Train on naturally repeated corpus continuations,
with address supervision separate from value/readout supervision.
"""
import argparse,hashlib,json,math,re,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from audit128 import fixtures,run
from audit129 import corpus
from audit131 import WORD
from audit133 import Lexicon
from audit135 import expanded
from audit153 import fresh
from audit156 import D,Signed,sample,word_panel,audit,stochastic
from audit157 import parity
from audit158 import Predictive,event_check
from train126 import score
from train115 import digest

N=48
K=32
V=64

class Ring(Predictive):
    def __init__(self,nwords):
        super().__init__(nwords)
        self.key161=nn.Sequential(nn.Linear(D,D),nn.GELU(),nn.Linear(D,K))
        self.value161=nn.Linear(D,V)
        self.read161=nn.Linear(V,D,bias=False)
        self.signed161=Signed(D)
        self.gate161=nn.Linear(2*D,D)
        self.out161=nn.Linear(D,D,bias=False)
        self.null161=nn.Parameter(torch.tensor(0.))
        self.temp161=nn.Parameter(torch.tensor(2.5))
        nn.init.zeros_(self.out161.weight)
        self.enabled161=True
        self.mode161='correct'
    def features(self,x,state=None,remote=True):
        B,T=x.shape
        old=None if state is None else state[:8]
        if state is None:
            prev=torch.full((B,1),256,dtype=torch.long,device=x.device)
            hold=self.emb.weight.new_zeros(B,K)
            hv=torch.zeros(B,dtype=torch.bool,device=x.device)
            bk=self.emb.weight.new_zeros(B,N,K)
            bv=self.emb.weight.new_zeros(B,N,V)
            bm=torch.zeros(B,N,dtype=torch.bool,device=x.device)
        else:
            prev=state[0];hold,hv,bk,bv,bm=state[8:]
        z,old=super().encode(x,old,remote)
        non=~self.letters[x]
        prior=torch.cat((prev,x[:,:-1]),1)
        event=self.letters[prior]&non
        ix=torch.arange(1,T+1,device=x.device)[None].expand(B,T)
        address=F.normalize(self.key161(z),dim=-1,eps=1e-6)
        boundary=torch.where(non,ix,0).cummax(1).values
        before=torch.cat((torch.zeros_like(boundary[:,:1]),boundary[:,:-1]),1)
        allkeys=torch.cat((hold[:,None],address),1)
        q=allkeys.gather(1,boundary[...,None].expand(B,T,K))
        written=allkeys.gather(1,before[...,None].expand(B,T,K))
        qvalid=(boundary>0)|hv[:,None]
        wvalid=(before>0)|hv[:,None]
        # Compact event writes without target bytes or a Python time loop.
        ordered=torch.where(event,ix-1,T).sort(1).values
        safe=ordered.clamp_max(T-1)
        nk=written.gather(1,safe[...,None].expand(B,T,K))
        nv=self.value161(z).tanh().gather(1,safe[...,None].expand(B,T,V))
        nm=(ordered<T)&wvalid.gather(1,safe)
        keys=torch.cat((bk,nk),1);values=torch.cat((bv,nv),1);valid=torch.cat((bm,nm),1)
        count=event.long().cumsum(1)
        slots=count[...,None]+torch.arange(N,device=x.device)[None,None]
        batch=torch.arange(B,device=x.device)[:,None,None]
        ak=keys[batch,slots];av=values[batch,slots];am=valid[batch,slots]
        if self.mode161=='wrong':q=q.roll(1,0)
        logits=torch.einsum('btk,btnk->btn',q,ak)*self.temp161.exp().clamp(1.,50.)
        logits=logits.masked_fill(~(am&qvalid[...,None]),-1e9)
        logp=torch.cat((logits,self.null161.expand(B,T,1)),2).log_softmax(-1)
        weight=logp[...,:N].exp()
        if self.mode161=='zero':weight=torch.zeros_like(weight)
        read=torch.einsum('btn,btnv->btv',weight,av)
        r=self.signed161(self.read161(read))
        g=self.gate161(torch.cat((z,r),-1)).sigmoid()
        out=z+self.out161(g*r) if self.enabled161 else z
        last=slots[:,-1];bi=torch.arange(B,device=x.device)[:,None]
        st=(*old,allkeys.gather(1,boundary[:,-1:,None].expand(B,1,K))[:,0],
            qvalid[:,-1],keys[bi,last],values[bi,last],valid[bi,last])
        return out,st,r,logp
    def encode(self,x,state=None,remote=True):
        z,st,_,_=self.features(x,state,remote)
        return z,st

def labels(x,y,lex):
    """Positive locations: exact preceding two words AND actual continuation.
    All writes are completed past words. Gold labels only affect training.
    Mask the first two context words and first incomplete boundary.
    """
    B,T=x.shape
    positive=torch.zeros(B,T,N,dtype=torch.bool)
    target=torch.full((B,T),-100,dtype=torch.long)
    for b in range(B):
        raw=bytes(x[b].tolist()+[int(y[b,-1])])
        seq=list(WORD.finditer(raw))
        words=[m.group() for m in seq]
        lower=[w.lower() for w in words]
        for j in range(2,len(seq)):
            m=seq[j];pos=m.start()-1
            if not 0<=pos<T or m.end()>=len(raw):continue
            ident=lex.ids.get(words[j],0)
            if not ident:continue
            for k in range(max(2,j-N),j):
                if words[k]==words[j] and lower[k-2:k]==lower[j-2:j]:
                    # j preceding word completions have occurred by pos.
                    positive[b,pos,N-j+k]=True
            if positive[b,pos].any():target[b,pos]=ident
    return positive,target

def memory_objective(net,x,y,w,lex):
    z,_,r,logp=net.features(x)
    p=net.byte(z);bc=F.cross_entropy(p.flatten(0,1),y.flatten())
    mask=w>=0;wc=F.cross_entropy(net.wordhead(z[mask]),w[mask])
    pos,gold=labels(x,y,lex);active=gold>=0
    if active.any():
        a=logp[active]
        correct=a[:,:N].masked_fill(~pos[active],-1e9)
        addr=-torch.logsumexp(correct,dim=-1).mean()
        value=F.cross_entropy(net.wordhead(r[active]),gold[active])
    else:addr=logp.sum()*0.;value=r.sum()*0.
    loss=bc+.35*wc+.35*addr+.15*value
    return loss,dict(byte=float(bc.detach()),word=float(wc.detach()),address=float(addr.detach()),
        value=float(value.detach()),events=int(active.sum()))

@torch.no_grad()
def diagnostic(net,root,dm,lex):
    names={v['book']:v for v in dm};raw=[]
    for f in sorted(root.rglob('*.txt')):
        if f.stem not in names:continue
        r=names.pop(f.stem);s=f.read_bytes();assert hashlib.sha256(s).hexdigest()==r['sha256']
        s=re.sub(rb'\s+',b' ',s)
        if len(s)<2049:continue
        rng=np.random.default_rng(int(r['sha256'][16:24],16)^16101)
        for _ in range(4):
            at=int(rng.integers(0,len(s)-2049+1));raw.append(s[at:at+2049])
    assert not names and len(raw)>100
    full=torch.tensor([list(v) for v in raw]);out={}
    for mode in ('correct','wrong','zero'):
        net.mode161=mode
        total=addr1=addr5=val1=val5=0;ace=vce=0.;bits=0.;count=0
        for block in full.split(4):
            x=block[:,:-1];y=block[:,1:]
            pos,gold=labels(x,y,lex);m=gold>=0
            z,_,r,lp=net.features(x)
            bits+=float(F.cross_entropy(net.byte(z).transpose(1,2),y,reduction='sum'))/math.log(2)
            count+=y.numel()
            if not m.any():continue
            a=lp[m];p=pos[m];g=gold[m];total+=len(g)
            ix=a.topk(5).indices
            padded=F.pad(p,(0,1),value=False)
            hits=padded.gather(1,ix)
            addr1+=int(hits[:,0].sum());addr5+=int(hits.any(-1).sum())
            ace+=float(-torch.logsumexp(a[:,:N].masked_fill(~p,-1e9),-1).sum())
            v=net.wordhead(r[m]);rank=v[:,1:].topk(5).indices+1
            val1+=int((rank[:,0]==g).sum());val5+=int((rank==g[:,None]).any(-1).sum())
            vce+=float(F.cross_entropy(v,g,reduction='sum'))
        out[mode]=dict(events=total,address_top1=addr1,address_top5=addr5,address_ce=ace/max(total,1),
            value_top1=val1,value_top5=val5,value_ce=vce/max(total,1),bpb=bits/count,bytes=count)
    net.mode161='correct'
    assert out['correct']['events']>100
    return out

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=2048);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(16100);rng=np.random.default_rng(16102)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw158Candidate';nc=ck['native158']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    parent=Predictive(len(lex.words)).eval().requires_grad_(False);parent.load_state_dict(nc['state'])
    net=Ring(len(lex.words));loaded=net.load_state_dict(nc['state'],strict=False)
    assert not loaded.unexpected_keys and all('161' in k for k in loaded.missing_keys)
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():assert torch.equal(net(x),parent(x))
    # Mixed boundary and long enough to exercise ring wrap, not random bytes alone.
    x=torch.tensor([list((b'The cat sat. The cat sat. '*12)[:256])]*3)
    with torch.no_grad():
        z,s=net.encode(x);parts=[];st=None
        for block in x.split(17,1):
            v,st=net.encode(block,st);parts.append(v)
        torch.testing.assert_close(z,torch.cat(parts,1),rtol=3e-4,atol=5e-5)
        for u,v in zip(s,st):torch.testing.assert_close(u,v,rtol=3e-4,atol=5e-5)
    parity(net)
    source=[c for c in more if len(c)>2305];assert source
    event_check(net,source,lex,rng)
    for name,p in net.named_parameters():p.requires_grad_('161' in name)
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=.01)
    trace=[];tokens=hits=0;t0=time.perf_counter()
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,6,1024 if i%4==0 else 512)
        loss,r=memory_objective(net,x,y,w,lex)
        opt.zero_grad();assert torch.isfinite(loss);loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
        hits+=r['events'];tokens+=y.numel()
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            r.update(step=i+1,tokens=tokens,total_address_events=hits,bytes_per_second=tokens/(time.perf_counter()-t0))
            trace.append(r);print('RAW161_TRACE '+json.dumps(r),flush=True)
    assert hits>100 and all(int(opt.state[p]['step'])==a.steps for p in params)
    assert all(torch.equal(v,net.state_dict()[k]) for k,v in nc['state'].items())
    net.eval().requires_grad_(False);parity(net);event_check(net,source,lex,rng)
    net.enabled161=False
    with torch.no_grad():assert torch.equal(net(x),parent(x))
    net.enabled161=True
    fr=fresh(a.books,dm,rows);results={}
    for name,m in [('parent',parent),('ring161',net)]:
        fixed=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        samples=stochastic(m,rows)
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,samples=samples)
        print('RAW161_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte)),flush=True)
        for v in samples[:3]:print('RAW161_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    diag=diagnostic(net,a.books,dm,lex);print('RAW161_ADDRESS '+json.dumps(diag),flush=True)
    assert digest(a.parent)==sha
    payload=dict(ck,architecture='Raw161Candidate',parent_sha256=sha,promotion=False,
        ring161=dict(state={k:v for k,v in net.state_dict().items() if '161' in k},optimizer=opt.state_dict(),steps=a.steps))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,results=results,address=diag,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        frozen_parent_exact=True,promotion=False),indent=2,allow_nan=False))
    print('RAW161_FINAL '+json.dumps(dict(steps=a.steps,tokens=tokens,address_events=hits,promotion=False)),flush=True)
if __name__=='__main__':main()
