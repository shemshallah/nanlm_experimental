"""Raw160: error-correcting native associative field.

Use verified Raw158 as frozen reference (not a promotion or a replacement).
Delta-rule writes overwrite the addressed component instead of summing
indefinitely. Explicit supervision on real repeated corpus continuations
tests whether the field learns to retrieve useful associations.
Affine matrix composition gives causal parallel prefix execution.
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

K=8
V=32

def affine_scan(a,b,m):
    # (A2,B2) o (A1,B1) = (A2 @ A1, B2 + A2 @ B1).
    k=1
    while k<a.shape[1]:
        a,b=torch.cat((a[:,:k],a[:,k:]@a[:,:-k]),1),torch.cat((b[:,:k],b[:,k:]+a[:,k:]@b[:,:-k]),1)
        k*=2
    return a@m[:,None]+b

class Delta(Predictive):
    def __init__(self,nwords):
        super().__init__(nwords)
        self.address160=nn.Linear(D,K)
        self.value160=nn.Linear(D,V)
        self.write160=nn.Linear(D,1)
        self.decay160=nn.Parameter(torch.tensor(-6.))
        self.project160=nn.Linear(V,D,bias=False)
        self.signed160=Signed(D)
        self.gate160=nn.Linear(2*D,D)
        self.out160=nn.Linear(D,D,bias=False)
        nn.init.zeros_(self.out160.weight)
        self.enabled160=True
    def features(self,x,state=None,remote=True):
        old=None if state is None else state[:8]
        if state is None:
            prev=torch.full((len(x),1),256,dtype=torch.long,device=x.device)
            last=self.emb.weight.new_zeros((len(x),K))
            mem=self.emb.weight.new_zeros((len(x),K,V))
        else:prev,last,mem=state[0],state[8],state[9]
        z,old=super().encode(x,old,remote)
        prior=torch.cat((prev,x[:,:-1]),1)
        event=(self.letters[prior]&~self.letters[x])
        q=F.normalize(self.address160(z),dim=-1,eps=1e-6)
        idx=torch.arange(1,x.shape[1]+1,device=x.device)[None].expand_as(x)
        seen=torch.where(event,idx,0).cummax(1).values
        previous=torch.cat((torch.zeros_like(seen[:,:1]),seen[:,:-1]),1)
        keys=torch.cat((last[:,None],q),1)
        key=keys.gather(1,previous[...,None].expand(-1,-1,K))
        final=keys.gather(1,seen[:,-1:,None].expand(-1,-1,K))[:,0]
        v=self.value160(z).tanh()
        eta=.95*self.write160(z).sigmoid()*event[...,None]
        eye=torch.eye(K,dtype=z.dtype,device=z.device)[None,None]
        decay=torch.exp(-F.softplus(self.decay160)*event[...,None,None])
        a=decay*(eye-eta[...,None]*key[...,None]*key[...,None,:])
        b=eta[...,None]*key[...,None]*v[...,None,:]
        m=affine_scan(a,b,mem)
        r=torch.einsum('btk,btkv->btv',q,m)
        r=self.signed160(self.project160(r))
        gate=self.gate160(torch.cat((z,r),-1)).sigmoid()
        out=z+self.out160(gate*r) if self.enabled160 else z
        return out,(*old,final,m[:,-1]),r
    def encode(self,x,state=None,remote=True):
        z,st,_=self.features(x,state,remote)
        return z,st

def repeated(x,y,lex):
    # Gold supervision only; all inference inputs remain past bytes.
    # Mark targets whose two-word context and continuation occurred earlier.
    out=torch.zeros_like(x,dtype=torch.bool)
    for i in range(len(x)):
        raw=bytes(x[i].tolist()+[int(y[i,-1])])
        seq=list(WORD.finditer(raw));seen=set()
        for j in range(2,len(seq)):
            a,b,c=[m.group().lower() for m in seq[j-2:j+1]]
            m=seq[j]
            if m.start()>0 and m.end()<len(raw) and (a,b,c) in seen and m.group() in lex.ids:
                out[i,m.start()-1]=True
            if m.end()<len(raw):seen.add((a,b,c))
    return out

def test_scan():
    torch.manual_seed(16000)
    key=F.normalize(torch.randn(2,13,K),dim=-1)
    eta=torch.rand(2,13,1)*.8
    value=torch.randn(2,13,V)
    a=torch.eye(K)[None,None]-eta[...,None]*key[...,None]*key[...,None,:]
    b=eta[...,None]*key[...,None]*value[...,None,:]
    init=torch.randn(2,K,V);s=init;hist=[]
    for t in range(13):
        s=a[:,t]@s+b[:,t];hist.append(s)
    torch.testing.assert_close(affine_scan(a,b,init),torch.stack(hist,1),rtol=2e-5,atol=3e-6)
    print('RAW160_SCAN '+json.dumps(dict(serial_parallel=True)),flush=True)

@torch.no_grad()
def swap_test(net,root,dm,lex):
    names={v['book']:v for v in dm};raw=[]
    for f in sorted(root.rglob('*.txt')):
        if f.stem not in names:continue
        r=names.pop(f.stem);s=f.read_bytes();assert hashlib.sha256(s).hexdigest()==r['sha256']
        s=re.sub(rb'\s+',b' ',s)
        if len(s)<1153:continue
        rng=np.random.default_rng(int(r['sha256'][16:24],16)^15601)
        at=int(rng.integers(1024,len(s)-128));raw.append(s[at-1024:at+128])
    assert not names and len(raw)>30
    x=torch.tensor([list(r) for r in raw]);loss=np.zeros(3);event=np.zeros(3);n=wn=0
    for b in x.split(4):
        if len(b)<2:continue
        _,st=net.encode(b[:,:768])
        variants=(st,(*st[:9],st[9].roll(1,0)),(*st[:9],torch.zeros_like(st[9])))
        mask=repeated(b[:,:-1],b[:,1:],lex)[:,1023:]
        gold=b[:,1024:]
        for j,s in enumerate(variants):
            z,_=net.encode(b[:,768:-1],s)
            p=net.byte(z[:,255:])
            ce=F.cross_entropy(p.transpose(1,2),gold,reduction='none')/math.log(2)
            loss[j]+=float(ce.sum());event[j]+=float(ce[mask].sum())
        n+=gold.numel();wn+=int(mask.sum())
    return dict(bytes=n,repeat_word_starts=wn,correct=float(loss[0]/n),
        swapped=float(loss[1]/n),zero=float(loss[2]/n),
        repeated_first_byte_bpb=(event/max(1,wn)).tolist())

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--steps',type=int,default=1024);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(16001);rng=np.random.default_rng(16002)
    test_scan();sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw158Candidate';nc=ck['native158']
    rows,dm=fixtures(a.books);chunks,cal,tm=corpus(a.books,6000000)
    more,em=expanded(a.books,tm,96000000)
    assert not {v['sha256'] for v in tm+em}&{v['sha256'] for v in dm}
    lex=Lexicon(chunks);assert lex.words==nc['words'] and lex.inputs==nc['inputs']
    parent=Predictive(len(lex.words)).eval().requires_grad_(False);parent.load_state_dict(nc['state'])
    net=Delta(len(lex.words));loaded=net.load_state_dict(nc['state'],strict=False)
    assert not loaded.unexpected_keys and all('160' in k for k in loaded.missing_keys)
    x=torch.randint(0,256,(3,97))
    with torch.no_grad():assert torch.equal(net(x),parent(x))
    parity(net)
    for name,p in net.named_parameters():p.requires_grad_('160' in name)
    params=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=.01)
    source=[c for c in more if len(c)>1281];assert source
    event_check(net,source,lex,rng)
    trace=[];tokens=hits=0;t0=time.perf_counter()
    for i in range(a.steps):
        x,y,w=sample(source,lex,rng,8,768 if i%4==0 else 256)
        z,_,r=net.features(x);mask=(w>=0)&repeated(x,y,lex)
        bp=net.byte(z)
        bc=F.cross_entropy(bp.flatten(0,1),y.flatten())
        m=w>=0;wc=F.cross_entropy(net.wordhead(z[m]),w[m])
        # The readout itself must predict real recurring continuations.
        # Supervision uses the frozen inherited word-head geometry.
        aux=F.cross_entropy(net.wordhead(r[mask]),w[mask]) if mask.any() else r.sum()*0.
        loss=bc+.35*wc+.15*aux
        opt.zero_grad();assert torch.isfinite(loss);loss.backward()
        if i==0:assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
        tokens+=y.numel();hits+=int(mask.sum())
        if i==0 or (i+1)%128==0 or i+1==a.steps:
            rec=dict(step=i+1,byte_ce=float(bc.detach()),word_ce=float(wc.detach()),retrieval_ce=float(aux.detach()),
                bytes=tokens,recurrence_targets=hits,bytes_per_second=tokens/(time.perf_counter()-t0))
            trace.append(rec);print('RAW160_TRACE '+json.dumps(rec),flush=True)
    assert hits>0
    assert all(int(opt.state[p]['step'])==a.steps for p in params)
    assert all(torch.equal(v,net.state_dict()[k]) for k,v in nc['state'].items())
    net.eval().requires_grad_(False);parity(net);event_check(net,source,lex,rng)
    net.enabled160=False
    with torch.no_grad():assert torch.equal(net(x),parent(x))
    net.enabled160=True
    fr=fresh(a.books,dm,rows);results={}
    for name,m in [('parent',parent),('delta160',net)]:
        fixed=run(m,rows);field=word_panel(m,lex,fr)
        cert=dict(fixed=audit(m,rows),fresh=audit(m,fr))
        freshbyte=score(m,[(r['context'],r['target'],r['book'],'fresh') for r in fr])['overall']
        samples=stochastic(m,rows)
        results[name]=dict(fixed=fixed,field=field,cert=cert,fresh=freshbyte,samples=samples)
        print('RAW160_RESULT '+json.dumps(dict(model=name,field=field,cert=cert,fresh=freshbyte)),flush=True)
        for v in samples[:3]:print('RAW160_SAMPLE '+json.dumps(dict(model=name,**v)),flush=True)
    swap=swap_test(net,a.books,dm,lex);print('RAW160_SWAP '+json.dumps(swap),flush=True)
    assert digest(a.parent)==sha
    payload=dict(ck,architecture='Raw160Candidate',parent_sha256=sha,promotion=False,
        delta160=dict(state={k:v for k,v in net.state_dict().items() if '160' in k},optimizer=opt.state_dict(),steps=a.steps))
    a.out.parent.mkdir(parents=True,exist_ok=True);torch.save(payload,a.out.with_suffix('.pt'))
    a.out.write_text(json.dumps(dict(parent_sha256=sha,trace=trace,results=results,swap=swap,
        train_manifest=tm,expanded_manifest=em,dev_manifest=dm,causal=True,chunk_parity=True,
        frozen_parent_exact=True,promotion=False),indent=2,allow_nan=False))
    print('RAW160_FINAL '+json.dumps(dict(steps=a.steps,bytes=tokens,retrieval_targets=hits,promotion=False)),flush=True)
if __name__=='__main__':main()
