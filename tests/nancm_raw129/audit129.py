"""Raw129: corpus-trained hierarchical suffix distribution and frozen-model audit.

No DEV fitting. Exact-content duplicates are discarded before book splitting.
A second hash reserves calibration books from the non-DEV pool. The byte
expert learns only contiguous TRAIN slices, with interpolation across orders.
The same normalized mixture is used for batch scoring and causal generation.
"""
import argparse,hashlib,json,re,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from field96 import batch
from field125 import Chat125
from audit128 import fixtures,run

def corpus(root,budget):
    seen=set();train=[];cal=[];manifest=[]
    for f in sorted(root.rglob('*.txt')):
        raw=f.read_bytes();sha=hashlib.sha256(raw).hexdigest()
        if sha in seen:continue
        seen.add(sha)
        key=hashlib.sha256(f.stem.encode()).hexdigest()
        if int(key[:8],16)%10==0:continue
        raw=re.sub(rb'\s+',b' ',raw)
        if len(raw)<1024:continue
        iscal=int(key[8:16],16)%10==0
        rng=np.random.default_rng(int(key[16:24],16))
        if iscal:
            at=int(rng.integers(256,len(raw)-128))
            cal.append((raw[at-256:at],raw[at:at+128],f.stem,'calibration'))
        else:train.append((f.stem,raw,sha))
        if iscal:manifest.append(dict(book=f.stem,sha256=sha,split='calibration'))
    assert len(train)>300 and len(cal)>20
    per=max(1024,budget//len(train));chunks=[]
    for name,raw,sha in train:
        rng=np.random.default_rng(int(sha[:8],16))
        at=int(rng.integers(0,max(1,len(raw)-per+1)))
        part=raw[at:at+per];chunks.append(part)
        manifest.append(dict(book=name,sha256=sha,split='train',offset=at,bytes=len(part)))
    assert not {x[2] for x in cal}&{x[0] for x in train}
    return chunks,cal,manifest

class Suffix:
    def __init__(self,chunks,order=5):
        self.order=order;self.tables=[]
        unigram=np.zeros(256,dtype=np.int64)
        for b in chunks:unigram+=np.bincount(np.frombuffer(b,np.uint8),minlength=256)
        self.prior=(unigram+.1)/(unigram.sum()+25.6)
        for n in range(1,order+1):
            pieces=[]
            for b in chunks:
                x=np.frombuffer(b,np.uint8)
                if len(x)<=n:continue
                code=np.zeros(len(x)-n,dtype=np.uint64)
                for j in range(n+1):code=(code<<np.uint64(8))|x[j:j+len(code)]
                pieces.append(code)
            keys,count=np.unique(np.concatenate(pieces),return_counts=True)
            self.tables.append((keys,count.astype(np.uint32)))
            print('RAW129_TABLE '+json.dumps(dict(order=n,distinct=len(keys),occurrences=int(count.sum()))),flush=True)
    def prob(self,history,tau=8.):
        p=self.prior.copy()
        for n,(keys,count) in enumerate(self.tables,1):
            if len(history)<n:break
            c=int.from_bytes(history[-n:],'big')<<8
            i,j=np.searchsorted(keys,np.array([c,c+256],dtype=np.uint64))
            if i==j:continue
            v=(keys[i:j]&np.uint64(255)).astype(np.int64);k=count[i:j].astype(np.float64)
            p*=tau/(tau+k.sum())
            p[v]+=k/(tau+k.sum())
        return p

class Mix(nn.Module):
    def __init__(self,parent,expert,weight,tau):
        super().__init__();self.parent=parent;self.expert=expert;self.weight=weight;self.tau=tau
    def law(self,q,history):
        if self.weight==0.:return q
        return (1.-self.weight)*q+self.weight*self.expert.prob(history,self.tau)
    def prefill(self,prompt):
        st,an,q=self.parent.prefill(prompt)
        return (st,prompt[-self.expert.order:]),an,self.law(q,prompt)
    def advance(self,state,anchor,b):
        st,h=state;st,q=self.parent.advance(st,anchor,b)
        h=(h+bytes([b]))[-self.expert.order:]
        return (st,h),self.law(q,h)
    def forward(self,x,plen):
        logits=self.parent(x,plen)
        if self.weight==0.:return logits
        base=logits.double().softmax(-1);out=logits.clone()
        for i,n in enumerate(plen.tolist()):
            raw=bytes(x[i].tolist())
            for j in range(n-1,x.shape[1]):
                q=self.law(base[i,j].detach().cpu().numpy(),raw[:j+1])
                out[i,j]=torch.as_tensor(np.log(np.maximum(q,1e-300)),dtype=out.dtype,device=out.device)
        return out

@torch.no_grad()
def calibrate(net,expert,rows):
    taus=[.5,2.,8.,32.];weights=[0.,.25,.5,.75,.9,1.]
    loss=np.zeros((len(taus),len(weights)));total=0
    for i in range(0,len(rows),8):
        rr=rows[i:i+8];x,y,p=batch(rr);q=net(x,p).double().softmax(-1).numpy()
        for k,(h,t,*_) in enumerate(rr):
            raw=h+t
            for j,b in enumerate(t):
                bq=q[k,len(h)-1+j,b]
                for a,tau in enumerate(taus):
                    eq=expert.prob(raw[:len(h)+j],tau)[b]
                    loss[a]+=-np.log2(np.maximum(1e-300,(1-np.array(weights))*bq+np.array(weights)*eq))
                total+=1
    loss/=total
    i,j=np.unravel_index(np.argmin(loss),loss.shape)
    print('RAW129_CAL '+json.dumps(dict(taus=taus,weights=weights,bpb=loss.tolist(),bytes=total,
        selected_tau=taus[i],selected_weight=weights[j])),flush=True)
    return weights[j],taus[i],loss.tolist()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--books',type=Path,required=True);ap.add_argument('--parent',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--budget',type=int,default=6000000)
    a=ap.parse_args();torch.set_num_threads(2)
    rows,devmanifest=fixtures(a.books);chunks,cal,manifest=corpus(a.books,a.budget)
    train_names={r['book'] for r in manifest};dev_names={r['book'] for r in devmanifest}
    assert not train_names&dev_names
    assert not {r['sha256'] for r in manifest}&{r['sha256'] for r in devmanifest}
    print('RAW129_DATA '+json.dumps(dict(train_books=len(chunks),calibration_books=len(cal),dev_books=len(rows),
        train_bytes=sum(map(len,chunks)))),flush=True)
    ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    parent=Chat125().eval().requires_grad_(False);parent.scale125=1.;parent.load_state_dict(ck['chat126'])
    expert=Suffix(chunks)
    weight,tau,grid=calibrate(parent,expert,cal)
    baseline=Mix(parent,expert,0.,tau);mixed=Mix(parent,expert,weight,tau);pure=Mix(parent,expert,1.,tau)
    with torch.no_grad():
        for r in rows[:3]:
            p=r['context'];y=r['target'][:12];x,t,n=batch([(p,y,'','')])
            assert torch.equal(baseline(x,n),parent(x,n))
            for model in (mixed,pure):
                law=model(x,n).double().softmax(-1);st,an,q=model.prefill(p)
                for j,b in enumerate(y):
                    np.testing.assert_allclose(q,law[0,len(p)-1+j].numpy(),rtol=2e-4,atol=2e-6)
                    assert np.isfinite(q).all() and abs(q.sum()-1.)<1e-6
                    st,q=model.advance(st,an,b)
    results={}
    for label,net in [('v126',baseline),('corpus_only',pure),('mixture',mixed)]:
        print('RAW129_MODEL '+label,flush=True)
        results[label]=run(net,rows)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(train_manifest=manifest,dev_manifest=devmanifest,weight=weight,tau=tau,
        calibration_grid=grid,results=results,promotion=False),indent=2,allow_nan=False))
    print('RAW129_FINAL '+json.dumps(dict(weight=weight,tau=tau,causal_parity=True,exact_rollback=True)),flush=True)
if __name__=='__main__':main()
