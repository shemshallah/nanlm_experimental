"""Raw184: inference-only letter-step fast path for supervised ring.
No state format or parameter changes relative to CachedTransport.
Fall back to original implementation for training, oracle/capture,
missing state, multi-byte chunks, or any boundary in the batch.
"""
import argparse,json,statistics,time
from pathlib import Path
import torch
from audit128 import fixtures
from audit129 import corpus
from audit133 import Lexicon
from audit161 import N
from audit162 import SupervisedRing
from audit175 import Trie
from audit178 import CachedTransport,timed
from audit157 import parity
from train115 import digest

class EventFast(CachedTransport):
    def __init__(self,nwords,trie):
        super().__init__(nwords,trie)
        self.fast184=True
        self.hits184=0
        self.calls184=0
    def features(self,x,state=None,remote=True):
        self.calls184+=1
        if (not self.fast184 or self.training or torch.is_grad_enabled() or state is None
                or x.shape[1]!=1 or self.capture162 or self.oracle162 is not None
                or self.hierarchical or not bool(self.letters[x].all())):
            return super().features(x,state,remote)
        self.hits184+=1
        # A letter neither writes a completed word nor updates the query.
        # Preserve the immutable carried bank and the held boundary query.
        z,old=super(SupervisedRing,self).encode(x,state[:8],remote)
        hold,hv,bk,bv,bm=state[8:13]
        q=hold[:,None]
        if self.mode161=='wrong':q=q.roll(1,0)
        # Match original einsum dimensions and arithmetic.
        logits=torch.einsum('btk,btnk->btn',q,bk[:,None])*self.temp161.exp().clamp(1.,50.)
        logits=logits.masked_fill(~(bm[:,None]&hv[:,None,None]),-1e9)
        logp=torch.cat((logits,self.null161.expand(len(x),1,1)),2).log_softmax(-1)
        weight=logp[...,:N].exp()
        if self.mode161=='zero':weight=torch.zeros_like(weight)
        read=torch.einsum('btn,btnv->btv',weight,bv[:,None])
        r=self.signed161(self.read161(read))
        g=self.gate161(torch.cat((z,r),-1)).sigmoid()
        out=z+self.out161(g*r) if self.enabled161 else z
        return out,(*old,hold,hv,bk,bv,bm),r,logp

@torch.no_grad()
def audit(old,new,seq):
    # Check all returned outputs and carried state at each byte.
    _,s,_,_,_=old.core(seq[:,:64]);_,t,_,_,_=new.core(seq[:,:64])
    maxdiff=0.;hits0=new.hits184;calls0=new.calls184
    for i in range(64,seq.shape[1]):
        x=seq[:,i:i+1]
        a,s,r,p,l=old.core(x,s);b,t,u,q,k=new.core(x,t)
        for v,w in [(a,b),(r,u),(p,q),(l,k),*zip(s,t)]:
            if v.dtype in (torch.bool,torch.long):
                assert torch.equal(v,w)
            else:
                torch.testing.assert_close(v,w,rtol=3e-4,atol=7e-5)
        maxdiff=max(maxdiff,float((l-k).abs().max()))
    return dict(max_logit_diff=maxdiff,fast_hits=new.hits184-hits0,calls=new.calls184-calls0)

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(18400)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw180Diagnostic' and ck['native180']['selected']=='word_cycle'
    chunks,_,tm=corpus(a.books,6000000);rows,dm=fixtures(a.books)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==ck['native158']['words']
    trie=Trie(lex.words);c=ck['native180']['variants']['word_cycle']
    old=CachedTransport(len(lex.words),trie);new=EventFast(len(lex.words),trie)
    for m in (old,new):m.load_state_dict(c['state']);m.eval().requires_grad_(False)
    seq=torch.tensor([list(r['context']+r['target']) for r in rows[:8]])
    assert seq.shape==(8,384)
    checks={}
    for mode in ('correct','wrong','zero'):
        old.mode161=new.mode161=mode
        for B in (1,8):
            v=audit(old,new,seq[:B]);checks[mode+str(B)]=v
            print('RAW184_PARITY '+json.dumps(dict(mode=mode,batch=B,**v)),flush=True)
    old.mode161=new.mode161='correct'
    old.enabled161=new.enabled161=False
    checks['disabled_ring']=audit(old,new,seq[:2])
    old.enabled161=new.enabled161=True
    old.mode175=new.mode175='disabled'
    checks['disabled_transport']=audit(old,new,seq[:2])
    old.mode175=new.mode175='correct'
    # Include out-of-vocabulary spellings and arbitrary non-ASCII bytes.
    x=torch.tensor([list((b'zzzXylophonic '+bytes([255,0,128])+b' abcDEF. ')*7)]*2)
    checks['oov']=audit(old,new,x)
    assert checks['correct1']['fast_hits']>0
    with torch.no_grad():parity(new)
    print('RAW184_CHECKS '+json.dumps(checks),flush=True)
    times=[]
    for B in (1,4,8):
        x=seq[:B];timed(old,x[:,:160]);timed(new,x[:,:160])
        a0=[];a1=[];h=new.hits184;k=new.calls184
        for i in range(5):
            if i%2==0:a0.append(timed(old,x));a1.append(timed(new,x))
            else:a1.append(timed(new,x));a0.append(timed(old,x))
        p,q=statistics.median(a0),statistics.median(a1)
        rec=dict(batch=B,old_bps=B/p,new_bps=B/q,speedup=p/q,
            old_ms_per_step=1000*p,new_ms_per_step=1000*q,fast_hits=new.hits184-h,calls=new.calls184-k)
        times.append(rec);print('RAW184_SPEED '+json.dumps(rec),flush=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,checks=checks,times=times,
        training=False,promotion=False,optimizer_steps=c['optimizer_steps']),indent=2,allow_nan=False))
    print('RAW184_FINAL '+json.dumps(dict(training=False,promotion=False,checkpoint_unchanged=True)),flush=True)
if __name__=='__main__':main()
