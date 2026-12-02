"""Raw186: specialize all stateful single-byte ring calls, including
mixed word boundaries within a batch. Same state, weights and probability
law as Raw184. No training or checkpoint selection."""
import argparse,json,statistics,math,time
from pathlib import Path
import torch
from torch.nn import functional as F
from audit128 import fixtures
from audit129 import corpus
from audit133 import Lexicon
from audit161 import N
from audit162 import SupervisedRing
from audit175 import Trie
from audit178 import CachedTransport,timed
from audit184 import EventFast,audit
from audit157 import parity
from train115 import digest

class MixedEventFast(EventFast):
    def __init__(self,nwords,trie):
        super().__init__(nwords,trie)
        self.boundary_hits186=0
        self.write_hits186=0
    def features(self,x,state=None,remote=True):
        self.calls184+=1
        if (not self.fast184 or self.training or torch.is_grad_enabled() or state is None
                or x.shape[1]!=1 or self.capture162 or self.oracle162 is not None or self.hierarchical):
            return super(EventFast,self).features(x,state,remote)
        self.hits184+=1
        z,old=super(SupervisedRing,self).encode(x,state[:8],remote)
        hold,hv,bk,bv,bm=state[8:13]
        non=~self.letters[x[:,0]]
        event=self.letters[state[0][:,0]]&non
        # The old held address is written, not the newly updated query.
        if bool(event.any()):
            self.write_hits186+=1
            val=self.value161(z).tanh()
            bk=torch.where(event[:,None,None],torch.cat((bk[:,1:],hold[:,None]),1),bk)
            bv=torch.where(event[:,None,None],torch.cat((bv[:,1:],val),1),bv)
            bm=torch.where(event[:,None],torch.cat((bm[:,1:],hv[:,None]),1),bm)
        if bool(non.any()):
            self.boundary_hits186+=1
            address=F.normalize(self.key161(z),dim=-1,eps=1e-6)[:,0]
            hold=torch.where(non[:,None],address,hold)
            hv=hv|non
        q=hold[:,None]
        if self.mode161=='wrong':q=q.roll(1,0)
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
def cold_audit(old,new,seq):
    s=t=None;delta=0.
    for i in range(seq.shape[1]):
        a,s,r,p,l=old.core(seq[:,i:i+1],s)
        b,t,u,q,k=new.core(seq[:,i:i+1],t)
        for v,w in [(a,b),(r,u),(p,q),(l,k),*zip(s,t)]:
            if v.dtype in (torch.bool,torch.long):assert torch.equal(v,w)
            else:torch.testing.assert_close(v,w,rtol=3e-4,atol=7e-5)
        delta=max(delta,float((l-k).abs().max()))
    return dict(max_logit_diff=delta,steps=seq.shape[1])

def main():
    ap=argparse.ArgumentParser()
    for k in ('parent','books','out'):ap.add_argument('--'+k,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(2);torch.manual_seed(18600)
    sha=digest(a.parent);ck=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert ck['architecture']=='Raw180Diagnostic' and ck['native180']['selected']=='word_cycle'
    chunks,_,tm=corpus(a.books,6000000);rows,dm=fixtures(a.books)
    assert not {r['sha256'] for r in tm}&{r['sha256'] for r in dm}
    lex=Lexicon(chunks);assert lex.words==ck['native158']['words']
    trie=Trie(lex.words);c=ck['native180']['variants']['word_cycle']
    old=CachedTransport(len(lex.words),trie);new=MixedEventFast(len(lex.words),trie);fast=EventFast(len(lex.words),trie)
    for m in (old,new,fast):m.load_state_dict(c['state']);m.eval().requires_grad_(False)
    seq=torch.tensor([list(r['context']+r['target']) for r in rows[:8]])
    assert seq.shape==(8,384)
    checks={}
    for mode in ('correct','wrong','zero'):
        old.mode161=new.mode161=mode
        for B in (1,8):
            v=audit(old,new,seq[:B]);checks[mode+str(B)]=v
            print('RAW186_PARITY '+json.dumps(dict(mode=mode,batch=B,**v)),flush=True)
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
    # Every stateful single-byte call must exercise the specialized path.
    assert checks['correct1']['fast_hits']==checks['correct1']['calls']
    assert checks['correct8']['fast_hits']==checks['correct8']['calls']
    # Start with no carried query and cross mixed boundaries, punctuation,
    # high-bit bytes and more than one full ring rotation.
    raw=[(b' A bb ccc, dd. eeeee! '+bytes([0,255,128]))*24,
         (b'Z. qqqq x! y yy z '+bytes([128,0,255])+b'  ')*24]
    L=min(map(len,raw));xx=torch.tensor([list(v[:L]) for v in raw])
    checks['mixed']=audit(old,new,xx)
    checks['cold']=cold_audit(old,new,xx[:,:96])
    assert checks['mixed']['fast_hits']==checks['mixed']['calls']
    assert new.boundary_hits186>0 and new.write_hits186>0
    with torch.no_grad():parity(new)
    print('RAW186_CHECKS '+json.dumps(checks),flush=True)
    times=[]
    for B in (1,4,8):
        x=seq[:B];timed(old,x[:,:160]);timed(fast,x[:,:160]);timed(new,x[:,:160])
        dur=[[],[],[]];h=new.hits184;k=new.calls184
        for i in range(5):
            for j in ((0,1,2),(2,1,0),(1,0,2))[i%3]:
                dur[j].append(timed((old,fast,new)[j],x))
        p,f,q=map(statistics.median,dur)
        rec=dict(batch=B,old_bps=B/p,raw184_bps=B/f,new_bps=B/q,speedup=p/q,
            speedup_vs_raw184=f/q,old_ms_per_step=1000*p,new_ms_per_step=1000*q,
            fast_hits=new.hits184-h,calls=new.calls184-k)
        times.append(rec);print('RAW186_SPEED '+json.dumps(rec),flush=True)
    assert digest(a.parent)==sha
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(parent_sha256=sha,checks=checks,times=times,
        training=False,promotion=False,optimizer_steps=c['optimizer_steps']),indent=2,allow_nan=False))
    print('RAW186_FINAL '+json.dumps(dict(training=False,promotion=False,checkpoint_unchanged=True)),flush=True)
if __name__=='__main__':main()
