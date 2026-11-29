"""v118: lexical-relational address coupling shared by initial read and
persistent source trajectory. No reference/answer parsing at inference.

Character ngram overlap is a generic question-context feature. It locates
matching language, not values; every valid source position remains eligible.
The trainable reader combines these features with inherited contextual keys.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import EOT,batch
from field117 import Chat117

def lexical118(ids,valid,mask):
    """Left/right proximity to exact question ngrams (3/5 bytes).
    No semantic parsing, answer labels, or hard candidate restriction."""
    b,n=ids.shape
    features=[]
    for width in (3,5):
        if n<width:
            features.extend([torch.zeros_like(ids,dtype=torch.float32)]*6)
            continue
        seq=ids.unfold(1,width,1)
        sv=valid.unfold(1,width,1).all(-1)
        qm=mask.unfold(1,width,1).all(-1)
        # Ignore whitespace/punctuation-only overlap; require >=1 letter.
        letter=((seq>=65)&(seq<=90)|(seq>=97)&(seq<=122)).sum(-1)>=2
        match=((seq[:,:,None,:]==seq[:,None,:,:]).all(-1)&qm[:,None]&sv[:,:,None]&letter[:,:,None]).any(-1)
        match=F.pad(match.to(torch.float32),(0,width-1))
        for radius in (8,24,48):
            left=F.max_pool1d(F.pad(match[:,None],(radius,0)),radius+1,stride=1).squeeze(1)
            right=F.max_pool1d(F.pad(match[:,None],(0,radius)),radius+1,stride=1).squeeze(1)
            features.extend((left,right))
    return torch.stack(features,-1)*valid[...,None]

class Chat118(Chat117):
    def __init__(self):
        super().__init__()
        self.embed118=nn.Embedding(256,32)
        self.local118=nn.Conv1d(32,48,7,padding=3)
        self.source118=nn.Linear(144,48)
        self.question118=nn.Linear(144,48)
        self.context118=nn.Linear(144,48)
        self.read118=nn.Sequential(nn.Linear(158,96),nn.GELU(),nn.Linear(96,1))
        nn.init.zeros_(self.read118[-1].weight)
        nn.init.zeros_(self.read118[-1].bias)
        self.scale117=1.
        self.scale118=0.

    def residual118(self,keys,ids,valid,mask,lex=None):
        if lex is None:lex=lexical118(ids,valid,mask)
        local=self.local118((self.embed118(ids)*valid[...,None]).transpose(1,2)).transpose(1,2).tanh()
        z=torch.cat((keys,local),-1)
        s=self.source118(z).tanh();q=self.question118(z).tanh();v=self.context118(z).tanh()
        scores=(s@q.transpose(-1,-2)/math.sqrt(48.)).masked_fill(~mask[:,None],-torch.inf)
        context=scores.softmax(-1)@v
        pos=torch.arange(ids.shape[1],device=ids.device,dtype=keys.dtype)[None].expand(len(ids),-1)
        denom=valid.sum(-1,keepdim=True).clamp_min(1).to(keys.dtype)
        start=mask.to(torch.int64).argmax(-1,keepdim=True).to(keys.dtype)
        feat=torch.cat((s,context,s*context,lex.to(keys.dtype),(pos/denom)[...,None],((pos-start)/denom)[...,None]),-1)
        return 8.*self.read118(feat).squeeze(-1).tanh()

    def memory(self,h,x,plen):
        mem=super().memory(h,x,plen)
        if self.scale118==0. or len(mem)!=7:return mem
        delta=self.residual118(mem[4],mem[2],mem[3],mem[6])
        return (*mem,delta)

    def posterior118(self,addr,delta):
        a=addr.softmax(-1)
        return (addr[...,:-1]+delta).softmax(-1)*(1-a[...,-1:])

    def components106(self,h,previous,consumed,anchor,memory,eligible):
        base,b,src,g,logit=super().components106(h,previous,consumed,anchor,memory[:7],eligible)
        if self.scale118==0. or len(memory)!=8 or bool(eligible.all()):return base,b,src,g,logit
        addr=self.address103(h,anchor,memory[:6])
        olddelta=self.delta116(memory[4],memory[3],memory[6])
        delta=olddelta+self.scale118*memory[7]
        posterior=self.posterior118(addr,delta[:,None])
        ids=memory[2][:,None].expand(-1,h.shape[1],-1)
        prop=torch.zeros_like(b).scatter_add(-1,ids,posterior)+addr.softmax(-1)[...,-1:]*b
        src=torch.where((~eligible)[...,None]&(memory[5][2][:,None]>0),prop,src)
        return base,b,src,g,logit

    def start117(self,anchor,mem):
        if self.scale118==0. or len(mem)!=8:return super().start117(anchor,mem[:7])
        addr=self.address103(anchor[:,None],anchor,mem[:6]).squeeze(1)
        delta=self.delta116(mem[4],mem[3],mem[6])+self.scale118*mem[7]
        return self.posterior118(addr,delta)*mem[5][2]

def selftest():
    torch.set_num_threads(2);torch.manual_seed(11801)
    parent=Chat117().eval().requires_grad_(False);parent.scale117=1.
    model=Chat118().eval().requires_grad_(False)
    missing=model.load_state_dict(parent.state_dict(),strict=False)
    assert not missing.unexpected_keys and all('118' in n for n in missing.missing_keys)
    rows=[(b'User: The alpha is red. The beta is blue.\nAssistant: OK.\nUser: What is beta?\nAssistant: ',b'blue'+bytes([EOT]),'',''),
          (b'User: Return red.\nAssistant: ',b'red'+bytes([EOT]),'','')]
    x,y,p=batch(rows)
    with torch.no_grad():
        assert torch.equal(model(x,p),parent(x,p))
        model.scale118=1.
        model.read118[-1].weight.normal_(0,.02)
        z=model(x,p);old=parent(x,p);probs=z.double().softmax(-1)
        assert torch.equal(z[1],old[1])
        assert not torch.equal(z[0,p[0]-1],old[0,p[0]-1])
        assert torch.isfinite(probs).all()
        torch.testing.assert_close(probs.sum(-1),torch.ones_like(probs[...,0]))
        for i,(prompt,answer,*_) in enumerate(rows):
            s,a,q=model.prefill(prompt)
            for j,byte in enumerate(answer):
                np.testing.assert_allclose(q,probs[i,len(prompt)-1+j].numpy(),rtol=8e-5,atol=1e-6)
                before=s[1].clone()
                s1,q1=model.advance(s,a,byte);s2,q2=model.advance(s,a,byte)
                assert torch.equal(s[1],before) and torch.equal(s1[1],s2[1])
                np.testing.assert_array_equal(q1,q2);s,q=s1,q1
        changed=x.clone();cut=int(p[0])+2;changed[0,cut:]=201
        torch.testing.assert_close(model(changed,p)[0,:cut],z[0,:cut])
        model.scale118=0.;assert torch.equal(model(x,p),old)
    model.scale118=1.
    for n,w in model.named_parameters():w.requires_grad_('118' in n)
    loss=F.cross_entropy(model(x,p).transpose(1,2),y,ignore_index=-100)
    loss.backward()
    for n,w in model.named_parameters():
        if '118' in n:assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0,n
        else:assert w.grad is None,n
    print('v118: exact disabled and single-turn parity, shared initial/trajectory law, normalized causal rollout, transactional rollback and isolated gradients passed',flush=True)
if __name__=='__main__':selftest()
