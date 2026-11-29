"""v116: query-to-source cross-interaction at the initial response decision.

Retain the entire v115 recurrent, admission, and transport architecture.
Each source key attends to all keys in the final user utterance. Learn a
bounded address energy from their interaction, not from answer parsing.
Only a new first-decision residual is trainable.
"""
import math
import numpy as np
import torch
from torch import nn
from field96 import EOT,batch
from field115 import Chat115

def question_mask116(memory):
    ids,valid=memory[2],memory[3]
    mask=torch.zeros_like(valid)
    for i,n in enumerate(valid.sum(-1).detach().cpu().tolist()):
        raw=bytes(ids[i,:n].detach().cpu().tolist())
        start=raw.rfind(b'\nUser: ')
        if start>=0:
            start+=len(b'\nUser: ')
            end=raw.find(b'\nAssistant:',start)
            if end<0:end=n
            if end>start:mask[i,start:end]=True
        if not bool(mask[i].any()):mask[i,:n]=True
    return mask

class Chat116(Chat115):
    def __init__(self):
        super().__init__()
        self.source116=nn.Linear(96,32,bias=False)
        self.question116=nn.Linear(96,32,bias=False)
        self.value116=nn.Linear(96,32,bias=False)
        self.interact116=nn.Sequential(nn.Linear(98,48),nn.GELU(),nn.Linear(48,1))
        nn.init.zeros_(self.interact116[-1].weight)
        nn.init.zeros_(self.interact116[-1].bias)
        self.scale115=1.
        self.scale116=0.

    def memory(self,h,x,plen):
        mem=super().memory(h,x,plen)
        if self.scale116==0. or len(mem)!=6:return mem
        return (*mem,question_mask116(mem))

    def delta116(self,keys,valid,mask):
        # Each source position attends to the entire actual question.
        # Padding is masked, but no source address is deleted.
        s=self.source116(keys).tanh()
        q=self.question116(keys).tanh()
        v=self.value116(keys).tanh()
        attention=(s@q.transpose(-1,-2)/math.sqrt(32.)).masked_fill(~mask[:,None],-torch.inf).softmax(-1)
        context=attention@v
        pos=torch.arange(keys.shape[1],dtype=keys.dtype,device=keys.device)[None].expand(len(keys),-1)
        denom=valid.sum(-1,keepdim=True).clamp_min(1).to(keys.dtype)
        start=mask.to(torch.int64).argmax(-1,keepdim=True).to(keys.dtype)
        z=torch.cat((s,context,s*context,(pos/denom)[...,None],((pos-start)/denom)[...,None]),-1)
        return 8.*torch.tanh(self.interact116(z).squeeze(-1))

    def corrected116(self,base,b,src,g,addr,ids,delta):
        a=addr.softmax(-1)
        posterior=(addr[...,:-1]+delta).softmax(-1)
        proposal=torch.zeros_like(b).scatter_add(-1,ids,posterior*(1-a[...,-1:]))+a[...,-1:]*b
        # Preserve the source-null mass and inherited gate. Blend with the
        # parent law rather than introducing an independent output decoder.
        return src+self.scale116*(proposal-src)

    def components106(self,h,previous,consumed,anchor,memory,eligible):
        base,b,src,g,logit=super().components106(h,previous,consumed,anchor,memory[:6],eligible)
        if self.scale116==0. or len(memory)!=7:return base,b,src,g,logit
        if bool(eligible.all()):return base,b,src,g,logit
        keys,valid,mask=memory[4],memory[3],memory[6]
        delta=self.delta116(keys,valid,mask)[:,None]
        addr=self.address103(h,anchor,memory[:6])
        ids=memory[2][:,None].expand(-1,h.shape[1],-1)
        proposal=self.corrected116(base,b,src,g,addr,ids,delta)
        active=memory[5][2]
        src=torch.where((~eligible)[...,None] & (active[:,None]>0),proposal,src)
        return base,b,src,g,logit

def selftest():
    torch.manual_seed(11601);torch.set_num_threads(2)
    parent=Chat115().eval().requires_grad_(False);parent.scale115=1.
    model=Chat116().eval().requires_grad_(False)
    missing=model.load_state_dict(parent.state_dict(),strict=False)
    assert not missing.unexpected_keys and all('116' in n for n in missing.missing_keys)
    rows=[(b'User: Alpha is red. Beta is blue.\nAssistant: OK.\nUser: What is beta?\nAssistant: ',b'blue'+bytes([EOT]),'',''),
          (b'User: Return red.\nAssistant: ',b'red'+bytes([EOT]),'','')]
    x,y,p=batch(rows)
    with torch.no_grad():
        assert torch.equal(model(x,p),parent(x,p))
        for prompt,answer,*_ in rows:
            s,a,q=model.prefill(prompt);t,b,r=parent.prefill(prompt)
            np.testing.assert_array_equal(q,r)
            for byte in answer:
                s,q=model.advance(s,a,byte);t,r=parent.advance(t,b,byte)
                np.testing.assert_array_equal(q,r)
        model.scale116=1.
        model.interact116[-1].weight.normal_(0,.01)
        logits=model(x,p);old=parent(x,p);z=logits.double().softmax(-1)
        assert torch.equal(logits[1],old[1]) and torch.equal(logits[0,p[0]:],old[0,p[0]:])
        assert not torch.equal(logits[0,p[0]-1],old[0,p[0]-1])
        assert torch.isfinite(z).all()
        torch.testing.assert_close(z.sum(-1),torch.ones_like(z[...,0]))
        for i,(prompt,answer,*_) in enumerate(rows):
            s,a,q=model.prefill(prompt)
            for j,byte in enumerate(answer):
                np.testing.assert_allclose(q,z[i,len(prompt)-1+j].numpy(),rtol=3e-5,atol=5e-7)
                s,q=model.advance(s,a,byte)
        altered=x.clone();cut=int(p[0])+1;altered[0,cut:]=203
        torch.testing.assert_close(model(altered,p)[0,:cut],logits[0,:cut])
    for n,w in model.named_parameters():w.requires_grad_('116' in n)
    loss=torch.nn.functional.cross_entropy(model(x,p).transpose(1,2),y,ignore_index=-100)
    loss.backward()
    for n,w in model.named_parameters():
        if '116' in n:assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0,n
        else:assert w.grad is None,n
    print('v116: exact disabled rollback, single-turn/later-byte isolation, normalized causal rollout and isolated cross-interaction gradients passed',flush=True)
if __name__=='__main__':selftest()
