"""v112: question-conditioned relational address residual.
Use the existing conversation framing to locate the final user utterance.
No value extraction, target access, or source exclusion at inference.
The same signed recurrence and source admission law remain inherited.
"""
import math
import numpy as np
import torch
from torch import nn
from field96 import EOT,batch
from field106 import Chat106

class Chat112(Chat106):
    def __init__(self):
        super().__init__()
        self.pool112=nn.Linear(256,96,bias=False)
        self.key112=nn.Linear(98,96,bias=False)
        self.query112=nn.Linear(352,96,bias=False)
        nn.init.zeros_(self.query112.weight)
        self.scale112=1.

    def memory(self,h,x,plen):
        old=super().memory(h,x,plen)
        if self.scale112==0. or len(old)!=5:return old
        keys=old[4];n=keys.shape[1]
        # Only protocol delimiters, never semantic parsing or answer lookup.
        mask=torch.zeros((len(x),n),dtype=torch.bool,device=x.device)
        active=torch.zeros((len(x),1),dtype=keys.dtype,device=x.device)
        starts=torch.zeros((len(x),1),dtype=keys.dtype,device=x.device)
        for i,p in enumerate(plen.detach().cpu().tolist()):
            raw=bytes(x[i,:p].detach().cpu().tolist())
            start=raw.rfind(b'\nUser: ')
            if start>=0:
                start+=len(b'\nUser: ')
                end=raw.find(b'\nAssistant:',start)
                if end<0:end=p
                if end>start:
                    mask[i,start:end]=True;active[i]=1.;starts[i]=start
            if not bool(mask[i].any()):mask[i,:p]=True
        anchor=h[torch.arange(len(x),device=x.device),plen-1]
        pool=(self.pool112(anchor)[:,None]*keys).sum(-1)/math.sqrt(96.)
        pool=pool.masked_fill(~mask,-torch.inf).softmax(-1)
        question=(pool[...,None]*keys).sum(1)
        pos=torch.arange(n,device=x.device,dtype=keys.dtype)[None].expand(len(x),-1)
        denom=plen.to(keys.dtype)[:,None].clamp_min(1.)
        features=torch.stack((pos/denom,(pos-starts)/denom),-1)
        relation=self.key112(torch.cat((keys,features),-1))
        return (*old,(question,relation,active))

    def address103(self,h,anchor,memory):
        base=super().address103(h,anchor,memory[:5])
        if self.scale112==0. or len(memory)==5:return base
        question,keys,active=memory[5]
        query=self.query112(torch.cat((h,question[:,None].expand(-1,h.shape[1],-1)),-1))
        delta=self.scale112*4.*torch.tanh((query@keys.transpose(-1,-2))/math.sqrt(96.))*active[:,None]
        return torch.cat((base[...,:-1]+delta,base[...,-1:]),-1)

def selftest():
    torch.set_num_threads(2);torch.manual_seed(11201)
    parent=Chat106().eval().requires_grad_(False)
    # Compare identical frozen inference paths; PyTorch may dispatch trainable
    # GRU weights through a numerically different CPU kernel even in no_grad.
    model=Chat112().eval().requires_grad_(False)
    missing=model.load_state_dict(parent.state_dict(),strict=False)
    assert not missing.unexpected_keys and set(missing.missing_keys)=={'pool112.weight','key112.weight','query112.weight'}
    rows=[(b'User: The first label is abcx.\nAssistant: OK.\nUser: What is the first label?\nAssistant: ',b'abcx'+bytes([EOT]),'',''),
          (b'User: A=abcx. Return A.\nAssistant: ',b'abcx'+bytes([EOT]),'','')]
    x,y,p=batch(rows)
    with torch.no_grad():
        model.scale112=0.;assert torch.equal(model(x,p),parent(x,p))
        for prompt,answer,*_ in rows:
            s,a,q=model.prefill(prompt);t,b,r=parent.prefill(prompt)
            np.testing.assert_array_equal(q,r)
            for byte in answer:
                s,q=model.advance(s,a,byte);t,r=parent.advance(t,b,byte)
                np.testing.assert_array_equal(q,r)
        model.scale112=1.;assert torch.equal(model(x,p),parent(x,p))
        model.query112.weight.normal_(0,.03)
        logits=model(x,p);z=logits.double().softmax(-1)
        assert torch.equal(logits[1],parent(x,p)[1])
        assert not torch.equal(logits[0],parent(x,p)[0])
        assert torch.isfinite(z).all()
        torch.testing.assert_close(z.sum(-1),torch.ones_like(z[...,0]))
        for i,(prompt,answer,*_) in enumerate(rows):
            s,a,q=model.prefill(prompt)
            for j,byte in enumerate(answer):
                np.testing.assert_allclose(q,z[i,len(prompt)-1+j].numpy(),rtol=3e-5,atol=4e-7)
                s,q=model.advance(s,a,byte)
        changed=x.clone();cut=int(p[0])+1;changed[0,cut:]=203
        torch.testing.assert_close(model(changed,p)[0,:cut],logits[0,:cut])
    model.requires_grad_(True)
    loss=model.alignment103(rows)+torch.nn.functional.cross_entropy(model(x,p).transpose(1,2),y,ignore_index=-100)
    loss.backward()
    for name,w in model.named_parameters():
        if '112' in name:assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0,name
    print('v112: exact disabled/zero residual inheritance, single-turn isolation, normalized causal rollout and relational address gradients passed',flush=True)
if __name__=='__main__':selftest()
