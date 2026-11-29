"""v115: adaptive first-decision source evidence coupling.
All inherited source, recurrence, intention, admission and null-address
paths remain intact. Learn a mixture over four normalized source laws.
No answer lookup, value parsing, inference target or beam override.
"""
import math
import numpy as np
import torch
from torch import nn
from field96 import EOT,batch
from field112 import Chat112

STRENGTHS=(0.,.5,1.,2.)

def bundle115(model,h,anchor,memory,b,src):
    addr=model.address103(h,anchor,memory)
    a=addr.softmax(-1)
    ids=memory[2][:,None].expand(-1,h.shape[1],-1)
    logb=b.clamp_min(1e-30).log()
    evidence=logb.gather(-1,ids)
    laws=[src]
    for gamma in STRENGTHS[1:]:
        posterior=(addr[...,:-1]+gamma*evidence).softmax(-1)
        q=torch.zeros_like(b).scatter_add(-1,ids,posterior*(1-a[...,-1:]))+a[...,-1:]*b
        laws.append(q)
    def entropy(q):return -(q*q.clamp_min(1e-30).log()).sum(-1,keepdim=True)/math.log(256.)
    question,_,active=memory[5]
    features=torch.cat((h,anchor[:,None].expand(-1,h.shape[1],-1),
                        question[:,None].expand(-1,h.shape[1],-1),
                        entropy(b),entropy(src),b.amax(-1,keepdim=True),src.amax(-1,keepdim=True),
                        .5*(b-src).abs().sum(-1,keepdim=True),a[...,-1:],
                        (a[...,:-1]*evidence).sum(-1,keepdim=True)/math.log(256.)),-1)
    return features,torch.stack(laws,-2),active

class Chat115(Chat112):
    def __init__(self):
        super().__init__()
        self.couple115=nn.Linear(615,4)
        nn.init.zeros_(self.couple115.weight)
        with torch.no_grad():self.couple115.bias.copy_(torch.tensor([4.,0.,0.,0.]))
        self.scale115=0.

    def weights115(self,features):
        return self.couple115(features).softmax(-1)

    def components106(self,h,previous,consumed,anchor,memory,eligible):
        base,b,src,g,logit=super().components106(h,previous,consumed,anchor,memory,eligible)
        if self.scale115==0. or len(memory)!=6:return base,b,src,g,logit
        f,laws,active=bundle115(self,h,anchor,memory,b,src)
        w=self.weights115(f)
        corrected=(w[...,None]*laws).sum(-2)
        corrected=src+self.scale115*(corrected-src)
        # Only the first response decision in multi-turn context is affected.
        # Batch prompt logits are unused; subsequent response bytes remain exact.
        src=torch.where((~eligible)[...,None] & (active[:,None]>0),corrected,src)
        return base,b,src,g,logit

def selftest():
    torch.set_num_threads(2);torch.manual_seed(11501)
    parent=Chat112().eval().requires_grad_(False)
    model=Chat115().eval().requires_grad_(False)
    missing=model.load_state_dict(parent.state_dict(),strict=False)
    assert not missing.unexpected_keys and set(missing.missing_keys)=={'couple115.weight','couple115.bias'}
    rows=[(b'User: The label is abcx.\nAssistant: OK.\nUser: Recall the label.\nAssistant: ',b'abcx'+bytes([EOT]),'',''),
          (b'User: A=abcx. Return A.\nAssistant: ',b'abcx'+bytes([EOT]),'','')]
    x,y,p=batch(rows)
    with torch.no_grad():
        assert torch.equal(model(x,p),parent(x,p))
        for prompt,answer,*_ in rows:
            s,a,q=model.prefill(prompt);t,b,r=parent.prefill(prompt)
            np.testing.assert_array_equal(q,r)
            for byte in answer:
                s,q=model.advance(s,a,byte);t,r=parent.advance(t,b,byte)
                np.testing.assert_array_equal(q,r)
        model.scale115=1.
        z=model(x,p);base=parent(x,p)
        assert torch.equal(z[1],base[1])
        assert not torch.equal(z[0,p[0]-1],base[0,p[0]-1])
        assert torch.equal(z[0,p[0]:],base[0,p[0]:])
        probs=z.double().softmax(-1)
        assert torch.isfinite(probs).all()
        torch.testing.assert_close(probs.sum(-1),torch.ones_like(probs[...,0]))
        for i,(prompt,answer,*_) in enumerate(rows):
            s,a,q=model.prefill(prompt);t,b,r=parent.prefill(prompt)
            for j,byte in enumerate(answer):
                np.testing.assert_allclose(q,probs[i,len(prompt)-1+j].numpy(),rtol=3e-5,atol=4e-7)
                if j>0 or i==1:np.testing.assert_array_equal(q,r)
                s,q=model.advance(s,a,byte);t,r=parent.advance(t,b,byte)
    model.couple115.requires_grad_(True)
    loss=torch.nn.functional.cross_entropy(model(x,p).transpose(1,2),y,ignore_index=-100)
    loss.backward()
    for n,w in model.named_parameters():
        if '115' in n:assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0,n
        else:assert w.grad is None,n
    print('v115: disabled exact parity, single-turn and later-byte isolation, normalized autoregressive law and isolated coupling gradients passed',flush=True)
if __name__=='__main__':selftest()
