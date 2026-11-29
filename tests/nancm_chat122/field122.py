"""v122: conservative complete-response admission calibration.
Keep the v119 source posterior, free law, hazards and Bayesian transport.
All v120 parameters survive in the same checkpoint; its failed source
correction is not applied. Its admission energy is an input feature only.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import EOT,batch
from field119 import Chat119
from field120 import Chat120

class Chat122(Chat120):
    def __init__(self):
        super().__init__()
        self.calibrate122=nn.Sequential(nn.Linear(361,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.calibrate122[-1].weight)
        nn.init.constant_(self.calibrate122[-1].bias,-5.)
        self.scale120=1. # dispatch through start120, overridden below
        self.scale122=0.

    def features122(self,anchor,path,ids,valid,keys,mask,q):
        mass=path.sum(-1,keepdim=True)
        posterior=path/mass.clamp_min(1e-30)
        inherited=self.entry_features119(anchor,path,ids,q)
        oldlogit=self.entry119(inherited)
        question=(keys*mask[...,None]).sum(1)/mask.sum(-1,keepdim=True).clamp_min(1)
        f=torch.cat((inherited,question,oldlogit,posterior.amax(-1,keepdim=True)),-1)
        oldcorrection=8.*self.admit120(f).tanh()
        entropy=-(posterior*posterior.clamp_min(1e-30).log()).sum(-1,keepdim=True)/math.log(max(ids.shape[1],2))
        # Normalize by actual valid length, not batch padding.
        entropy=entropy*math.log(max(ids.shape[1],2))/valid.sum(-1,keepdim=True).clamp_min(2).to(entropy.dtype).log()
        top=posterior.topk(min(2,ids.shape[1]),dim=-1).values
        gap=top[:,:1]-top[:,-1:]
        return torch.cat((f,oldcorrection,entropy,gap),-1)

    def suppression122(self,f):
        return self.scale122*self.calibrate122(f).sigmoid()

    def start120(self,anchor,path,ids,valid,keys,mask,q,lex=None):
        latent=self.start119(anchor,path,ids,q)
        mass=path.sum(-1,keepdim=True)
        logaddr=(path/mass.clamp_min(1e-30)).clamp_min(1e-30).log().masked_fill(~valid,-torch.inf)
        logit=self.entry119(self.entry_features119(anchor,path,ids,q))
        if self.scale122==0.:return latent,logaddr,logit,torch.zeros_like(path)
        f=self.features122(anchor,path,ids,valid,keys,mask,q)
        # Only suppress a fraction of the original latent-process prior;
        # never move probability between source positions.
        keep=1.-self.suppression122(f)
        return latent*keep.double(),logaddr,logit,torch.zeros_like(path)

def selftest():
    torch.set_num_threads(2);torch.manual_seed(12201)
    parent=Chat119().eval().requires_grad_(False);parent.scale119=1.
    model=Chat122().eval().requires_grad_(False)
    missing=model.load_state_dict(parent.state_dict(),strict=False)
    assert not missing.unexpected_keys and all('120' in n or '122' in n for n in missing.missing_keys)
    rows=[(b'User: My label is abcxyz.\nAssistant: OK.\nUser: Recall it.\nAssistant: ',b'abcxyz'+bytes([EOT]),'',''),
          (b'User: Return red.\nAssistant: ',b'red'+bytes([EOT]),'','')]
    x,y,p=batch(rows)
    with torch.no_grad():
        old=parent(x,p);assert torch.equal(model(x,p),old)
        for prompt,answer,*_ in rows:
            a,aa,q=parent.prefill(prompt);s,sa,r=model.prefill(prompt)
            np.testing.assert_array_equal(q,r)
            for byte in answer:
                a,q=parent.advance(a,aa,byte);s,r=model.advance(s,sa,byte)
                np.testing.assert_array_equal(q,r)
        model.scale122=1.
        z=model(x,p);probs=z.double().softmax(-1)
        assert torch.equal(z[1],old[1])
        assert torch.isfinite(probs).all()
        torch.testing.assert_close(probs.sum(-1),torch.ones_like(probs[...,0]))
        for i,(prompt,answer,*_) in enumerate(rows):
            s,sa,q=model.prefill(prompt);a,aa,r=parent.prefill(prompt)
            assert float(s[1].sum())<=float(a[1].sum())+1e-12
            if i==0:
                torch.testing.assert_close(s[1]/s[1].sum(),a[1]/a[1].sum())
            for j,byte in enumerate(answer):
                np.testing.assert_allclose(q,probs[i,len(prompt)-1+j].numpy(),rtol=1e-4,atol=1e-6)
                before=s[1].clone()
                s1,q1=model.advance(s,sa,byte);s2,q2=model.advance(s,sa,byte)
                assert torch.equal(s[1],before) and torch.equal(s1[1],s2[1])
                np.testing.assert_array_equal(q1,q2);s,q=s1,q1
        model.scale122=0.;assert torch.equal(model(x,p),old)
    model.scale122=1.;model.calibrate122.requires_grad_(True)
    with torch.no_grad():model.calibrate122[-1].weight.normal_(0,.02)
    loss=F.cross_entropy(model(x,p).transpose(1,2),y,ignore_index=-100);loss.backward()
    for n,w in model.named_parameters():
        if '122' in n:assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0,n
        else:assert w.grad is None,n
    print('v122 exact v119 rollback, fixed source posterior, suppression monotonicity, causal rollout and isolated gradients passed',flush=True)
if __name__=='__main__':selftest()
