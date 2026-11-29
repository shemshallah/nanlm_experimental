"""v123: counterfactual history-source bias removal.

Estimate a query-independent prior by replaying the identical conversation
history under two fixed neutral requests. Subtract a bounded fraction of
its log density, preserving total historical source mass, the original
free-process prior, all nonhistory addresses and the learned stop law.
Only protocol framing is parsed; no target or answer extraction.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import EOT,batch
from field122 import Chat122

NEUTRAL=(b'User: Recall the information.\nAssistant: ',
         b'User: What did I tell you?\nAssistant: ')

class Chat123(Chat122):
    def __init__(self):
        super().__init__()
        self.scale122=0.
        self.scale123=0.
        self.fixed123=None
        self.gain123=nn.Linear(6,1)
        nn.init.zeros_(self.gain123.weight)
        nn.init.constant_(self.gain123.bias,-2.)
        # Safe only while inherited tensors are frozen, as in this experiment.
        self.cache123=None

    @torch.no_grad()
    def neutral123(self,ids,valid):
        prior=torch.zeros_like(ids,dtype=self.embed.weight.dtype)
        history=torch.zeros_like(valid)
        active=torch.zeros((len(ids),1),dtype=torch.bool,device=ids.device)
        for i,n in enumerate(valid.sum(-1).detach().cpu().tolist()):
            raw=bytes(ids[i,:n].detach().cpu().tolist())
            cut=raw.rfind(b'\nUser: ')
            if cut<0:
                history[i,:n]=True;prior[i,:n]=1./n
                continue
            prefix=raw[:cut+1];k=len(prefix)
            history[i,:k]=True;active[i]=True
            saved=None if self.cache123 is None else self.cache123.get(prefix)
            if saved is None:
                pp=[]
                for suffix in NEUTRAL:
                    p=prefix+suffix
                    x=torch.tensor(list(p),dtype=torch.long,device=ids.device)[None]
                    h,_=self.gru(self.embed(x));anchor=h[:,-1]
                    mem=self.memory(h,x,torch.tensor([len(p)],device=x.device))
                    path=self.start117(anchor,mem)[0,:k]
                    pp.append(path/path.sum().clamp_min(1e-30))
                # Uniform floor limits amplification of very rare addresses.
                saved=.95*torch.stack(pp).mean(0)+.05/k
                saved=saved/saved.sum()
                if self.cache123 is not None:
                    if len(self.cache123)>=2048:self.cache123.clear()
                    self.cache123[prefix]=saved.detach().cpu()
            prior[i,:k]=saved.to(prior.device)
        return prior,history,active

    def features123(self,latent,prior,history):
        p=latent[:,:-1].float()
        mass=(p*history).sum(-1,keepdim=True)
        a=p*history/mass.clamp_min(1e-30)
        b=prior
        ent=lambda z:-(z*z.clamp_min(1e-30).log()).sum(-1,keepdim=True)
        length=history.sum(-1,keepdim=True).clamp_min(2).float().log()
        m=.5*(a+b)
        js=(ent(m)-.5*(ent(a)+ent(b))).clamp_min(0.)/math.log(2.)
        return torch.cat((mass,ent(a)/length,ent(b)/length,
                          js,a.amax(-1,keepdim=True),b.amax(-1,keepdim=True)),-1)

    def strength123(self,features):
        if self.fixed123 is not None:return torch.full_like(features[:,:1],self.fixed123)*self.scale123
        return 2.*self.scale123*self.gain123(features).sigmoid()

    def adjust123(self,latent,prior,history,active):
        old=latent[:,:-1]
        feat=self.features123(latent,prior,history)
        strength=self.strength123(feat).double()
        mass=(old*history).sum(-1,keepdim=True)
        # The centering by uniform density does not change the normalized
        # result; clipping limits extreme rare-position amplification.
        count=history.sum(-1,keepdim=True).clamp_min(1)
        bias=(prior.double()*count).clamp_min(1e-30).log().clamp(-4.,4.)
        logw=(old.clamp_min(1e-300).log()-strength*bias).masked_fill(~history,-torch.inf)
        corrected=logw.softmax(-1)*mass
        revised=torch.where(history,corrected,old)
        revised=torch.where(active & (mass>0),revised,old)
        return torch.cat((revised,latent[:,-1:]),-1)

    def start120(self,anchor,path,ids,valid,keys,mask,q,lex=None):
        latent,addr,logit,delta=super().start120(anchor,path,ids,valid,keys,mask,q,lex)
        if self.scale123==0.:return latent,addr,logit,delta
        prior,history,active=self.neutral123(ids,valid)
        adjusted=self.adjust123(latent,prior,history,active)
        return adjusted,addr,logit,delta

def selftest():
    torch.set_num_threads(2);torch.manual_seed(12301)
    parent=Chat122().eval().requires_grad_(False);parent.scale122=0.
    model=Chat123().eval().requires_grad_(False)
    missing=model.load_state_dict(parent.state_dict(),strict=False)
    assert not missing.unexpected_keys and set(missing.missing_keys)=={'gain123.weight','gain123.bias'}
    rows=[(b'User: Alpha is abcxyz. Beta is pqrstu.\nAssistant: OK.\nUser: Recall beta.\nAssistant: ',b'pqrstu'+bytes([EOT]),'',''),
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
        model.scale123=1.;model.fixed123=1.
        z=model(x,p);prob=z.double().softmax(-1)
        assert torch.equal(z[1],old[1]) and not torch.equal(z[0,p[0]-1],old[0,p[0]-1])
        assert torch.isfinite(prob).all()
        torch.testing.assert_close(prob.sum(-1),torch.ones_like(prob[...,0]))
        for i,(prompt,answer,*_) in enumerate(rows):
            s,sa,q=model.prefill(prompt);a,aa,r=parent.prefill(prompt)
            prior,history,active=model.neutral123(sa[1][2],sa[1][3])
            torch.testing.assert_close(s[1].sum(-1),a[1].sum(-1))
            assert torch.equal(s[1][:,:-1][~history],a[1][:,:-1][~history])
            for j,byte in enumerate(answer):
                np.testing.assert_allclose(q,prob[i,len(prompt)-1+j].numpy(),rtol=1e-4,atol=1e-6)
                before=s[1].clone()
                s1,q1=model.advance(s,sa,byte);s2,q2=model.advance(s,sa,byte)
                assert torch.equal(s[1],before) and torch.equal(s1[1],s2[1])
                np.testing.assert_array_equal(q1,q2);s,q=s1,q1
        changed=x.clone();cut=int(p[0])+2;changed[0,cut:]=201
        torch.testing.assert_close(model(changed,p)[0,:cut],z[0,:cut])
        model.scale123=0.;assert torch.equal(model(x,p),old)
    model.scale123=1.;model.fixed123=None;model.gain123.requires_grad_(True)
    loss=F.cross_entropy(model(x,p).transpose(1,2),y,ignore_index=-100);loss.backward()
    for n,w in model.named_parameters():
        if '123' in n:assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0,n
        else:assert w.grad is None,n
    print('v123: exact rollback, preserved entry and nonhistory mass, normalized causal rollout, transactional state and isolated gain gradients passed',flush=True)
if __name__=='__main__':selftest()
