"""v117: persistent source trajectory on accepted response bytes.

No target bytes, word segmentation, or answer extraction at inference.
An initial contextual position distribution survives only paths compatible
with the generated prefix, then moves forward without wrapping. A learned
gate combines the surviving copy law with the entire inherited byte law.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import EOT,batch
from field116 import Chat116

class Chat117(Chat116):
    def __init__(self):
        super().__init__()
        self.gate117=nn.Sequential(nn.Linear(263,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.gate117[-1].weight)
        nn.init.constant_(self.gate117[-1].bias,-2.)
        self.scale116=1.
        self.scale117=0.

    def start117(self,anchor,mem):
        if len(mem)!=7:return torch.zeros_like(mem[2],dtype=anchor.dtype)
        addr=self.address103(anchor[:,None],anchor,mem[:6]).squeeze(1)
        delta=self.delta116(mem[4],mem[3],mem[6])
        mass=1.-addr.softmax(-1)[:,-1:]
        pos=(addr[:,:-1]+delta).softmax(-1)*mass
        return pos*mem[5][2]

    @staticmethod
    def move117(path,ids,valid,byte):
        match=path*(ids==byte[:,None])
        return F.pad(match[:,:-1],(1,0))*valid

    @staticmethod
    def read117(path,ids,q,h):
        mass=path.sum(-1,keepdim=True)
        raw=torch.zeros_like(q).scatter_add(-1,ids,path.to(q.dtype))
        copy=raw/mass.to(q.dtype).clamp_min(1e-30)
        overlap=(q*copy).sum(-1,keepdim=True)
        entropy=-(copy*copy.clamp_min(1e-30).log()).sum(-1,keepdim=True)
        feats=torch.cat((h,torch.cat((mass, (mass+1e-8).log()/20.,
                  copy.amax(-1,keepdim=True),entropy/5.54517744448,
                  overlap,q.amax(-1,keepdim=True),q[:,EOT:EOT+1]),-1).to(h.dtype)),-1)
        return copy,feats,mass

    def mix117(self,q,copy,features,mass):
        weight=self.scale117*.98*self.gate117(features).sigmoid()*(mass/(mass+.001))
        return (1-weight)*q+weight*copy

    def forward(self,x,plen):
        logits=super().forward(x,plen)
        if self.scale117==0.:return logits
        h,_=self.gru(self.embed(x))
        anchor=h[torch.arange(len(x),device=x.device),plen-1]
        mem=self.memory(h,x,plen);path=self.start117(anchor,mem)
        if not bool((path>0).any()):return logits
        # Work in response-relative coordinates; prompt and padding never
        # update the trajectory before the first accepted response byte.
        q=logits.double().softmax(-1)
        out=logits.clone()
        row=torch.arange(len(x),device=x.device)
        for j in range(x.shape[1]-int(plen.min())):
            at=plen+j;ok=at<x.shape[1];at=at.clamp_max(x.shape[1]-1)
            nextpath=self.move117(path,mem[2],mem[3],x[row,at])
            path=torch.where(ok[:,None],nextpath,path)
            prob=q[row,at];copy,features,mass=self.read117(path,mem[2],prob,h[row,at])
            new=self.mix117(prob,copy,features,mass)
            corrected=logits[row,at]+(new.clamp_min(1e-30).log()-prob.clamp_min(1e-30).log()).to(logits.dtype)
            out[row,at]=torch.where(ok[:,None]&(mass>0),corrected,out[row,at])
        return out

    def prefill(self,prompt):
        s,a,q=super().prefill(prompt)
        if self.scale117==0.:return s,a,q
        anchor,mem=a
        return (s,self.start117(anchor,mem)),a,q

    def advance(self,state,anchor,b):
        if self.scale117==0.:return super().advance(state,anchor,b)
        old,path=state;a,mem=anchor
        new,q=super().advance(old,anchor,b)
        path=self.move117(path,mem[2],mem[3],torch.tensor([b],device=path.device))
        if not bool((path>0).any()):return (new,path),q
        p=torch.as_tensor(q,device=path.device)[None]
        copy,f,m=self.read117(path,mem[2],p,new[0][-1])
        mixed=self.mix117(p,copy,f,m)[0].detach().cpu().numpy()
        return (new,path),mixed/mixed.sum()

def selftest():
    torch.set_num_threads(2);torch.manual_seed(11701)
    parent=Chat116().eval().requires_grad_(False);parent.scale116=1.
    model=Chat117().eval().requires_grad_(False)
    missing=model.load_state_dict(parent.state_dict(),strict=False)
    assert not missing.unexpected_keys and all('117' in n for n in missing.missing_keys)
    rows=[(b'User: My code is abcxyz.\nAssistant: OK.\nUser: Recall the code.\nAssistant: ',b'abcxyz'+bytes([EOT]),'',''),
          (b'User: Return red.\nAssistant: ',b'red'+bytes([EOT]),'','')]
    x,y,p=batch(rows)
    with torch.no_grad():
        assert torch.equal(model(x,p),parent(x,p))
        model.scale117=1.
        z=model(x,p);old=parent(x,p);prob=z.double().softmax(-1)
        assert torch.equal(z[1],old[1])
        assert torch.equal(z[0,:p[0]],old[0,:p[0]])
        assert not torch.equal(z[0,p[0]:],old[0,p[0]:])
        assert torch.isfinite(prob).all()
        torch.testing.assert_close(prob.sum(-1),torch.ones_like(prob[...,0]))
        for i,(prompt,answer,*_) in enumerate(rows):
            s,a,q=model.prefill(prompt);t,b,r=parent.prefill(prompt)
            np.testing.assert_array_equal(q,r)
            for j,byte in enumerate(answer):
                np.testing.assert_allclose(q,prob[i,len(prompt)-1+j].numpy(),rtol=6e-5,atol=8e-7)
                if i==1:np.testing.assert_array_equal(q,r)
                path=s[1].clone()
                s1,q1=model.advance(s,a,byte);s2,q2=model.advance(s,a,byte)
                assert torch.equal(s[1],path) and torch.equal(s1[1],s2[1])
                np.testing.assert_array_equal(q1,q2)
                s,q=s1,q1;t,r=parent.advance(t,b,byte)
        changed=x.clone();cut=int(p[0])+2;changed[0,cut:]=202
        torch.testing.assert_close(model(changed,p)[0,:cut],z[0,:cut])
    model.gate117.requires_grad_(True)
    # Nonzero final layer is needed to check gradients in both layers.
    with torch.no_grad():model.gate117[-1].weight.normal_(0,.02)
    loss=F.cross_entropy(model(x,p).transpose(1,2),y,ignore_index=-100)
    loss.backward()
    for n,w in model.named_parameters():
        if '117' in n:assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0,n
        else:assert w.grad is None,n
    ids=torch.tensor([[1,2,1,3]]);valid=torch.ones_like(ids,dtype=torch.bool)
    path=torch.tensor([[.2,.3,.4,.1]])
    moved=model.move117(path,ids,valid,torch.tensor([1]))
    torch.testing.assert_close(moved,torch.tensor([[0.,.2,0.,.4]]))
    moved=model.move117(moved,ids,valid,torch.tensor([3]))
    assert moved.sum()==0
    print('v117 persistent source transport: exact disabled and first-byte parity, causal isolation, no wrapping, transactional rollback and isolated gradients passed',flush=True)
if __name__=='__main__':selftest()
