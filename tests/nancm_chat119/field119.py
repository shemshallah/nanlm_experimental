"""v119: normalized latent source / free-generation mixture.

A source path emits a byte or a learned terminal symbol. Its posterior is
updated by Bayes after each accepted byte. The free path emits through the
entire inherited v118 language model. No reference, regex/value extraction,
forced length, or answer insertion at inference. The source path's end
sentinel is explicit; there is no cyclic address wrapping.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import EOT,batch
from field118 import Chat118

class Chat119(Chat118):
    def __init__(self):
        super().__init__()
        self.entry119=nn.Sequential(nn.Linear(260,48),nn.GELU(),nn.Linear(48,1))
        self.stop119=nn.Sequential(nn.Linear(128,48),nn.GELU(),nn.Linear(48,1))
        self.local119=nn.Embedding(256,16)
        nn.init.zeros_(self.entry119[-1].weight)
        nn.init.constant_(self.entry119[-1].bias,-2.)
        nn.init.zeros_(self.stop119[-1].weight)
        nn.init.constant_(self.stop119[-1].bias,-2.)
        self.scale118=1.
        self.scale119=0.

    def entry_features119(self,anchor,path,ids,q):
        mass=path.sum(-1,keepdim=True)
        p=path/mass.clamp_min(1e-30)
        copy=torch.zeros_like(q).scatter_add(-1,ids,p.to(q.dtype))
        return torch.cat((anchor,torch.cat((mass,p.amax(-1,keepdim=True),
            (copy*q).sum(-1,keepdim=True),q.amax(-1,keepdim=True)),-1).to(anchor.dtype)),-1)

    def start119(self,anchor,path,ids,q):
        mass=path.sum(-1,keepdim=True)
        # Retain the inherited null-address mass as an informative feature,
        # not as a hard upper bound on a separately learned mixture prior.
        prior=self.scale119*.995*self.entry119(self.entry_features119(anchor,path,ids,q)).sigmoid()
        prior=prior*(mass>0)
        return torch.cat((prior*path/mass.clamp_min(1e-30),torch.zeros_like(prior)),-1).double()

    def hazards119(self,keys,ids,valid):
        # A position describes the next available source byte. Neighboring
        # characters inform learned release, with no hard word-boundary rule.
        prev=F.pad(ids[:,:-1],(1,0))
        f=torch.cat((keys,self.local119(prev),self.local119(ids)),-1)
        return self.stop119(f).squeeze(-1).sigmoid().double()*valid

    @staticmethod
    def law119(q,path,ids,hazard):
        source=path[:,:-1]
        active=path.sum(-1,keepdim=True)
        copy=torch.zeros_like(q).scatter_add(-1,ids,source*(1-hazard))
        terminal=(source*hazard).sum(-1)+path[:,-1]
        copy=copy+F.one_hot(torch.full_like(ids[:,0],EOT),256).to(q.dtype)*terminal[:,None]
        return (1-active).clamp_min(0.)*q+copy

    @staticmethod
    def update119(path,ids,valid,hazard,byte,prob):
        # Joint mass of emitting the accepted byte and advancing the source.
        joint=path[:,:-1]*(1-hazard)*(ids==byte[:,None])
        joint=joint*(byte[:,None]!=EOT)
        next_valid=F.pad(valid[:,1:],(0,1),value=False)
        moved=F.pad(joint[:,:-1],(1,0))*valid
        end=(joint*~next_valid).sum(-1,keepdim=True)
        return torch.cat((moved,end),-1)/prob.clamp_min(1e-30)

    def prefill(self,prompt):
        old,a,q=super().prefill(prompt)
        if self.scale119==0.:return old,a,q
        anchor,mem=a
        prob=torch.as_tensor(q,device=anchor.device)[None]
        path=self.start119(anchor,self.start117(anchor,mem),mem[2],prob)
        hazard=self.hazards119(mem[4],mem[2],mem[3])
        mixed=self.law119(prob,path,mem[2],torch.zeros_like(hazard))
        return (old,path,hazard,True,mixed),a,mixed[0].detach().cpu().numpy()

    def advance(self,state,anchor,b):
        if self.scale119==0.:return super().advance(state,anchor,b)
        old,path,hazard,first,previous=state
        a,mem=anchor;ids,valid=mem[2],mem[3]
        hz=torch.zeros_like(hazard) if first else hazard
        byte=torch.tensor([b],device=path.device)
        path=self.update119(path,ids,valid,hz,byte,previous.gather(-1,byte[:,None]))
        new,q=super().advance(old,anchor,b)
        prob=torch.as_tensor(q,device=path.device)[None]
        mixed=self.law119(prob,path,ids,hazard)
        return (new,path,hazard,False,mixed),mixed[0].detach().cpu().numpy()

    def forward(self,x,plen):
        old=super().forward(x,plen)
        if self.scale119==0.:return old
        h,_=self.gru(self.embed(x));row=torch.arange(len(x),device=x.device)
        anchor=h[row,plen-1];mem=self.memory(h,x,plen)
        q=old.double().softmax(-1);first=q[row,plen-1]
        path=self.start119(anchor,self.start117(anchor,mem),mem[2],first)
        if not bool((path>0).any()):return old
        hazard=self.hazards119(mem[4],mem[2],mem[3])
        out=old.clone()
        for j in range(x.shape[1]-int(plen.min())+1):
            at=plen-1+j;ok=at<x.shape[1];at=at.clamp_max(x.shape[1]-1)
            prob=q[row,at];hz=torch.zeros_like(hazard) if j==0 else hazard
            mixed=self.law119(prob,path,mem[2],hz)
            adjusted=old[row,at]+(mixed.clamp_min(1e-30).log()-prob.clamp_min(1e-30).log()).to(old.dtype)
            out[row,at]=torch.where(ok[:,None]&(path.sum(-1,keepdim=True)>0),adjusted,out[row,at])
            nxt=(at+1).clamp_max(x.shape[1]-1)
            byte=x[row,nxt];likelihood=mixed.gather(-1,byte[:,None])
            updated=self.update119(path,mem[2],mem[3],hz,byte,likelihood)
            path=torch.where((ok&(at+1<x.shape[1]))[:,None],updated,path)
        return out

def selftest():
    torch.set_num_threads(2);torch.manual_seed(11901)
    parent=Chat118().eval().requires_grad_(False);parent.scale118=1.
    model=Chat119().eval().requires_grad_(False)
    missing=model.load_state_dict(parent.state_dict(),strict=False)
    assert not missing.unexpected_keys and all('119' in n for n in missing.missing_keys)
    rows=[(b'User: My label is abcxyz.\nAssistant: OK.\nUser: Recall it.\nAssistant: ',b'abcxyz'+bytes([EOT]),'',''),
          (b'User: Return red.\nAssistant: ',b'red'+bytes([EOT]),'','')]
    x,y,p=batch(rows)
    with torch.no_grad():
        old=parent(x,p);assert torch.equal(model(x,p),old)
        model.scale119=1.
        z=model(x,p);prob=z.double().softmax(-1)
        assert torch.equal(z[1],old[1])
        assert not torch.equal(z[0,p[0]-1],old[0,p[0]-1])
        assert torch.isfinite(prob).all()
        torch.testing.assert_close(prob.sum(-1),torch.ones_like(prob[...,0]))
        for i,(prompt,answer,*_) in enumerate(rows):
            s,a,q=model.prefill(prompt)
            for j,byte in enumerate(answer):
                np.testing.assert_allclose(q,prob[i,len(prompt)-1+j].numpy(),rtol=1e-4,atol=1e-6)
                assert abs(q.sum()-1.)<1e-10
                assert 0<=float(s[1].sum())<=1.000001
                before=s[1].clone()
                s1,q1=model.advance(s,a,byte);s2,q2=model.advance(s,a,byte)
                assert torch.equal(s[1],before) and torch.equal(s1[1],s2[1])
                np.testing.assert_array_equal(q1,q2);s,q=s1,q1
        changed=x.clone();cut=int(p[0])+2;changed[0,cut:]=201
        torch.testing.assert_close(model(changed,p)[0,:cut],z[0,:cut])
        model.scale119=0.;assert torch.equal(model(x,p),old)
        # End-of-prompt source paths move to an explicit EOT sentinel.
        path=torch.tensor([[0.,.5,0.]],dtype=torch.double)
        ids=torch.tensor([[97,98]]);valid=torch.ones_like(ids,dtype=torch.bool)
        hz=torch.zeros_like(ids,dtype=torch.double);q=torch.full((1,256),1/256,dtype=torch.double)
        law=model.law119(q,path,ids,hz)
        nxt=model.update119(path,ids,valid,hz,torch.tensor([98]),law[:,98:99])
        assert nxt[0,-1]>0 and nxt[0,:-1].sum()==0
        assert model.law119(q,nxt,ids,hz)[0,EOT]>.99
    model.scale119=1.
    for n,w in model.named_parameters():w.requires_grad_('119' in n)
    with torch.no_grad():
        model.entry119[-1].weight.normal_(0,.02)
        model.stop119[-1].weight.normal_(0,.02)
    loss=F.cross_entropy(model(x,p).transpose(1,2),y,ignore_index=-100)
    loss.backward()
    for n,w in model.named_parameters():
        if '119' in n:assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0,n
        else:assert w.grad is None,n
    print('v119: exact rollback, single-turn isolation, normalized latent source Bayes update, terminal sentinel, causal batch/rollout parity and isolated gradients passed',flush=True)
if __name__=='__main__':selftest()
