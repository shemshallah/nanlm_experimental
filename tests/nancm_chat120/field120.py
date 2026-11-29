"""v120: counterfactual source selection and admission in the v119 latent law.
Train new source energy and entry correction, not a separate answer decoder.
The inherited stop hazard and Bayesian update are unmodified.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import EOT,batch
from field118 import Chat118,lexical118
from field119 import Chat119

class Chat120(Chat119):
    def __init__(self):
        super().__init__()
        self.conv120=nn.Conv1d(96,64,9,padding=4)
        self.query120=nn.Linear(96,64)
        self.key120=nn.Linear(96,64)
        self.read120=nn.Sequential(nn.Linear(206,96),nn.GELU(),nn.Linear(96,1))
        self.admit120=nn.Sequential(nn.Linear(358,64),nn.GELU(),nn.Linear(64,1))
        for layer in (self.read120[-1],self.admit120[-1]):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)
        self.scale119=1.
        self.scale120=0.

    def features120(self,keys,ids,valid,mask,lex=None):
        if lex is None:lex=lexical118(ids,valid,mask)
        src=self.conv120((keys*valid[...,None]).transpose(1,2)).transpose(1,2).tanh()
        query=self.query120(keys).tanh()
        k=self.key120(keys).tanh()
        match=(k@query.transpose(-1,-2)/8.).masked_fill(~mask[:,None],-torch.inf)
        context=match.softmax(-1)@query
        pos=torch.arange(ids.shape[1],device=ids.device,dtype=keys.dtype)[None].expand(len(ids),-1)
        length=valid.sum(-1,keepdim=True).clamp_min(1).to(keys.dtype)
        start=mask.to(torch.int64).argmax(-1,keepdim=True).to(keys.dtype)
        f=torch.cat((src,context,src*context,lex.to(keys.dtype),(pos/length)[...,None],((pos-start)/length)[...,None]),-1)
        return f

    def start120(self,anchor,path,ids,valid,keys,mask,q,lex=None):
        mass=path.sum(-1,keepdim=True)
        active=mass>0
        delta=8.*self.read120(self.features120(keys,ids,valid,mask,lex)).squeeze(-1).tanh()
        logpath=path.clamp_min(1e-30).log().masked_fill(~valid,-torch.inf)
        logaddr=F.log_softmax(logpath+self.scale120*delta,-1)
        posterior=logaddr.exp()
        newpath=posterior*mass
        oldlogit=self.entry119(self.entry_features119(anchor,path,ids,q))
        question=(keys*mask[...,None]).sum(1)/mask.sum(-1,keepdim=True).clamp_min(1)
        newfeatures=self.entry_features119(anchor,newpath,ids,q)
        f=torch.cat((newfeatures,question,oldlogit,posterior.amax(-1,keepdim=True)),-1)
        logit=oldlogit+self.scale120*8.*self.admit120(f).tanh()
        prior=self.scale119*.995*logit.sigmoid()*active
        latent=torch.cat((prior*posterior,torch.zeros_like(prior)),-1).double()
        return latent,logaddr,logit,delta

    def prefill(self,prompt):
        if self.scale120==0.:return super().prefill(prompt)
        old,a,q=Chat118.prefill(self,prompt)
        
        anchor,mem=a
        prob=torch.as_tensor(q,device=anchor.device)[None]
        path=self.start120(anchor,self.start117(anchor,mem),mem[2],mem[3],mem[4],mem[6],prob)[0]
        hazard=self.hazards119(mem[4],mem[2],mem[3])
        mixed=self.law119(prob,path,mem[2],torch.zeros_like(hazard))
        return (old,path,hazard,True,mixed),a,mixed[0].detach().cpu().numpy()

    def forward(self,x,plen):
        if self.scale120==0.:return super().forward(x,plen)
        old=Chat118.forward(self,x,plen)
        
        h,_=self.gru(self.embed(x));row=torch.arange(len(x),device=x.device)
        anchor=h[row,plen-1];mem=self.memory(h,x,plen)
        q=old.double().softmax(-1);first=q[row,plen-1]
        path=self.start120(anchor,self.start117(anchor,mem),mem[2],mem[3],mem[4],mem[6],first)[0]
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
    torch.set_num_threads(2);torch.manual_seed(12001)
    parent=Chat119().eval().requires_grad_(False);parent.scale119=1.
    model=Chat120().eval().requires_grad_(False)
    missing=model.load_state_dict(parent.state_dict(),strict=False)
    assert not missing.unexpected_keys and all('120' in n for n in missing.missing_keys)
    rows=[(b'User: Alpha is abcxyz. Beta is pqrstu.\nAssistant: OK.\nUser: Recall beta.\nAssistant: ',b'pqrstu'+bytes([EOT]),'',''),
          (b'User: Return red.\nAssistant: ',b'red'+bytes([EOT]),'','')]
    x,y,p=batch(rows)
    with torch.no_grad():
        old=parent(x,p);assert torch.equal(model(x,p),old)
        model.scale120=1.
        model.read120[-1].weight.normal_(0,.02);model.admit120[-1].weight.normal_(0,.02)
        z=model(x,p);probs=z.double().softmax(-1)
        assert torch.equal(z[1],old[1]) and not torch.equal(z[0,p[0]-1],old[0,p[0]-1])
        assert torch.isfinite(probs).all()
        torch.testing.assert_close(probs.sum(-1),torch.ones_like(probs[...,0]))
        for i,(prompt,answer,*_) in enumerate(rows):
            state,a,q=model.prefill(prompt)
            for j,b in enumerate(answer):
                np.testing.assert_allclose(q,probs[i,len(prompt)-1+j].numpy(),rtol=1e-4,atol=1e-6)
                before=state[1].clone()
                s1,q1=model.advance(state,a,b);s2,q2=model.advance(state,a,b)
                assert torch.equal(state[1],before) and torch.equal(s1[1],s2[1])
                np.testing.assert_array_equal(q1,q2);state,q=s1,q1
        changed=x.clone();cut=int(p[0])+2;changed[0,cut:]=201
        torch.testing.assert_close(model(changed,p)[0,:cut],z[0,:cut])
        model.scale120=0.;assert torch.equal(model(x,p),old)
    model.scale120=1.
    for n,w in model.named_parameters():w.requires_grad_('120' in n)
    loss=F.cross_entropy(model(x,p).transpose(1,2),y,ignore_index=-100);loss.backward()
    for n,w in model.named_parameters():
        if '120' in n:assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0,n
        else:assert w.grad is None,n
    print('v120: exact rollback, single-turn isolation, normalized latent law and causal rollout, transactional state and isolated gradients passed',flush=True)
if __name__=='__main__':selftest()
