"""v125: rarity-weighted relational graph and three-way source mixture.

Preserve the complete v124 signed field and v119 latent generation law.
Generic token equality edges are weighted by their frequency in the history;
learned directional graph transport propagates query evidence along neighboring
tokens. All source positions remain eligible. No reference parsing at inference.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from field96 import EOT,batch
from field124 import Chat124,tokenize124

class Chat125(Chat124):
    def __init__(self):
        super().__init__()
        self.qweight125=nn.Linear(128,1,bias=False)
        self.hkey125=nn.Linear(128,64)
        self.qkey125=nn.Linear(128,64)
        self.node125=nn.Linear(391,128)
        self.edge125=nn.ModuleList([nn.Conv1d(128,128,5,padding=2),
                                    nn.Conv1d(128,128,5,padding=4,dilation=2),
                                    nn.Conv1d(128,128,5,padding=8,dilation=4)])
        self.norm125=nn.ModuleList([nn.LayerNorm(128) for _ in range(3)])
        self.byte125=nn.Sequential(nn.Linear(164,64),nn.GELU(),nn.Linear(64,1,bias=False))
        self.choose125=nn.Sequential(nn.Linear(140,64),nn.GELU(),nn.Linear(64,3))
        nn.init.normal_(self.choose125[-1].weight,std=.001)
        with torch.no_grad():self.choose125[-1].bias.copy_(torch.tensor([0.,2.,-1.]))
        self.scale124=1.
        self.scale125=0.

    def graph125(self,ids,valid,t):
        h=self.encode124(t['hb'],t['hm'],t['hv'],self.hist124)
        q=self.encode124(t['qb'],t['qm'],t['qv'],self.ask124)
        eq=t['equal'].float()
        count=eq.sum(1)
        qweight=(self.qweight125(q).squeeze(-1)-count.clamp_min(1.).log()).masked_fill(~t['qv'],-torch.inf).softmax(-1)
        rare=(eq*qweight[:,None]).sum(-1)
        exact=eq.any(-1).float()
        scores=(self.hkey125(h).tanh()@self.qkey125(q).tanh().transpose(-1,-2))/8.
        att=(scores+2.*eq+qweight.clamp_min(1e-30).log()[:,None]).masked_fill(~t['qv'][:,None],-torch.inf).softmax(-1)
        read=att@q
        pool=(q*qweight[...,None]).sum(1)
        pos=torch.arange(h.shape[1],device=ids.device)[None].expand(len(ids),-1)
        rel=pos/t['hv'].sum(-1,keepdim=True).clamp_min(1)
        # The graph sees direction, exact lexical evidence, and relative
        # position independently of stored value identity.
        L=rare.shape[1];idx=torch.arange(L,device=ids.device)
        def shift(k):
            at=idx+k
            return rare[:,at.clamp(0,L-1)]*((at>=0)&(at<L))
        extras=torch.stack((rare,exact,shift(-2),shift(2),shift(-4),shift(4),rel),-1)
        node=self.node125(torch.cat((h,read,h*read,extras),-1)).tanh()
        vm=t['hv'][...,None]
        for conv,norm in zip(self.edge125,self.norm125):
            msg=conv((node*vm).transpose(1,2)).transpose(1,2)
            node=norm(node+F.gelu(msg))*vm
        ix=t['byte_map']
        local=node.gather(1,ix[...,None].expand(-1,-1,128))
        off=t['offset']
        start=torch.cat((torch.ones_like(ids[:,:1],dtype=torch.bool),ids[:,:-1]==32),-1)
        matched=rare.gather(-1,ix)[...,None]
        feat=torch.cat((local,self.embed124(ids),off,(off>0).float(),start[...,None].float(),matched),-1)
        energy=self.byte125(feat).squeeze(-1)
        return energy.masked_fill(~(t['history']&valid),-torch.inf),pool,rare.amax(-1,keepdim=True)

    def adjust125(self,latent,keys,ids,valid,t):
        # Both inherited probability distributions remain independently
        # available to the learned selector, rather than overwriting either.
        signed,_,_=super().adjust124(latent,keys,ids,valid,t)
        history=t['history']&valid
        old=latent[:,:-1]
        mass=(old*history).sum(-1,keepdim=True)
        p=old*history/mass.clamp_min(1e-300)
        s=signed[:,:-1]*history/mass.clamp_min(1e-300)
        energy,pool,rare=self.graph125(ids,valid,t)
        g=energy.double().softmax(-1)
        ent=lambda a:-(a*a.clamp_min(1e-300).log()).sum(-1,keepdim=True)/6.
        f=torch.cat((pool,torch.cat((mass,p.amax(-1,keepdim=True),s.amax(-1,keepdim=True),g.amax(-1,keepdim=True),
            ent(p),ent(s),ent(g),(p*s).sum(-1,keepdim=True),(p*g).sum(-1,keepdim=True),(s*g).sum(-1,keepdim=True),
            rare.double(),t['qv'].sum(-1,keepdim=True).double()/32.),-1).float()),-1)
        weights=self.choose125(f).double().softmax(-1)
        mixture=weights[:,:1]*p+weights[:,1:2]*s+weights[:,2:3]*g
        combined=torch.where(history,mass*mixture,old)
        combined=torch.where(t['active']&(mass>0),combined,old)
        path=torch.cat((combined,latent[:,-1:]),-1)
        return path,g,weights

    def adjust124(self,latent,keys,ids,valid,t):
        if self.scale125==0.:return super().adjust124(latent,keys,ids,valid,t)
        path,g,w=self.adjust125(latent,keys,ids,valid,t)
        if self.scale125!=1.:
            old,_,_=super().adjust124(latent,keys,ids,valid,t)
            path=(1.-self.scale125)*old+self.scale125*path
        return path,g,w[:,2:3]

def selftest():
    torch.set_num_threads(2);torch.manual_seed(12501)
    parent=Chat124().eval().requires_grad_(False);parent.scale124=1.
    model=Chat125().eval().requires_grad_(False)
    missing=model.load_state_dict(parent.state_dict(),strict=False)
    assert not missing.unexpected_keys and all('125' in n for n in missing.missing_keys)
    rows=[(b'User: Alpha is abcxyz. Beta is pqrstu.\nAssistant: OK.\nUser: Recall beta.\nAssistant: ',b'pqrstu'+bytes([EOT]),'',''),
          (b'User: Return red.\nAssistant: ',b'red'+bytes([EOT]),'','')]
    x,y,p=batch(rows)
    with torch.no_grad():
        old=parent(x,p);assert torch.equal(model(x,p),old)
        model.scale125=1.;z=model(x,p);prob=z.double().softmax(-1)
        assert torch.equal(z[1],old[1]) and not torch.equal(z[0,p[0]-1],old[0,p[0]-1])
        assert torch.isfinite(prob).all()
        torch.testing.assert_close(prob.sum(-1),torch.ones_like(prob[...,0]))
        for i,(prompt,answer,*_) in enumerate(rows):
            s,a,q=model.prefill(prompt);t,b,r=parent.prefill(prompt)
            torch.testing.assert_close(s[1].sum(-1),t[1].sum(-1))
            for j,byte in enumerate(answer):
                np.testing.assert_allclose(q,prob[i,len(prompt)-1+j].numpy(),rtol=1e-4,atol=1e-6)
                previous=s[1].clone()
                s1,q1=model.advance(s,a,byte);s2,q2=model.advance(s,a,byte)
                assert torch.equal(previous,s[1]) and torch.equal(s1[1],s2[1])
                np.testing.assert_array_equal(q1,q2);s,q=s1,q1
        changed=x.clone();cut=int(p[0])+2;changed[0,cut:]=201
        torch.testing.assert_close(model(changed,p)[0,:cut],z[0,:cut])
        model.scale125=0.;assert torch.equal(model(x,p),old)
    model.scale125=1.
    for n,w in model.named_parameters():w.requires_grad_('125' in n)
    loss=F.cross_entropy(model(x,p).transpose(1,2),y,ignore_index=-100);loss.backward()
    for n,w in model.named_parameters():
        if '125' in n:assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum()>0,n
        else:assert w.grad is None,n
    print('v125: exact v124 rollback, normalized three-way relation law, preserved latent mass, causal rollout and isolated gradients passed',flush=True)
if __name__=='__main__':selftest()
