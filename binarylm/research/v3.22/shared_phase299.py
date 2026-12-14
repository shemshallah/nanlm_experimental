"""Share corrective operators across phase alignments without extra token work.
Eight forecasts remain; g streams process the T groups in chronological order,
with g=8 exact parent layout, g=1 a fully shared overlapping-group field.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from internal292 import InternalCore
from bit_lattice import codes,tree
from relational299 import fixed

MODES=('phase8','phase4','phase2','phase1','phase1clock','phase1clockwrite')
class SharedPhaseLattice(nn.Module):
    def __init__(self,width=48,mode='phase8',rank=4,window=128):
        super().__init__();self.g=int(mode[5]);assert mode in MODES;self.rank=rank;self.window=window;self.core=InternalCore(width,'base')
        if 'clock' in mode:
            for bank in self.core.banks:
                bank.relational_clock=self.g/8
                if 'write' in mode:bank.relational_write_beta=1-(1-.5)**(self.g/8)
    def forward(self,x,s=None):
        B,T=x.shape;g=self.g;H=8;J=8//g;assert T%8==0;dev=x.device
        raw,tail,bs,last,hist,prevkeys=(None,)*6 if s is None else s
        if raw is None:raw=x.new_zeros(B,8)
        z,sign,raw=fixed(x,raw,'relative1')
        if tail is None:tail=x.new_zeros(B,8)
        w=torch.cat((tail,z),1).unfold(1,8,1);past=codes(w[:,:T]);cur=codes(w[:,1:]);tail=z[:,-8:].clone()
        groups=cur.reshape(B,T//g,g).transpose(1,2).reshape(B*g,T//g)
        levels=[]
        def _capture_bank_output(module, inputs, output):
            levels.append(output[0])
        hooks=[bank.register_forward_hook(_capture_bank_output) for bank in self.core.banks]
        try:
            logits,bs=self.core(groups,bs)
        finally:
            for hook in hooks:
                hook.remove()
        logits=logits.reshape(B,g,T//g,256).float()
        if last is None:last=logits.new_zeros(B,g,J,256)
        all_logits=torch.cat((last,logits),2);table=tree(all_logits)
        p=torch.arange(H,device=dev)[:,None];t=torch.arange(T,device=dev)[None,:];dep=(t-p-1)%H;lane=(p%g);gi=(t-dep-1-lane)//g+J
        ni=(2**dep-1)[None]+(past[:,None,:]&((2**dep-1)[None]))
        phase=table[torch.arange(B,device=dev)[:,None,None],lane[None],gi[None],ni]
        obs=phase.gather(-1,z[:,None,:,None].expand(-1,H,-1,-1)).squeeze(-1)
        if hist is None:hist=obs.new_zeros(B,H,self.window)
        joined=torch.cat((hist,obs),-1);cs=F.pad(joined.cumsum(-1),(1,0));score=cs[...,self.window:self.window+T]-cs[...,:T]
        base=phase.new_full((1,H,1),-math.log(H));post=F.log_softmax(score+base,1);post=torch.logaddexp(post+math.log(.99),base+math.log(.01))
        n=torch.logsumexp(phase+post[...,None],1)
        # JEPA39: k is differentiable for JEPA; recurrent prevkeys remain detached.
        features=[];new=[];r=self.rank
        for i,h in enumerate(levels):
            ix=torch.arange(r,device=dev)*h.shape[-1]//r
            h=F.layer_norm(h.float(),(h.shape[-1],))[...,ix].reshape(B,g,T//g,r)
            old=h.new_zeros(B,g,J,r) if prevkeys is None else prevkeys[i]
            cat=torch.cat((old,h),2)
            v=cat[torch.arange(B,device=dev)[:,None,None],lane[None],gi[None]]
            features.append((v*post.exp()[...,None]).sum(1))
            new.append(cat[:,:,-J:].detach().clone())
        a=torch.cat(features,-1);b=a*a.roll(r,-1)
        k=F.normalize(torch.cat((F.normalize(a,dim=-1),F.normalize(b,dim=-1),
                                  torch.ones_like(a[...,:1])*.5),-1),dim=-1)
        ix=torch.arange(r,device=dev)*h.shape[-1]//r
                h=F.layer_norm(h.float(),(h.shape[-1],))[...,ix].reshape(B,g,T//g,r)
                old=h.new_zeros(B,g,J,r) if prevkeys is None else prevkeys[i];cat=torch.cat((old,h),2)
                v=cat[torch.arange(B,device=dev)[:,None,None],lane[None],gi[None]]
                features.append((v*post.exp()[...,None]).sum(1));new.append(cat[:,:,-J:].detach().clone())
            a=torch.cat(features,-1);b=a*a.roll(r,-1);k=F.normalize(torch.cat((F.normalize(a,dim=-1),F.normalize(b,dim=-1),torch.ones_like(a[...,:1])*.5),-1),dim=-1)
        ix=torch.arange(2,device=dev)[None,None,:]^sign[...,None]
        return n.gather(-1,ix),(raw,tail,bs,all_logits[:,:,-J:].clone(),joined[:,:,-self.window:].clone(),new),(post,phase.gather(-1,ix[:,None].expand(-1,H,-1,-1))),k
