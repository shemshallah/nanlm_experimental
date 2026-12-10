"""Shared-weight phase lattice at two sensory scales. No segmentation labels."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from model import Model,detach
from bit_lattice import codes,tree

def phase_filter(observed, prior, base, hazard):
    # Column-stochastic fixed-share transitions followed by causal likelihood updates.
    # Parallel prefix products, normalized by scalar factors (posterior invariant).
    B,H,T=observed.shape
    b=base.exp().reshape(H)
    transition=(1-hazard)*torch.eye(H,device=observed.device)+hazard*b[:,None]
    a=transition[None,None]*observed.transpose(1,2).exp().unsqueeze(-2)
    a=a/a.sum((-1,-2),keepdim=True).clamp_min(1e-20)
    stride=1
    while stride<T:
        v=a[:,stride:]@a[:,:-stride]
        v=v/v.sum((-1,-2),keepdim=True).clamp_min(1e-20)
        a=torch.cat((a[:,:stride],v),1);stride*=2
    pred=(a@prior[:,None,:,None]).squeeze(-1)
    pred=pred/pred.sum(-1,keepdim=True).clamp_min(1e-20)
    return torch.cat((prior[:,None],pred[:,:-1]),1).transpose(1,2).clamp_min(1e-20).log(),pred[:,-1]

class MultiLattice(nn.Module):
    def __init__(self,width=48,mode='multiscale',window=128):
        super().__init__(); self.core=Model(width,'tied'); self.mode=mode;self.window=window
        self.scales=(4,) if mode=='nibble' else (8,) if mode in ('lattice','lattice_aux','uniform','oracle','hmm','hmm_aux','hmm_slow') else (4,8)
    def forward(self,x,s=None,oracle=None):
        B,T=x.shape;assert T%8==0;dev=x.device
        tail,states,hist=(None,None,None) if s is None else s
        if tail is None:tail=x.new_zeros(B,8)
        w=torch.cat((tail,x),1).unfold(1,8,1);past=codes(w[:,:T]);current=codes(w[:,1:]);nexttail=x[:,-8:]
        states=[(None,None)]*len(self.scales) if states is None else states;newstates=[];predictions=[];prior=[]
        for k,(bs,last) in zip(self.scales,states):
            groups=(current & (2**k-1)).reshape(B,T//k,k).transpose(1,2)
            if k==4:groups=groups*17 # same shared 256 prototypes, deterministic 4-bit address encoding
            z,bs=self.core(groups.reshape(B*k,T//k),bs);z=z.reshape(B,k,T//k,256).float()
            if last is None:last=z.new_zeros(B,k,1,256)
            # First k bits of a complete categorical law. k=4 marginalizes remaining bits.
            table=tree(torch.cat((last,z),2))
            p=torch.arange(k,device=dev)[:,None]; t=torch.arange(T,device=dev)[None,:];dep=(t-p-1)%k;gi=(t-p+k-1)//k
            ni=(2**dep-1)[None]+(past[:,None,:]&((2**dep-1)[None]))
            phase_lp=table[torch.arange(B,device=dev)[:,None,None],torch.arange(k,device=dev)[None,:,None],gi[None],ni]
            predictions.append(phase_lp);newstates.append((bs,z[:,:,-1:]));prior.extend([-math.log(k*len(self.scales))]*k)
        phase_lp=torch.cat(predictions,1);H=phase_lp.shape[1];base=phase_lp.new_tensor(prior)[None,:,None]
        observed=phase_lp.gather(-1,x[:,None,:,None].expand(-1,H,-1,-1)).squeeze(-1)
        if self.mode.startswith('hmm'):
            if hist is None:hist=base.exp().reshape(1,H).expand(B,H)
            post,hist=phase_filter(observed,hist,base,.003 if self.mode=='hmm_slow' else .02)
            lp=torch.logsumexp(phase_lp+post[...,None],1)
            return lp,(nexttail,newstates,hist),(post,phase_lp)
        if hist is None:hist=observed.new_zeros(B,H,self.window)
        joined=torch.cat((hist,observed),-1);cs=F.pad(joined.cumsum(-1),(1,0));score=cs[...,self.window:self.window+T]-cs[...,:T]
        post=F.log_softmax(score+base,1)
        if self.mode in ('uniform','multiscale_uniform'):post=base.expand_as(post)
        elif self.mode=='oracle':
            assert oracle is not None;post=torch.full_like(post,-torch.inf).scatter(1,oracle[:,None,None].expand(-1,1,T),0.)
        else:post=torch.logaddexp(post+math.log(.99),base+math.log(.01))
        lp=torch.logsumexp(phase_lp+post[...,None],1)
        return lp,(nexttail,newstates,joined[:,:,-self.window:]),(post,phase_lp)
