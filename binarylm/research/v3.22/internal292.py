import math
import torch
from torch import nn
import torch.nn.functional as F
from model import Bank
from bit_lattice import codes,tree
class InternalCore(nn.Module):
 def __init__(self,d=64,internal='base'):
  mode='tied'
  super().__init__();assert d%4==0;self.mode='dense' if mode=='dense_tied' else 'corrective_local' if mode=='tied_local' else 'corrective' if mode.startswith(('tree','tied')) else mode;self.readout=mode;self.internal=internal;self.inp=nn.Linear(8,d);self.local=nn.Conv1d(d,d,5,groups=d);self.banks=nn.ModuleList([Bank(d) for _ in range(6)]);self.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,256))
 def forward(self,x,s=None,features=None):
  z=self.inp(((x[...,None]>>torch.arange(8,device=x.device))&1).float()*2-1)
  if self.readout.startswith('tied') or self.readout=='dense_tied':
   ix=(x*73+19)%256 if self.readout=='tied_permuted' else x
   proto=F.embedding(ix,self.out[1].weight)*self.out[1].in_features**.5
   z=z+proto
  old,bs=(None,[None]*6) if s is None else s;old=z.new_zeros(z.shape[0],4,z.shape[-1]) if old is None else old;cat=torch.cat((old,z),1);h=z+self.local(cat.transpose(1,2)).transpose(1,2);states=[];levels=[]
  f=None if features is None else F.linear(features,self.inp.weight)*.5
  for i,(b,t) in enumerate(zip(self.banks,bs)):
   if self.internal.startswith('closure') and i>0:
    # Predicted sensory prototypes become an executable internal query.
    law=self.out(h).float().softmax(-1)
    proto=self.out[1].weight
    if self.internal=='closure_wrong':proto=proto[(torch.arange(256,device=h.device)*73+19)%256]
    feedback=(law@proto-proto.mean(0))*self.out[1].in_features**.5
    if self.internal=='closure_local' and i!=5:feedback=feedback*0
    u=h+feedback.to(h.dtype);v,t=b(u,t,self.mode);h=h+(v-u)
   elif f is None or self.internal=='base':h,t=b(h,t,self.mode)
   elif self.internal=='inject':h,t=b(h+f,t,self.mode);h=h-f
   else:
    u=h*(1+.25*f.tanh());v,t=b(u,t,self.mode);h=h+(v-u)
   states.append(t);levels.append(h)
  if self.readout.startswith('tree'):
   # A complete binary probability tree over the next byte (MSB-first).
   # No target byte or prefix is used by the neural banks.
   law=h.new_zeros(*h.shape[:-1],1).float();mapping=[0,0,1,2,3,4,5,5]
   if self.readout=='tree_reverse':mapping=mapping[::-1]
   if self.readout in ('tree_final','tree_lsb'):mapping=[5]*8
   for dep,bank in enumerate(mapping):
    lo,hi=2**dep-1,2**(dep+1)-1
    context=(levels[bank]+h)*.5 if self.readout=='tree_mix' else levels[bank]
    t=F.linear(self.out[0](context),self.out[1].weight[lo:hi],self.out[1].bias[lo:hi]).float()
    law=(law.unsqueeze(-1)+torch.stack((F.logsigmoid(-t),F.logsigmoid(t)),dim=-1)).flatten(-2)
   if self.readout=='tree_lsb':
    ix=torch.arange(256,device=x.device);rev=sum(((ix>>i)&1)<<(7-i) for i in range(8));law=law[...,rev]
   output=law
  elif self.readout=='tied_cosine':
   context=self.out[0](h);prototype=F.normalize(self.out[1].weight,dim=-1)
   output=F.linear(context,prototype,self.out[1].bias)
  else:output=self.out(h)
  self.local_loss=None
  if self.internal in ('local_all','local_final') and self.training and x.shape[1]>1:
   # Train bank-level next-group predictive laws with the shared head.
   # The target is subsequent sensory experience, never a forward input.
   hs=levels if self.internal=='local_all' else levels[-1:]
   self.local_loss=sum(F.cross_entropy(self.out(a[:,:-1]).reshape(-1,256),x[:,1:].reshape(-1)) for a in hs)/(8*len(hs))
  return output,(cat[:,-4:],states)
class InternalLattice(nn.Module):
    def __init__(self,width=48,mode='base',window=128):
        super().__init__(); self.core=InternalCore(width,mode); self.mode='lattice_aux';mode=self.mode;self.window=window
        self.scales=(4,) if mode=='nibble' else (8,) if mode in ('lattice','lattice_aux','uniform','oracle','hmm','hmm_aux','hmm_slow') else (4,8)
    def forward(self,x,s=None,features=None,oracle=None):
        B,T=x.shape;assert T%8==0;dev=x.device
        tail,states,hist=(None,None,None) if s is None else s
        if tail is None:tail=x.new_zeros(B,8)
        w=torch.cat((tail,x),1).unfold(1,8,1);past=codes(w[:,:T]);current=codes(w[:,1:]);nexttail=x[:,-8:]
        states=[(None,None)]*len(self.scales) if states is None else states;newstates=[];predictions=[];prior=[]
        for k,(bs,last) in zip(self.scales,states):
            groups=(current & (2**k-1)).reshape(B,T//k,k).transpose(1,2)
            if k==4:groups=groups*17 # same shared 256 prototypes, deterministic 4-bit address encoding
            f=None if features is None else features.reshape(B,T//k,k,8).transpose(1,2).reshape(B*k,T//k,8)
            z,bs=self.core(groups.reshape(B*k,T//k),bs,f);z=z.reshape(B,k,T//k,256).float()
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

def make_features(c):
 a=c[..., [1,2,4,8,12,16,24,32],:];return ((a[...,1]+1).log()-(a[...,0]+1).log()).clamp(-6,6)/3
