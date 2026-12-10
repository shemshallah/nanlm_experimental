import torch
from torch import nn
import torch.nn.functional as F
class Bank(nn.Module):
 def __init__(self,d):
  super().__init__();self.norm=nn.LayerNorm(d);self.qkv=nn.Linear(d,3*d,bias=False);self.o=nn.Linear(d,d,bias=False);self.g=nn.Linear(d,d);self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
 def forward(self,x,s,mode):
  B,T,D=x.shape;H,K=4,D//4;a=self.norm(x);q,k,v=self.qkv(a).reshape(B,T,3,H,K).permute(2,0,3,1,4).unbind(0);pk,pv,m,n=(None,)*4 if s is None else s
  if mode=='dense':
   oldk=k[:,:,:0] if m is None else m;oldv=v[:,:,:0] if n is None else n;kk=torch.cat((oldk,k),2);vv=torch.cat((oldv,v),2);dt=oldk.shape[2]+torch.arange(T,device=x.device)[:,None]-torch.arange(kk.shape[2],device=x.device)[None,:];r=F.scaled_dot_product_attention(q,kk,vv,attn_mask=(dt>=0)&(dt<512));s=(k[:,:,-1:],v[:,:,-1:],kk[:,:,-512:],vv[:,:,-512:])
  elif mode in ('corrective','corrective_delta','corrective_local','hybrid','adaptive','recursive','adaptive_recursive','nonlinear','joint','joint_nonlinear','innovation','attentive','attentive_innovation'):
   q=F.normalize(q.float(),dim=-1);k=k.float();v=v.float();valid=torch.ones(B,1,T,1,device=x.device)
   if mode!='corrective_local':
    if pk is None:valid[:,:,0]=0
    wk=torch.cat((torch.zeros_like(k[:,:,:1]) if pk is None else pk,k[:,:,:-1]),2);prior=torch.cat((torch.zeros_like(v[:,:,:1]) if pv is None else pv,v[:,:,:-1]),2);wv=v-prior if mode=='corrective_delta' else v
   else:wk=k;wv=v
   # Two local and two transition heads in hybrid; other modes are transitions.
   if mode=='hybrid':
    mask=(torch.arange(H,device=x.device)<2)[None,:,None,None];wk=torch.where(mask,k,wk);valid=torch.where(mask,torch.ones_like(valid),valid)
   # Shared operator over immediate and lagged addresses; grow dynamic state, not weights.
   if mode in ('joint','joint_nonlinear'):
    wk=torch.cat([F.normalize(k,dim=-1),F.normalize(wk,dim=-1)*valid],-1);q=torch.cat([q,q],-1);valid=torch.ones_like(valid)
   if mode in ('nonlinear','joint_nonlinear'):
    def lift(t):return torch.cat([F.normalize(t,dim=-1),F.normalize(t*t.roll(1,-1),dim=-1)],-1)
    wk=lift(wk);q=lift(q)
   lags=getattr(self,'relation_lags',None)
   if lags is not None:
    assert mode=='corrective'
    span=max(lags);history=k[:,:,:0] if pk is None else pk
    available=history.shape[2]
    padded=torch.cat((k.new_zeros(B,H,span-available,K),history,k),2)
    wk=torch.stack([padded[:,i,span-lag:span-lag+T] for i,lag in enumerate(lags)],1)
    valid=(torch.arange(T,device=x.device)[None,:]+available>=torch.tensor(lags,device=x.device)[:,None])[None,:,:,None].to(k.dtype)
    blend=getattr(self,'relation_blend',None)
    if blend is not None:
     near=padded[:,:,span-1:span-1+T]
     # A single operator can bind both adjacent and longer-range contexts.
     if blend=='adaptive':
      mix=torch.sigmoid(self.g(a).float().reshape(B,T,H,K).transpose(1,2).mean(-1,keepdim=True))
     else:mix=float(blend)
     wk=(1-mix)*F.normalize(near,dim=-1)+mix*F.normalize(wk,dim=-1)*valid
     valid=(torch.arange(T,device=x.device)+available>=1)[None,None,:,None].to(k.dtype)
    wv=v
    next_keys=torch.cat((history,k),2)[:,:,-span:].clone()
   # Context-selected temporal write addresses: all candidates strictly precede t.
   temporal=getattr(self,'temporal_policy',None)
   if temporal is not None:
    assert mode=='corrective'
    ds=getattr(self,'temporal_lags',(1,2,4,8,16,32));span=max(ds)
    history=k[:,:,:0] if pk is None else pk;available=history.shape[2]
    padded=torch.cat((k.new_zeros(B,H,span-available,K),history,k),2)
    mask=(torch.arange(T,device=x.device)[:,None]+available>=torch.tensor(ds,device=x.device)[None,:])[None,None,:,:]
    if temporal=='uniform_fast':
     # Normalize once, accumulate shifted views. No T x lag x width activation.
     normalized=F.normalize(padded,dim=-1)
     wk=sum(normalized[:,:,span-d:span-d+T] for d in ds)/mask.sum(-1,keepdim=True).clamp_min(1)
    else:
     candidates=torch.stack([padded[:,:,span-d:span-d+T] for d in ds],-2)
     candidates=F.normalize(candidates,dim=-1)
     score=(q.unsqueeze(-2)*candidates).sum(-1)*4.
     if temporal in ('uniform','split','splitdup'):score=score*0
     if temporal=='anti':score=-score
     if temporal=='fixed':score=score*0-torch.tensor(ds,device=x.device).float().log()[None,None,None,:]
     score=score.masked_fill(~mask,-1e4)
     weight=score.softmax(-1)*mask
     wk=(candidates*weight[...,None]).sum(-2)
     if temporal in ('split','splitdup'):
      # Two separable temporal address subspaces share one learned value law.
      if temporal=='splitdup':near=far=wk
      else:
       mid=len(ds)//2
       near=(candidates[...,:mid,:]*mask[...,:mid,None]).sum(-2)
       far=(candidates[...,mid:,:]*mask[...,mid:,None]).sum(-2)
      wk=torch.cat((F.normalize(near,dim=-1),F.normalize(far,dim=-1)),-1)
      q=torch.cat((q,q),-1)
    valid=mask.any(-1,keepdim=True).to(k.dtype);wv=v
    next_keys=torch.cat((history,k),2)[:,:,-span:].clone()
   wk=F.normalize(wk,dim=-1)*valid;q=F.normalize(q,dim=-1)
   decay=torch.tensor([.90,.99,.999,.9999],device=x.device);dt=torch.arange(T,device=x.device)[:,None]-torch.arange(T,device=x.device)[None,:]
   beta=q.new_full((B,H,T,1),getattr(self,"relational_write_beta",.5))
   logd=(decay.log()*getattr(self,"relational_clock",1.) )[None,:,None].expand(B,H,T)
   if mode in ('adaptive','adaptive_recursive'):
    gate=self.g(a).float().reshape(B,T,H,K).transpose(1,2)
    beta=torch.sigmoid(gate[...,:K//2].mean(-1,keepdim=True)*3)
    logd=logd*torch.exp(gate[...,K//2:].mean(-1).tanh()*3)
   cs=logd.cumsum(-1);p=cs.exp();w=(cs.unsqueeze(-1)-cs.unsqueeze(-2)).clamp_max(0).exp()
   if m is None:m=q.new_zeros(B,H,q.shape[-1],K)
   gram=(wk@wk.transpose(-1,-2))*w;L=torch.eye(T,device=x.device)+beta*gram.tril(-1);rhs=beta*(wv-(wk@m)*p[...,None])*valid;err=torch.linalg.solve_triangular(L,rhs,upper=False,unitriangular=True)
   def read(query):return ((query@wk.transpose(-1,-2))*w*(dt>=0))@err+(query@m)*p[...,None]
   r=read(q)
   if mode in ('recursive','adaptive_recursive'):
    # A memory output is itself a query: apply the same experienced operator twice.
    rq=F.normalize(q+F.normalize(r,dim=-1),dim=-1);r=(r+read(rq))*.5
   if mode in ('innovation','attentive_innovation'):
    # Expose the observed-state prediction error to the residual computational stream.
    r=r+err
   if mode in ('attentive','attentive_innovation'):
    # High-resolution local execution and slow associative learning share the bank.
    oldk,oldv=(k[:,:,:0],v[:,:,:0]) if n is None else n
    kk=torch.cat((oldk,k[:,:2]),2) if n is not None else k[:,:2]
    vv=torch.cat((oldv,v[:,:2]),2) if n is not None else v[:,:2]
    dtlocal=kk.shape[2]-T+torch.arange(T,device=x.device)[:,None]-torch.arange(kk.shape[2],device=x.device)[None,:]
    local=F.scaled_dot_product_attention(q[:,:2],kk,vv,attn_mask=(dtlocal>=0)&(dtlocal<64))
    r=torch.cat((local,r[:,2:]),1);n=(kk[:,:,-63:],vv[:,:,-63:])
   else:n=None
   tail=(cs[:,:,-1:]-cs).exp();m=m*p[:,:,-1,None,None]+wk.transpose(-1,-2)@(err*tail[...,None]);s=(next_keys if lags is not None or temporal is not None else k[:,:,-1:],v[:,:,-1:],m,n)
  else:
   q=F.elu(q.float())+1;k=k.float();v=v.float();wk=k;wv=v;valid=torch.ones(B,1,T,1,device=x.device)
   if mode in ('transition','delta'):
    if pk is None:valid[:,:,0]=0
    wk=torch.cat((torch.zeros_like(k[:,:,:1]) if pk is None else pk,k[:,:,:-1]),2);prior=torch.cat((torch.zeros_like(v[:,:,:1]) if pv is None else pv,v[:,:,:-1]),2);wv=v if mode=='transition' else v-prior
   wk=(F.elu(wk)+1)*valid;decay=torch.tensor([.90,.99,.999,.9999],device=x.device);dt=torch.arange(T,device=x.device)[:,None]-torch.arange(T,device=x.device)[None,:];w=decay[:,None,None]**dt.clamp_min(0)*(dt>=0);p=decay[:,None]**torch.arange(1,T+1,device=x.device)
   if m is None:m=q.new_zeros(B,H,K,K);n=q.new_zeros(B,H,K)
   sim=(q@wk.transpose(-1,-2))*w;r=(sim@wv+(q@m)*p[None,:,:,None])/(sim.sum(-1,keepdim=True)+(q*n[:,:,None,:]).sum(-1,keepdim=True)*p[None,:,:,None]).clamp_min(1e-6);tail=decay[:,None]**torch.arange(T-1,-1,-1,device=x.device);m=m*p[None,:,-1,None,None]+wk.transpose(-1,-2)@(wv*tail[None,:,:,None]);n=n*p[None,:,-1,None]+(wk*tail[None,:,:,None]).sum(2);s=(k[:,:,-1:],v[:,:,-1:],m,n)
  y=x+torch.sigmoid(self.g(a))*self.o(r.transpose(1,2).reshape(B,T,D).to(x.dtype));return y+self.ff(y),s
class Model(nn.Module):
 def __init__(self,d=64,mode='transition'):
  super().__init__();assert d%4==0;self.mode='dense' if mode=='dense_tied' else 'corrective_local' if mode=='tied_local' else 'corrective' if mode.startswith(('tree','tied')) else mode;self.readout=mode;self.inp=nn.Linear(8,d);self.local=nn.Conv1d(d,d,5,groups=d);self.banks=nn.ModuleList([Bank(d) for _ in range(6)]);self.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,256))
 def forward(self,x,s=None):
  z=self.inp(((x[...,None]>>torch.arange(8,device=x.device))&1).float()*2-1)
  if self.readout.startswith('tied') or self.readout=='dense_tied':
   ix=(x*73+19)%256 if self.readout=='tied_permuted' else x
   proto=F.embedding(ix,self.out[1].weight)*self.out[1].in_features**.5
   z=z+proto
  old,bs=(None,[None]*6) if s is None else s;old=z.new_zeros(z.shape[0],4,z.shape[-1]) if old is None else old;cat=torch.cat((old,z),1);h=z+self.local(cat.transpose(1,2)).transpose(1,2);states=[];levels=[]
  for b,t in zip(self.banks,bs):h,t=b(h,t,self.mode);states.append(t);levels.append(h)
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
  return output,(cat[:,-4:],states)
def detach(x):
 if torch.is_tensor(x):return x.detach()
 if isinstance(x,tuple):return tuple(map(detach,x))
 if isinstance(x,list):return list(map(detach,x))
 return x
