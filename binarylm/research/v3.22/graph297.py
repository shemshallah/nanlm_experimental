"""Six-bank causal graph. Delayed reverse edges use a scout sweep with separate state."""
import torch
from torch import nn
import torch.nn.functional as F
from internal292 import InternalCore
from symbiotic294_base import SymbioticLattice
from edge297 import edge_field
class GraphCore(InternalCore):
 def __init__(self,d,policy='base',rank=8):
  super().__init__(d,'base');self.policy=policy;self.edge=nn.Parameter(torch.zeros(6,6));self.qedge=nn.Linear(d,rank,bias=False);self.kedge=nn.Linear(d,rank,bias=False);self.feedback=nn.Parameter(torch.full((6,),.2));self.last_routes=None
 def route(self,i,h,src,policy,ids=None):
  if not src:return h,None
  x=torch.stack(src,-2);ids=list(range(len(src))) if ids is None else ids
  scores=self.edge[i,ids].expand(*x.shape[:-2],len(src))
  if policy in ('dynamic','wrong','cycle'):
   q=F.normalize(self.qedge(h).float(),dim=-1);keys=F.normalize(self.kedge(x).float(),dim=-1)
   if policy=='wrong':keys=keys.roll(1,dims=-2)
   scores=scores+2*(q.unsqueeze(-2)*keys).sum(-1)
  w=scores.softmax(-1);msg=(w[...,None]*F.layer_norm(x,(x.shape[-1],))).sum(-2)
  return h+self.feedback[i].tanh()*msg.to(h.dtype),w
 def forward(self,x,s=None,features=None):
  if self.policy=='base':return super().forward(x,s,features)
  z=self.inp(((x[...,None]>>torch.arange(8,device=x.device))&1).float()*2-1)+F.embedding(x,self.out[1].weight)*self.out[1].in_features**.5
  old,bs,scout_states,scout_tail,es=(None,[None]*6,[None]*6,None,None) if s is None else s
  if old is None:old=z.new_zeros(z.shape[0],4,z.shape[-1])
  cat=torch.cat((old,z),1);h0=z+self.local(cat.transpose(1,2)).transpose(1,2)
  cycle=self.policy.startswith(('cycle','edge'));delayed=[];newscout=[];newtail=[];scout_inc=[]
  if cycle:
   h=h0
   for i,(b,t) in enumerate(zip(self.banks,scout_states)):
    v,t=b.forward(h,t,self.mode);inc=v-h;h=v;newscout.append(t);scout_inc.append(inc)
    prev=torch.zeros_like(inc[:,:1]) if scout_tail is None else scout_tail[i]
    delayed.append(torch.cat((prev,inc[:,:-1]),1));newtail.append(inc[:,-1:].clone())
  if self.policy.startswith('edge'):
   stack=torch.stack(scout_inc,2);keys=F.normalize(self.kedge(stack).float(),dim=-1);vals=F.normalize(self.qedge(stack).float(),dim=-1)
   if self.policy=='edge_wrong':vals=vals.roll(1,2)
   em,es=edge_field(keys,vals,es)
   em=F.linear(em,self.qedge.weight.T)
  h=h0;increments=[];states=[];routes=[]
  for i,(b,t) in enumerate(zip(self.banks,bs)):
   if cycle:
    if self.policy.startswith('edge'):
     msgs=list(em[:,:,i].unbind(2));u,w=self.route(i,h,msgs,'cycle')
    elif self.policy=='cycle_self':u,w=self.route(i,h,[delayed[i]],'fixed',[i])
    elif self.policy=='cycle_fixed':u,w=self.route(i,h,delayed,'fixed')
    else:u,w=self.route(i,h,delayed,'cycle')
   else:u,w=self.route(i,h,increments,self.policy)
   v,t=b(u,t,self.mode);inc=v-u;h=h+inc;increments.append(inc);states.append(t)
   if w is not None:routes.append(w.detach().mean((0,1)))
  self.last_routes=routes
  return self.out(h),(cat[:,-4:],states,newscout,newtail if cycle else None,es)
class GraphLattice(SymbioticLattice):
 def __init__(self,width=48,rank=8,policy='base'):
  super().__init__(width,rank,learn_keys=True)
  parent=self.core;new=GraphCore(width,policy);new.load_state_dict(parent.state_dict(),strict=False);self.core=new
