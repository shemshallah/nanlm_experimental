"""Block-parallel causal corrective memory on every directed bank pair.
Source keys at group t predict destination values at group t+1. At read t,
only pairs with observed destination group strictly before t are written.
"""
import torch
import torch.nn.functional as F

def edge_field(keys,values,state=None,decay=.99,beta=.5):
 # keys, values [B,T,6,R]; result [B,T,destination,source,R]
 B,T,H,R=keys.shape;k=keys.transpose(1,2).float();v=values.transpose(1,2).float()
 if state is None:
  pk=k.new_zeros(B,H,1,R);pq=pk.clone();pv=pk.clone();m=k.new_zeros(B,H,H,R,R)
 else:pk,pq,pv,m=state
 q=torch.cat((pk,k[:,:,:-1]),2);wk=torch.cat((pq,q[:,:,:-1]),2);wv=torch.cat((pv,v[:,:,:-1]),2)
 # broadcast over destinations and sources
 wk=wk[:,None];q2=q[:,None];wv=wv[:,:,None]
 t=torch.arange(T,device=k.device);dt=t[:,None]-t[None,:];w=decay**dt.clamp_min(0);p=decay**(t+1)
 gram=(wk@wk.transpose(-1,-2))*w;L=torch.eye(T,device=k.device)+beta*gram.tril(-1)
 rhs=beta*(wv-(wk@m)*p[None,None,None,:,None]);err=torch.linalg.solve_triangular(L,rhs,upper=False,unitriangular=True)
 out=((q2@wk.transpose(-1,-2))*w*(dt>=0))@err+(q2@m)*p[None,None,None,:,None]
 tail=decay**(T-1-t);m=m*p[-1]+wk.transpose(-1,-2)@(err*tail[None,None,None,:,None])
 return out.permute(0,3,1,2,4),(k[:,:,-1:].clone(),q[:,:,-1:].clone(),v[:,:,-1:].clone(),m)
