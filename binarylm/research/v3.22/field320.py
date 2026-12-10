from field319 import ManifoldField
from growth320 import Growing,lift,priority
import torch
class GrowthField(ManifoldField):
 def __init__(self,width=64,mode='resonance_local',kind='base'):
  super().__init__(width,mode,kind)
  if kind.startswith('joint_growth'):
   self.objects=Growing(32 if kind=='joint_growth_fixed32' else 8)
 def expand(self,x,s,opt,target,routing='random',random_selection=False):
  old=self.objects;n=target-old.rank
  idx=(torch.randperm(old.rank,device=x.device) if random_selection else priority(old,x).argsort(descending=True))[:n]
  new,parent,w=old.split(idx,routing=routing)
  for group in opt.param_groups:
   ids={id(p) for p in old.parameters()}
   if any(id(p) in ids for p in group['params']):
    for p in old.parameters():opt.state.pop(p,None)
    group['params']=[p for p in group['params'] if id(p) not in ids]+list(new.parameters())
  self.objects=new
  if s is not None:s=(s[0],lift(s[1],parent,w),s[2])
  return s
