from field318 import ClosureField
from manifold319 import Manifold
class ManifoldField(ClosureField):
 def __init__(self,width=64,mode='resonance_local',kind='base'):
  super().__init__(width,mode,kind)
  if kind.startswith('joint_manifold'):
   self.objects=Manifold(rank=64 if kind.endswith('64') else 32 if kind.endswith('32') else 16,mode='anchorprob' if 'prob' in kind else 'anchor' if 'anchor' in kind else 'random' if kind.endswith('random') else 'emission' if kind.endswith('emission') else 'shift')
