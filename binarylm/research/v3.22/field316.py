"""Joint hierarchical object predictions inside the inherited six-bank field."""
from field315 import ObjectField
from hierarchy316 import Hierarchy
from objects315 import Objects
class HierarchicalField(ObjectField):
 def __init__(self,width=64,mode='resonance_local',kind='base'):
  super().__init__(width,mode,kind)
  if kind in ('joint_hier','joint_reset','joint_linked'):self.objects=Hierarchy(mode='reset' if kind=='joint_reset' else ('linked' if kind=='joint_linked' else 'hier'))
  elif kind=='joint_flat16':self.objects=Objects(k=16)
