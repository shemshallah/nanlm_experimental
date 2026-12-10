from field315 import ObjectField
from closure318 import Closure
class ClosureField(ObjectField):
 def __init__(self,width=64,mode='resonance_local',kind='base'):
  super().__init__(width,mode,kind)
  if kind.startswith('joint_closure'):
   self.objects=Closure(H=5 if kind in ('joint_closure_long','joint_closure_aux') else 3,mode={'joint_closure':'closed','joint_closure_free':'free','joint_closure_relaxed':'relaxed','joint_closure_long':'closed','joint_closure_aux':'closed'}[kind])
