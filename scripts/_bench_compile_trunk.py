import time,torch,numpy as np,torch.nn.functional as F
import binarylm.notokenlm_gen55_native as nt
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
B,max_pad=4,528; dev='cuda'
pv=torch.randn(B,max_pad,cfg['d'],device=dev,requires_grad=True); pd=torch.zeros(B,max_pad,dtype=torch.long,device=dev); val=torch.ones(B,max_pad,dtype=torch.bool,device=dev)
def fb():
 global pv
 if pv.grad is not None: pv.grad=None
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  y=m._trunk_batch(pv,pd,val,single_doc=True)
 y.sum().backward()
fb(); torch.cuda.synchronize(); t=time.monotonic(); fb(); torch.cuda.synchronize(); print('EAGER_TRUNK_FB',round(time.monotonic()-t,4),flush=True)
torch.set_float32_matmul_precision('high')
try:
 t=time.monotonic(); ct=torch.compile(lambda pv,pd,val: m._trunk_batch(pv,pd,val,single_doc=True), dynamic=False); print('obj',round(time.monotonic()-t,2),flush=True)
 pv2=torch.randn(B,max_pad,cfg['d'],device=dev,requires_grad=True)
 t=time.monotonic()
 with torch.amp.autocast('cuda',dtype=torch.bfloat16): y=ct(pv2,pd,val)
 y.sum().backward(); torch.cuda.synchronize(); print('FIRST_CALL',round(time.monotonic()-t,2),flush=True)
 def cfb():
  global pv2
  if pv2.grad is not None: pv2.grad=None
  with torch.amp.autocast('cuda',dtype=torch.bfloat16): y=ct(pv2,pd,val)
  y.sum().backward()
 cfb(); torch.cuda.synchronize(); t=time.monotonic(); cfb(); torch.cuda.synchronize(); print('COMPILED_TRUNK_FB',round(time.monotonic()-t,4),flush=True)
except Exception:
 import traceback; traceback.print_exc()
