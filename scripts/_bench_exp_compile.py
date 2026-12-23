import os,time,subprocess,torch,numpy as np,torch.nn.functional as F
import binarylm.notokenlm_gen55_native as nt
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
B,T,d=4,528,768; dev='cuda'
pd=torch.zeros(B,T,dtype=torch.long,device=dev); val=torch.ones(B,T,dtype=torch.bool,device=dev)
h0=torch.randn(B,T,d,device=dev,dtype=torch.bfloat16)
def report(tag,fn,reps=5,warm=2):
 for _ in range(warm): fn()
 torch.cuda.synchronize(); t=time.monotonic()
 for _ in range(reps): fn()
 torch.cuda.synchronize(); print(tag+'_ms',round((time.monotonic()-t)/reps*1000,2),flush=True)
# 1) eager WKV under autocast disabled (fp32) vs enabled; measure both
Lr=m.trunk['l0']; b=2; N=64; H=12; L=16; nC=T//L; chunk=T//L
r=torch.randn(B,T,H,N,device=dev,requires_grad=True); lw=-torch.rand(B,T,H,N,device=dev); k=torch.randn(B,T,H,N,device=dev,requires_grad=True); v=torch.randn(B,T,H,N,device=dev,requires_grad=True); kk=torch.randn(B,T,H,N,device=dev,requires_grad=True); a=torch.sigmoid(torch.randn(B,T,H,N,device=dev))
os.environ['NOTOKEN_SCAN_MODE']='blocked'
def wkv_auto():
 for p in [r,k,v,kk]: p.grad=None
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  y,_=nt.wkv7_chunked(r,lw,k,v,kk,a,L,pd)
 y.float().sum().backward()
def wkv_fp32():
 for p in [r,k,v,kk]: p.grad=None
 with torch.amp.autocast('cuda',enabled=False):
  y,_=nt.wkv7_chunked(r,lw,k,v,kk,a,L,pd)
 y.float().sum().backward()
report('WKV_AUTO',wkv_auto,reps=5,warm=3)
report('WKV_FP32',wkv_fp32,reps=5,warm=3)
torch.set_float32_matmul_precision('high')
report('WKV_FP32_TF32',wkv_fp32,reps=5,warm=3)
# 2) compile WKV fp32 (blocked scan uses os.environ -> constant)
def make_wkv_fn(mode):
 def f(r,lw,k,v,kk,a,pd):
  os.environ['NOTOKEN_SCAN_MODE']=mode
  with torch.amp.autocast('cuda',enabled=False):
   y,_=nt.wkv7_chunked(r,lw,k,v,kk,a,L,pd)
  return y
 return f
for mode in ['blocked']:
 try:
  t=time.monotonic(); cf=torch.compile(make_wkv_fn(mode), dynamic=False); print('compile_obj_s',round(time.monotonic()-t,2),flush=True)
  def cfb():
   for p in [r,k,v,kk]: p.grad=None
   y=cf(r,lw,k,v,kk,a,pd); y.float().sum().backward()
  t=time.monotonic(); cfb(); torch.cuda.synchronize(); print('compile_first_s',mode,round(time.monotonic()-t,2),flush=True)
  report('COMPILED_WKV_'+mode,cfb,reps=8,warm=3)
 except Exception:
  import traceback; traceback.print_exc()
print('DONE',flush=True)
