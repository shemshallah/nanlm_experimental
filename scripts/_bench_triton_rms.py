import time,torch
import binarylm.notokenlm_gen55_native as nt
from binarylm.triton_nt_ops import triton_rms_norm, triton_available
print('triton_available',triton_available(),flush=True)
torch.manual_seed(0); dev='cuda'
for dt in [torch.bfloat16]:
 x=torch.randn(4,528,768,device=dev,dtype=dt,requires_grad=True)
 w=torch.randn(768,device=dev,dtype=torch.float32,requires_grad=True)
 dy=torch.randn_like(x)
 # reference
 xr=x.detach().clone().requires_grad_(True); wr=w.detach().clone().requires_grad_(True)
 yr=nt.rms_norm(xr,wr)
 (yr.float()*dy.float()).sum().backward()
 # triton
 xt=x.detach().clone().requires_grad_(True); wt=w.detach().clone().requires_grad_(True)
 yt=triton_rms_norm(xt,wt)
 (yt.float()*dy.float()).sum().backward()
 print('fwd maxdiff',float((yr-yt).abs().max()),'dx',float((xr.grad-xt.grad).abs().max()),'dw',float((wr.grad-wt.grad).abs().max()),flush=True)
 def bench(fn,name,reps=20,warm=5):
  for _ in range(warm): fn()
  torch.cuda.synchronize(); t=time.monotonic()
  for _ in range(reps): fn()
  torch.cuda.synchronize(); print(name+'_ms',round((time.monotonic()-t)/reps*1000,3),flush=True)
 def ref_fb():
  xr.grad=None; wr.grad=None
  with torch.amp.autocast('cuda',dtype=torch.bfloat16):
   y=nt.rms_norm(xr,wr)
  (y.float()*dy.float()).sum().backward()
 def tri_fb():
  xt.grad=None; wt.grad=None
  with torch.amp.autocast('cuda',dtype=torch.bfloat16):
   y=triton_rms_norm(xt,wt)
  (y.float()*dy.float()).sum().backward()
 bench(ref_fb,'REF_RMS_FB')
 bench(tri_fb,'TRITON_RMS_FB')
