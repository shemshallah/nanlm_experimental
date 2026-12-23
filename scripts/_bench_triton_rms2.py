import time,torch
import binarylm.notokenlm_gen55_native as nt
from binarylm.triton_nt_ops import triton_rms_norm
torch.manual_seed(0); dev='cuda'
x=torch.randn(4,528,768,device=dev,dtype=torch.bfloat16)
w=torch.randn(768,device=dev,dtype=torch.float32)
dy=torch.randn_like(x)
def bench(name,fn,reps=30,warm=10):
 for _ in range(warm): fn()
 torch.cuda.synchronize(); t=time.monotonic()
 for _ in range(reps): fn()
 torch.cuda.synchronize(); print(name+'_ms',round((time.monotonic()-t)/reps*1000,3),flush=True)
# reference using native ops directly (no autograd wrapper overhead? use autograd but direct grads)
def ref_fb():
 xx=x.detach().requires_grad_(True); ww=w.detach().requires_grad_(True)
 y=nt.rms_norm(xx,ww)
 y.backward(dy)
 return xx.grad,ww.grad
def tri_fb():
 xx=x.detach().requires_grad_(True); ww=w.detach().requires_grad_(True)
 y=triton_rms_norm(xx,ww)
 y.backward(dy)
 return xx.grad,ww.grad
bench('REF_RMS_DIRECT_FB',ref_fb)
bench('TRITON_RMS_DIRECT_FB',tri_fb)
# forward only no grad
def ref_f(): return nt.rms_norm(x,w)
def tri_f(): return triton_rms_norm(x,w)
with torch.no_grad():
 bench('REF_RMS_FWD',ref_f,reps=50,warm=10)
 bench('TRITON_RMS_FWD',tri_f,reps=50,warm=10)
# bandwidth test
a=torch.randn(4,528,768,device=dev,dtype=torch.float32); b=torch.empty_like(a)
bench('COPY_6.4MB',lambda:b.copy_(a),reps=50,warm=10)
# many tiny ops dispatch
s=torch.randn(1,device=dev)
def tinyops():
 y=s
 for _ in range(100): y=y+1
 return y
bench('100_TINY_ADDS',tinyops,reps=50,warm=10)
