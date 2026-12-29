import os,time,torch
import binarylm.notokenlm_gen55_native as nt
torch.manual_seed(0); dev='cuda'
B,T,H,N,L=4,528,12,64,16; nC=T//L
A=torch.randn(B,H,nC,N,N,device=dev,requires_grad=True); Bm=torch.randn(B,H,nC,N,N,device=dev,requires_grad=True)
def scan_fb():
 for p in [A,Bm]: p.grad=None
 st,S=nt._affine_prefix_scan_blocked(A,Bm,4); (st.sum()+S.sum()).backward()
scan_fb(); torch.cuda.synchronize(); t=time.monotonic(); scan_fb(); torch.cuda.synchronize(); print('EAGER_SCAN_FB',round(time.monotonic()-t,5),flush=True)
try:
 t=time.monotonic(); cf=torch.compile(lambda a,b: nt._affine_prefix_scan_blocked(a,b,4), dynamic=False); print('compiled_obj',round(time.monotonic()-t,2),flush=True)
 t=time.monotonic(); cf(A,Bm); torch.cuda.synchronize(); print('FIRST_CALL_SEC',round(time.monotonic()-t,2),flush=True)
 def cf_fb():
  for p in [A,Bm]: p.grad=None
  st,S=cf(A,Bm); (st.sum()+S.sum()).backward()
 cf_fb(); torch.cuda.synchronize(); t=time.monotonic(); cf_fb(); torch.cuda.synchronize(); print('COMPILED_SCAN_FB',round(time.monotonic()-t,5),flush=True)
except Exception as e:
 import traceback; traceback.print_exc()
