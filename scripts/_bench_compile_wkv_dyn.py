import os,time,torch
import binarylm.notokenlm_gen55_native as nt
torch.manual_seed(0); dev='cuda'; B,H,N,L=4,12,64,16
torch.set_float32_matmul_precision('high')
def make(T):
 r=torch.randn(B,T,H,N,device=dev,requires_grad=True); lw=-torch.rand(B,T,H,N,device=dev); k=torch.randn(B,T,H,N,device=dev,requires_grad=True); v=torch.randn(B,T,H,N,device=dev,requires_grad=True); kk=torch.randn(B,T,H,N,device=dev,requires_grad=True); a=torch.sigmoid(torch.randn(B,T,H,N,device=dev)); doc=torch.zeros(B,T,dtype=torch.long,device=dev)
 return r,lw,k,v,kk,a,doc
def run(fn,args):
 r,lw,k,v,kk,a,doc=args
 for p in [r,k,v,kk]: p.grad=None
 y,_=fn(r,lw,k,v,kk,a,L,doc); y.sum().backward()
os.environ['NOTOKEN_SCAN_GROUP']='4'
try:
 t=time.monotonic(); cf=torch.compile(nt.wkv7_chunked, dynamic=True); print('obj',round(time.monotonic()-t,2),flush=True)
 for T in [528,640,528]:
  args=make(T); t=time.monotonic(); run(cf,args); torch.cuda.synchronize(); print('DYNAMIC T',T,'first/sec',round(time.monotonic()-t,3),flush=True)
  run(cf,args); torch.cuda.synchronize(); t=time.monotonic(); run(cf,args); torch.cuda.synchronize(); print('DYNAMIC T',T,'steady',round(time.monotonic()-t,4),flush=True)
except Exception:
 import traceback; traceback.print_exc()
