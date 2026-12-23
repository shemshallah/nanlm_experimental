import os,time,torch
import binarylm.notokenlm_gen55_native as nt
torch.manual_seed(0); dev='cuda'
B,T,H,N,L=4,528,12,64,16
r=torch.randn(B,T,H,N,device=dev,requires_grad=True); lw=-torch.rand(B,T,H,N,device=dev); k=torch.randn(B,T,H,N,device=dev,requires_grad=True); v=torch.randn(B,T,H,N,device=dev,requires_grad=True); kk=torch.randn(B,T,H,N,device=dev,requires_grad=True); a=torch.sigmoid(torch.randn(B,T,H,N,device=dev)); doc=torch.zeros(B,T,dtype=torch.long,device=dev)
def reset():
 for p in [r,k,v,kk]: p.grad=None
def fb(fn):
 reset(); y,_=fn(r,lw,k,v,kk,a,L,doc); y.sum().backward()
fb(nt.wkv7_chunked); torch.cuda.synchronize(); t=time.monotonic(); fb(nt.wkv7_chunked); torch.cuda.synchronize(); print('EAGER_WKV_FB',round(time.monotonic()-t,5),flush=True)
for high in [False,True]:
 torch.set_float32_matmul_precision('high' if high else 'highest')
 try:
  os.environ['NOTOKEN_SCAN_GROUP']='4'
  t=time.monotonic(); cf=torch.compile(nt.wkv7_chunked, dynamic=False); print('compiled_obj',high,round(time.monotonic()-t,2),flush=True)
  t=time.monotonic(); fb(cf); torch.cuda.synchronize(); print('FIRST_CALL',high,round(time.monotonic()-t,2),flush=True)
  fb(cf); torch.cuda.synchronize(); t=time.monotonic(); fb(cf); torch.cuda.synchronize(); print('COMPILED_WKV_FB',high,round(time.monotonic()-t,5),flush=True)
 except Exception:
  import traceback; traceback.print_exc()
