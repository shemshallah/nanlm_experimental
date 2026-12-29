import os,time,torch
import binarylm.notokenlm_gen55_native as nt
torch.manual_seed(0); dev='cuda'
B,T,H,N,L=4,528,12,64,16; nC=T//L
r=torch.randn(B,T,H,N,device=dev,requires_grad=True); lw=-torch.rand(B,T,H,N,device=dev); k=torch.randn(B,T,H,N,device=dev,requires_grad=True); v=torch.randn(B,T,H,N,device=dev,requires_grad=True); kk=torch.randn(B,T,H,N,device=dev,requires_grad=True); a=torch.sigmoid(torch.randn(B,T,H,N,device=dev)); doc=torch.zeros(B,T,dtype=torch.long,device=dev)
def timed(name,fn,warm=1,reps=3):
 for _ in range(warm):
  for p in [r,k,v,kk]: p.grad=None
  fn()
 torch.cuda.synchronize(); t=time.monotonic()
 for _ in range(reps):
  for p in [r,k,v,kk]: p.grad=None
  fn()
 torch.cuda.synchronize(); print(name,round((time.monotonic()-t)/reps,5),flush=True)
def wkv_fwd():
 os.environ['NOTOKEN_SCAN_GROUP']='4'
 return nt.wkv7_chunked(r,lw,k,v,kk,a,L,doc)
def wkv_fb():
 y,_=wkv_fwd(); y.sum().backward()
timed('WKV_FWD',wkv_fwd); timed('WKV_FB',wkv_fb)
# scan only
A=torch.randn(B,H,nC,N,N,device=dev,requires_grad=True); Bm=torch.randn(B,H,nC,N,N,device=dev,requires_grad=True)
def scan_fwd(): return nt._affine_prefix_scan_blocked(A,Bm,4)
def scan_fb(): st,S=scan_fwd(); (st.sum()+S.sum()).backward()
timed('SCAN_FWD',scan_fwd,reps=5)
def scan_fb_reset():
 global A,Bm
 A.grad=None; Bm.grad=None
 st,S=scan_fwd(); (st.sum()+S.sum()).backward()
timed('SCAN_FB',scan_fb_reset,reps=5)
def scan_ser_fwd(): return nt._AffineScanSerialFn.apply(A,Bm)
def scan_ser_fb():
 global A,Bm
 A.grad=None; Bm.grad=None
 st,S=scan_ser_fwd(); st.sum().backward()
timed('SCAN_SERIAL_FWD',scan_ser_fwd,reps=5)
timed('SCAN_SERIAL_FB',scan_ser_fb,reps=5)
os.environ['NOTOKEN_SCAN_MODE']='serial'
timed('WKV_SERIALCUSTOM_FB',wkv_fb,reps=3)
os.environ['NOTOKEN_SCAN_MODE']='blocked'
# serial fallback
os.environ['NOTOKEN_SERIAL_WKV']='1'
timed('WKV_SERIAL_FB',wkv_fb,reps=2)
os.environ['NOTOKEN_SERIAL_WKV']='0'
