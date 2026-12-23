import time,torch
import binarylm.notokenlm_gen55_native as nt
from binarylm.triton_nt_ops import triton_wkv7_recur
torch.manual_seed(0); dev='cuda'
for T in [8,32]:
 B,H,N,L=1,1,64,16
 r=torch.randn(B,T,H,N,device=dev)*0.2; lw=-torch.rand(B,T,H,N,device=dev)*0.6
 k=torch.randn(B,T,H,N,device=dev)*0.2; v=torch.randn(B,T,H,N,device=dev)*0.2
 kk=torch.randn(B,T,H,N,device=dev)*0.2; kk=kk/torch.sqrt((kk*kk).sum(-1,keepdim=True)+1e-24); a=torch.sigmoid(torch.randn(B,T,H,N,device=dev))
 doc=torch.zeros(B,T,dtype=torch.long,device=dev); doc[0,T//2:]=1
 reset=torch.cat([torch.ones(B,1,dtype=torch.bool,device=dev),doc[:,1:]!=doc[:,:-1]],1).to(torch.float32)
 lens=torch.full((B,),T,dtype=torch.int32,device=dev)
 # reference serial chunked L=16 requires T multiple 16; for T=8 use token loop
 if T%L==0:
  masks=nt._chunk_doc_masks(doc,L)
  args=[]; y_ref=None
 else:
  masks=None
 # reference via token loop autograd (differentiable)
 Sr=torch.zeros(H,N,N,device=dev)
 ys=[]
 rA=r.clone().requires_grad_(True); lwA=lw.clone().requires_grad_(True); kA=k.clone().requires_grad_(True); vA=v.clone().requires_grad_(True); kkA=kk.clone().requires_grad_(True); aA=a.clone().requires_grad_(True)
 for t in range(T):
  if doc[0,t]!=0 and (t==0 or doc[0,t]!=doc[0,t-1]):
   Sr=torch.zeros_like(Sr)
  Skk=torch.einsum('hij,hj->hi',Sr,kkA[0,t])
  Sr=Sr*torch.exp(lwA[0,t])[:,None]-Skk[...,None]*(kkA[0,t]*aA[0,t])[:,None]+vA[0,t][...,None]*kA[0,t][:,None]
  ys.append(torch.einsum('hij,hj->hi',Sr,rA[0,t]))
 y_ref=torch.stack(ys,0)[None]
 dy=torch.randn_like(y_ref)
 g_ref=torch.autograd.grad(y_ref,(rA,lwA,kA,vA,kkA,aA),dy)
 # triton
 rT=r.clone().requires_grad_(True); lwT=lw.clone().requires_grad_(True); kT=k.clone().requires_grad_(True); vT=v.clone().requires_grad_(True); kkT=kk.clone().requires_grad_(True); aT=a.clone().requires_grad_(True)
 yT=triton_wkv7_recur(rT,lwT,kT,vT,kkT,aT,reset,lens)
 gT=torch.autograd.grad(yT,(rT,lwT,kT,vT,kkT,aT),dy)
 print('T',T,'y',float((y_ref-yT).abs().max()),flush=True)
 for name,gr,gt in zip(['r','lw','k','v','kk','a'],g_ref,gT):
  print('  grad',name,'refmax',float(gr.abs().max()),'tmax',float(gt.abs().max()),'diff',float((gr-gt).abs().max()),'rel',float(((gr-gt).abs()/(gr.abs()+1e-5)).max()),flush=True)
# speed realistic B4 T528 H12 N64
B,T,H,N=4,528,12,64
r=(torch.randn(B,T,H,N,device=dev)*0.2).requires_grad_(True); lw=(-torch.rand(B,T,H,N,device=dev)*0.6).requires_grad_(True)
k=(torch.randn(B,T,H,N,device=dev)*0.2).requires_grad_(True); v=(torch.randn(B,T,H,N,device=dev)*0.2).requires_grad_(True)
kk0=torch.randn(B,T,H,N,device=dev)*0.2; kk=(kk0/torch.sqrt((kk0*kk0).sum(-1,keepdim=True)+1e-24)).detach().requires_grad_(True); a=torch.sigmoid(torch.randn(B,T,H,N,device=dev)).detach().requires_grad_(True)
reset=torch.zeros(B,T,device=dev); reset[:,0]=1
lens=torch.tensor([512,480,450,520],dtype=torch.int32,device=dev)
def fb():
 for p in [r,lw,k,v,kk,a]: p.grad=None
 y=triton_wkv7_recur(r,lw,k,v,kk,a,reset,lens)
 y.backward(torch.ones_like(y))
yy=triton_wkv7_recur(r,lw,k,v,kk,a,reset,lens); torch.cuda.synchronize()
print('memGB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
for _ in range(2): fb()
torch.cuda.synchronize(); t=time.monotonic()
for _ in range(5): fb()
torch.cuda.synchronize(); print('TRI_WKV_FB_ms',round((time.monotonic()-t)/5*1000,2),flush=True)
def fwd():
 with torch.no_grad():
  return triton_wkv7_recur(r,lw,k,v,kk,a,reset,lens)
for _ in range(3): fwd()
torch.cuda.synchronize(); t=time.monotonic()
for _ in range(8): fwd()
torch.cuda.synchronize(); print('TRI_WKV_FWD_NGRAD_ms',round((time.monotonic()-t)/8*1000,2),flush=True)
