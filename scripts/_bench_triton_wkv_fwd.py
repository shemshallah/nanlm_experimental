import time,torch
import binarylm.notokenlm_gen55_native as nt
from binarylm.triton_nt_ops import triton_wkv7_recur_fwd
torch.manual_seed(0); dev='cuda'
# parity small
B,T,H,N,L=2,128,2,64,16
r=torch.randn(B,T,H,N,device=dev)*0.2; lw=-torch.rand(B,T,H,N,device=dev)*0.6
k=torch.randn(B,T,H,N,device=dev)*0.2; v=torch.randn(B,T,H,N,device=dev)*0.2
kk=torch.randn(B,T,H,N,device=dev)*0.2; kk=kk/torch.sqrt((kk*kk).sum(-1,keepdim=True)+1e-24); a=torch.sigmoid(torch.randn(B,T,H,N,device=dev))
doc=torch.zeros(B,T,dtype=torch.long,device=dev); doc[0,37:]=1; doc[1,80:]=2
y_ref,_=nt._wkv7_chunked_serial(r,lw,k,v,kk,a,L,doc)
reset=torch.cat([torch.ones(B,1,dtype=torch.bool,device=dev),doc[:,1:]!=doc[:,:-1]],1)
lens=torch.full((B,),T,dtype=torch.int32,device=dev)
for BI in [8,16,32]:
 for nw in [2,4,8]:
  try:
   y=triton_wkv7_recur_fwd(r,lw,k,v,kk,a,reset,lens,BI=BI,num_warps=nw)
   print('PARITY BI',BI,'nw',nw,'maxdiff',float((y-y_ref).abs().max()),flush=True)
  except Exception as e:
   print('ERR',BI,nw,str(e)[:200],flush=True)
# speed realistic B=4,T=528 (with varying lengths)
B,T,H,N=4,528,12,64
rr=torch.randn(B,T,H,N,device=dev)*0.2; lww=-torch.rand(B,T,H,N,device=dev)*0.6
kkk=torch.randn(B,T,H,N,device=dev)*0.2; vv=torch.randn(B,T,H,N,device=dev)*0.2
kk2=torch.randn(B,T,H,N,device=dev)*0.2; kk2=kk2/torch.sqrt((kk2*kk2).sum(-1,keepdim=True)+1e-24); aa=torch.sigmoid(torch.randn(B,T,H,N,device=dev))
reset=torch.zeros(B,T,dtype=torch.bool,device=dev); reset[:,0]=True
lens=torch.tensor([512,480,450,520],dtype=torch.int32,device=dev)
# chunked reference timing
pd=torch.cumsum(reset[:,0].long(),0)[:,None].expand(B,T).contiguous()
masks=nt._chunk_doc_masks(pd,L)
def bench(name,fn,reps=10,warm=3):
 for _ in range(warm): fn()
 torch.cuda.synchronize(); t=time.monotonic()
 for _ in range(reps): fn()
 torch.cuda.synchronize(); print(name+'_ms',round((time.monotonic()-t)/reps*1000,3),flush=True)
def chunked_fwd():
 return nt._wkv7_chunked_pure(rr,lww,kkk,vv,kk2,aa,L,masks,mode='blocked',group=4)
bench('CHUNKED_FWD',chunked_fwd,reps=10,warm=3)
for BI in [8,16,32,64]:
 for nw in [2,4,8]:
  try:
   def f(BI=BI,nw=nw): return triton_wkv7_recur_fwd(rr,lww,kkk,vv,kk2,aa,reset,lens,BI=BI,num_warps=nw)
   y=f(); torch.cuda.synchronize()
   bench(f'TRI_BI{BI}_NW{nw}',f,reps=15,warm=5)
  except Exception as e:
   print('SPEED_ERR',BI,nw,str(e)[:200],flush=True)
