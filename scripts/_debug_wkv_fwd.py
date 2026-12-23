import torch
import binarylm.notokenlm_gen55_native as nt
from binarylm.triton_nt_ops import triton_wkv7_recur_fwd
torch.manual_seed(0); dev='cuda'
B,T,H,N,L=1,32,1,64,16
r=torch.randn(B,T,H,N,device=dev)*0.2; lw=-torch.rand(B,T,H,N,device=dev)*0.6
k=torch.randn(B,T,H,N,device=dev)*0.2; v=torch.randn(B,T,H,N,device=dev)*0.2
kk=torch.randn(B,T,H,N,device=dev)*0.2; kk=kk/torch.sqrt((kk*kk).sum(-1,keepdim=True)+1e-24); a=torch.sigmoid(torch.randn(B,T,H,N,device=dev))
doc=torch.zeros(B,T,dtype=torch.long,device=dev)
y_ref,_=nt._wkv7_chunked_serial(r,lw,k,v,kk,a,L,doc)
S=torch.zeros(H,N,N,device=dev); ys=[]
for t in range(T):
 y,S=nt.wkv7_step(S,r[0,t],lw[0,t],k[0,t],v[0,t],kk[0,t],a[0,t]); ys.append(y)
y_step=torch.stack(ys,0)[None]
reset=torch.zeros(B,T,dtype=torch.bool,device=dev); reset[:,0]=True
lens=torch.full((B,),T,dtype=torch.int32,device=dev)
y_tri=triton_wkv7_recur_fwd(r,lw,k,v,kk,a,reset,lens,BI=8,num_warps=2)
print('serial-step',float((y_ref-y_step).abs().max()))
print('tri-step',float((y_tri-y_step).abs().max()))
print('tri-serial',float((y_tri-y_ref).abs().max()))
d=(y_tri-y_ref).abs()[0]
print('per_tok', [round(float(d[t].max()),5) for t in range(T)])
print('per_feat_t20', [round(float(x),5) for x in d[20,0].tolist()[:16]])
print('argmax tok/feat', torch.nonzero(d==d.max())[:5].tolist())
print('step',y_step[0,0,0,:5].tolist())
print('tri ',y_tri[0,0,0,:5].tolist())
# with doc reset
doc=torch.zeros(B,T,dtype=torch.long,device=dev); doc[0,17:]=1
y_ref2,_=nt._wkv7_chunked_serial(r,lw,k,v,kk,a,L,doc)
reset2=torch.cat([torch.ones(B,1,dtype=torch.bool,device=dev),doc[:,1:]!=doc[:,:-1]],1)
y_tri2=triton_wkv7_recur_fwd(r,lw,k,v,kk,a,reset2,lens,BI=8,num_warps=2)
print('doc tri-serial',float((y_tri2-y_ref2).abs().max()))
