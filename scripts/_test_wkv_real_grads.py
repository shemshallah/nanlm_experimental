import torch,numpy as np
import binarylm.notokenlm_gen55_native as nt
from binarylm.triton_nt_ops import triton_wkv7_recur
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
rawb=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
segs=np.stack([np.asarray(rawb[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)])
x=torch.from_numpy(segs.astype(np.int64)).cuda()
orig=nt._triton_wkv7_recur; cap={}
def wrap(r,lw,k,v,kk,a,reset,lens):
 y=orig(r,lw,k,v,kk,a,reset,lens)
 if 'r' not in cap: cap.update(r=r.detach(),lw=lw.detach(),k=k.detach(),v=v.detach(),kk=kk.detach(),a=a.detach(),reset=reset.detach(),lens=lens.detach())
 return y
nt._triton_wkv7_recur=wrap
with torch.no_grad():
 with torch.amp.autocast('cuda',dtype=torch.bfloat16): m(input_ids=x)
nt._triton_wkv7_recur=orig
r,lw,k,v,kk,a,reset,lens=[cap[n] for n in ('r','lw','k','v','kk','a','reset','lens')]
doc=torch.cumsum(reset>0.5,1).long()-1
masks=nt._chunk_doc_masks(doc,16)
dy=torch.randn_like(r)*0.1
# chunked grads
rr,ll,kk_,vv,kkk,aa=[t.clone().requires_grad_(True) for t in (r,lw,k,v,kk,a)]
y1,_=nt._wkv7_chunked_pure(rr,ll,kk_,vv,kkk,aa,16,masks,mode='blocked',group=4)
g1=torch.autograd.grad(y1,(rr,ll,kk_,vv,kkk,aa),dy)
# triton grads
rt,lt,kt,vt,kkt,at=[t.clone().requires_grad_(True) for t in (r,lw,k,v,kk,a)]
y2=triton_wkv7_recur(rt,lt,kt,vt,kkt,at,reset,lens)
g2=torch.autograd.grad(y2,(rt,lt,kt,vt,kkt,at),dy)
print('forward max',float((y1-y2).abs().max()),'mean',float((y1-y2).abs().mean()),flush=True)
for nm,a1,a2 in zip(['r','lw','k','v','kk','a'],g1,g2):
 d=(a1-a2).abs(); print(nm,'refmax',float(a1.abs().max()),'diffmax',float(d.max()),'diffmean',float(d.mean()),'relnorm',float((a1-a2).norm())/(float(a1.norm())+1e-9),flush=True)
