import os,time,subprocess,torch,numpy as np,torch.nn.functional as F
import binarylm.notokenlm_gen55_native as ntmod
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
rawb=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
segs=np.stack([np.asarray(rawb[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)])
x=torch.from_numpy(segs.astype(np.int64)).cuda()
def run_mode(use_triton, nsteps=1, no_grad=False):
 ntmod._triton_wkv7_recur = orig if use_triton else None
 m.zero_grad(set_to_none=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  lg=m(input_ids=x).logits
 if no_grad: return lg.detach().float()
 loss=F.cross_entropy(lg[:,:-1].reshape(-1,256).float(),x[:,1:].reshape(-1))
 loss.backward(); return float(loss.detach()), lg.detach().float()
orig=ntmod._triton_wkv7_recur
with torch.no_grad():
 ref=run_mode(False,no_grad=True); tri=run_mode(True,no_grad=True)
 print('LOGITS chunked-vs-triton maxdiff',float((ref-tri).abs().max()),'mean',float((ref-tri).abs().mean()),flush=True)
# grad parity on one step (compare a few tensors)
ntmod._triton_wkv7_recur=None
loss_c,lgc=run_mode(False)
grads_c={n:(p.grad.detach().clone() if p.grad is not None else None) for n,p in m.named_parameters() if p.grad is not None}
ntmod._triton_wkv7_recur=orig
loss_t,lgt=run_mode(True)
print('LOSS chunked',loss_c,'triton',loss_t,'diff',abs(loss_c-loss_t),flush=True)
maxrel=0; maxabs=0; worst=''
for n,p in m.named_parameters():
 if p.grad is None: continue
 gc=grads_c.get(n); gt=p.grad.detach()
 refn=float(gc.float().norm()); dn=float((gc-gt).float().norm())
 rel=dn/(refn+1e-8); maxrel=max(maxrel,rel)
 if dn>maxabs: maxabs=dn; worst=n
print('GRAD maxrel',maxrel,'maxabs',maxabs,'worst',worst,flush=True)
for n in ['trunk.l0.mix.Wr','trunk.l0.mix.Wo','trunk.l0.ffn.w1','enc.2.wq','dec.0.wq','head']:
 if n in dict(m.named_parameters()):
  p=dict(m.named_parameters())[n]; gc=grads_c.get(n)
  print(' grad',n,'rel',float((gc-p.grad).float().norm())/(float(gc.float().norm())+1e-8),'abs',float((gc-p.grad).abs().max()),flush=True)
# timing alternating
for use_tri in [False,True,False,True]:
 ntmod._triton_wkv7_recur=orig if use_tri else None
 for _ in range(2):
  m.zero_grad(set_to_none=True)
  with torch.amp.autocast('cuda',dtype=torch.bfloat16): lg=m(input_ids=x).logits
  F.cross_entropy(lg[:,:-1].reshape(-1,256).float(),x[:,1:].reshape(-1)).backward()
 torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
 t=time.monotonic(); reps=4
 for _ in range(reps):
  m.zero_grad(set_to_none=True)
  with torch.amp.autocast('cuda',dtype=torch.bfloat16): lg=m(input_ids=x).logits
  F.cross_entropy(lg[:,:-1].reshape(-1,256).float(),x[:,1:].reshape(-1)).backward()
 torch.cuda.synchronize(); dt=(time.monotonic()-t)/reps
 print('TIME triton' if use_tri else 'TIME chunked','sec',round(dt,4),'KB/s',round(4*2047/dt/1000,2),'peakGB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
ntmod._triton_wkv7_recur=orig
