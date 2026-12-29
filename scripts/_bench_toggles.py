import time,torch,numpy as np,torch.nn.functional as F
import binarylm.notokenlm_gen55_native as nt
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
rawb=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
segs=np.stack([np.asarray(rawb[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)])
x=torch.from_numpy(segs.astype(np.int64)).cuda()
tw=nt._triton_wkv7_recur; tr=nt._triton_rms_norm
def step():
 m.zero_grad(set_to_none=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16): lg=m(input_ids=x).logits
 F.cross_entropy(lg[:,:-1].reshape(-1,256).float(),x[:,1:].reshape(-1)).backward()
for wv in [False,True]:
 nt._triton_wkv7_recur = tw if wv else None
 for rm in [False,True]:
  nt._triton_rms_norm = tr if rm else None
  for _ in range(2): step()
  torch.cuda.synchronize(); t=time.monotonic()
  for _ in range(4): step()
  torch.cuda.synchronize(); dt=(time.monotonic()-t)/4
  print('WKV',wv,'RMS',rm,'sec',round(dt,4),flush=True)
# interleaved confirm best vs baseline
for rep in range(2):
 for wv,rm in [(False,False),(True,False),(True,True)]:
  nt._triton_wkv7_recur = tw if wv else None; nt._triton_rms_norm = tr if rm else None
  for _ in range(1): step()
  torch.cuda.synchronize(); t=time.monotonic()
  for _ in range(3): step()
  torch.cuda.synchronize(); print('INT wkv',wv,'rms',rm,round((time.monotonic()-t)/3,4),flush=True)
nt._triton_wkv7_recur=tw; nt._triton_rms_norm=tr
