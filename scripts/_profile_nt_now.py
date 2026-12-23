import os,time,torch,numpy as np,torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
rawb=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
print('EOD count in wiki slice',int((np.asarray(rawb[:200000])==0).sum()),'of',200000,flush=True)
segs=np.stack([np.asarray(rawb[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)])
print('EOD per row',[(int((s==0).sum())) for s in segs],flush=True)
x=torch.from_numpy(segs.astype(np.int64)).cuda()
def step():
 m.zero_grad(set_to_none=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  lg=m(input_ids=x).logits
 loss=F.cross_entropy(lg[:,:-1].reshape(-1,256).float(),x[:,1:].reshape(-1))
 loss.backward(); return float(loss.detach())
for _ in range(4): step()
torch.cuda.synchronize(); t=time.monotonic()
for _ in range(5): lv=step()
torch.cuda.synchronize(); print('STEP_ms',round((time.monotonic()-t)/5*1000,2),'loss',round(lv,4),flush=True)
with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
 step(); torch.cuda.synchronize()
ka=prof.key_averages()
print('NUM_EVENTS',sum(x.count for x in ka),flush=True)
print(ka.table(sort_by='self_cuda_time_total',row_limit=28),flush=True)
