import os,time,subprocess,torch,numpy as np,torch.nn.functional as F
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
rawb=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8); segs=np.stack([np.asarray(rawb[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)])
x=torch.from_numpy(segs.astype(np.int64)).cuda()
with torch.no_grad():
 m.config.chunk=16
 with torch.amp.autocast('cuda',enabled=False):
  os.environ['NOTOKEN_SERIAL_WKV']='1'; ref=m(input_ids=x).logits.detach().float().clone()
  os.environ['NOTOKEN_SERIAL_WKV']='0'; out=m(input_ids=x).logits.detach().float()
 print('FP32 EXACT maxdiff',float((out-ref).abs().max()),'mean',float((out-ref).abs().mean()),flush=True)
 m.config.chunk=32; out32=m(input_ids=x).logits.detach().float()
 print('CHUNK32 vs 16 maxdiff',float((out32-ref).abs().max()),'mean',float((out32-ref).abs().mean()),flush=True)
 m.config.chunk=16
def step():
 m.zero_grad(set_to_none=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  lg=m(input_ids=x).logits
 loss=F.cross_entropy(lg[:,:-1].reshape(-1,256).float(),x[:,1:].reshape(-1))
 loss.backward(); return float(loss.detach())
for _ in range(6): lv=step()
torch.cuda.synchronize(); t=time.monotonic()
for _ in range(8): lv=step()
torch.cuda.synchronize(); dt=(time.monotonic()-t)/8
print('NT_STEP_REFACTOR sec',round(dt,4),'KB/s',round(4*2047/dt/1000,2),'loss',round(lv,4),'peakGB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
print(subprocess.check_output(['nvidia-smi','--query-gpu=clocks.sm,power.draw,utilization.gpu','--format=csv,noheader']).decode(),flush=True)
