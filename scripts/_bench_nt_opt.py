import os,time,torch,numpy as np,torch.nn.functional as F
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
p='/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt'
raw=torch.load(p,map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; sd=raw['weights']['notokenlm']
m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(sd,strict=True); m.cuda().train(); m.config.theta=2.4163
rawb=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
segs=[np.asarray(rawb[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)]
x=torch.from_numpy(np.stack(segs).astype(np.int64)).cuda()
with torch.no_grad():
 os.environ['NOTOKEN_SERIAL_WKV']='1'; m.eval(); ref=m(input_ids=x).logits.detach().float()
 os.environ['NOTOKEN_SERIAL_WKV']='0'
 for g in [2,4,8,16]:
  os.environ['NOTOKEN_SCAN_GROUP']=str(g); out=m(input_ids=x).logits.detach().float(); print('EQ',g,float((out-ref).abs().max()),flush=True)
m.train()
for tf32 in [False,True]:
 torch.backends.cuda.matmul.allow_tf32=tf32; torch.backends.cudnn.allow_tf32=tf32
 for g in [2,4,8,16]:
  os.environ['NOTOKEN_SCAN_GROUP']=str(g); m.zero_grad(set_to_none=True)
  def step():
   m.zero_grad(set_to_none=True)
   with torch.amp.autocast('cuda',dtype=torch.bfloat16):
    lg=m(input_ids=x).logits
   loss=F.cross_entropy(lg[:,:-1].reshape(-1,256).float(),x[:,1:].reshape(-1))
   loss.backward(); return float(loss.detach())
  torch.cuda.synchronize(); lv=step(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
  t=time.monotonic(); lv=step(); torch.cuda.synchronize(); dt=time.monotonic()-t
  print('BENCH tf32',tf32,'group',g,'sec',round(dt,3),'bytes/s',int(4*2047/dt),'mem',round(torch.cuda.max_memory_allocated()/1e9,2),'loss',round(lv,4),flush=True)
