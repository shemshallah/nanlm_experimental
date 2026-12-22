import os,time,json,torch,numpy as np,torch.nn.functional as F
from pathlib import Path
from binarylm.bytelm_local64_native import ContinuousPool4LM
import scripts.train_unified_joint_1h as JT
p='/home/ubuntu/data/ckpt/sscf_unified_external_byte_portable_reasoning_shared_ext.pt'
raw=torch.load(p,map_location='cpu',weights_only=False)
ec=raw['config']['external_hybrid']; bb=[b for b in ec['backbones'] if b['id']=='bytelm'][0]
m=ContinuousPool4LM(dict(bb['model_config'])); m.load_state_dict(raw['weights']['external_state_dicts']['bytelm'],strict=True); m.cuda(); m.train()
raw_w=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
segs=np.stack([np.asarray(raw_w[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)])
x=torch.from_numpy(segs.astype(np.int64)).cuda()
# equivalence B2
os.environ['BYTELM_NAIVE_ATTN']='1'
with torch.no_grad():
 old=JT.bytm_dual_view_logits(m,x[:2],[56,64])
os.environ['BYTELM_NAIVE_ATTN']='0'
with torch.no_grad():
 new=JT.bytm_dual_view_logits(m,x[:2],[56,64])
for w in [56,64]:
 print('EQUIV',w,'maxdiff',float((old[w].float()-new[w].float()).abs().max()),'meandiff',float((old[w].float()-new[w].float()).abs().mean()),flush=True)
del old,new; torch.cuda.empty_cache()
for speed in [False,True]:
 tgt=x[:,1:].reshape(-1)
 opt=torch.optim.AdamW(m.parameters(),lr=1e-6,fused=True)
 for label in ['old','new']:
  os.environ['BYTELM_NAIVE_ATTN']='1' if label=='old' else '0'
  def step():
   opt.zero_grad(set_to_none=True)
   with torch.amp.autocast('cuda',dtype=torch.bfloat16):
    outs=JT.bytm_dual_view_logits(m,x,[56,64])
    l=F.cross_entropy(outs[56][:,:-1].reshape(-1,256).float(),tgt)+F.cross_entropy(outs[64][:,:-1].reshape(-1,256).float(),tgt)
   l.backward(); opt.step(); return float(l.detach())
  torch.cuda.synchronize(); step(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
  t=time.monotonic(); lv=step(); torch.cuda.synchronize(); dt=time.monotonic()-t
  print('SPEED',label,'sec',round(dt,3),'loss',round(lv,4),'memGB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
  torch.cuda.empty_cache()
 del opt
 break
