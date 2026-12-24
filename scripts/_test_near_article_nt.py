import time,numpy as np,torch,torch.nn.functional as F
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
from binarylm.sscf_unified_v7 import set_nt_view
LN2=np.log(2.0)
ck=torch.load('/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt',map_location='cpu',weights_only=False)
# locate nt config and weights
ext=ck['config']['external_hybrid']
bb=ext['backbones']
nt_bb=[b for b in (bb if isinstance(bb,list) else list(bb.values())) if b.get('kind')=='notokenlm'][0]
cfg=nt_bb['model_config']; views=[v for v in nt_bb.get('views',[]) if v.get('id')=='notokenlm_ft24'] or nt_bb.get('views',[])
view=views[0]
m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)).cuda().train(); m.config.theta=float(view.get('theta',2.4163))
sd=ck['weights'].get('external_state_dicts',{}).get('notokenlm') or ck['weights'].get('notokenlm')
# normalize keys simple
if sd is None:
 print('no sd?',ck['weights'].keys()); raise SystemExit
sd={k.replace('_orig_mod.',''):v for k,v in sd.items()}
m.load_state_dict(sd,strict=True)
for p in m.patcher.parameters(): p.requires_grad_(False)
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
cal_lo=17_500_000; cal_hi=17_508_192; T=2048; B=4
cal=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
cal_t=torch.from_numpy(cal.astype(np.int64)).cuda()
def calib_bpb():
 with torch.no_grad(), torch.amp.autocast('cuda',dtype=torch.bfloat16):
  lg=m(input_ids=cal_t[:,:-1]).logits.float()
  loss=F.cross_entropy(lg.reshape(-1,256),cal_t[:,1:].reshape(-1))
 return float(loss/LN2)
print('BASE_CALIB',calib_bpb(),flush=True)
opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=5e-6,betas=(0.9,0.95),eps=1e-8)
rng=np.random.default_rng(1)
# nearby article regions excluding calib
ranges=[(17_300_000,cal_lo),(cal_hi,17_700_000)]
def sample():
 offs=[]
 while len(offs)<B:
  lo,hi=rng.choice(len(ranges))
  a,b=ranges[int(lo)]; b-=T
  if b<=a: continue
  offs.append((a,b))
 arr=np.stack([np.asarray(mm[int(rng.integers(a,b)):int(rng.integers(a,b))+T],dtype=np.uint8).copy() for a,b in offs])
 return torch.from_numpy(arr.astype(np.int64)).cuda()
t0=time.monotonic(); losses=[]
for step in range(120):
 seg=sample(); opt.zero_grad(set_to_none=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  lg=m(input_ids=seg[:,:-1]).logits.float()
 loss=F.cross_entropy(lg.reshape(-1,256),seg[:,1:].reshape(-1))
 loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); losses.append(float(loss.detach()))
 if (step+1)%30==0:
  print('STEP',step+1,'train_loss',np.mean(losses[-30:]),'calib',calib_bpb(),'elapsed',round(time.monotonic()-t0,1),flush=True)
