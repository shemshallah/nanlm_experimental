import os,time,subprocess,torch,numpy as np,torch.nn.functional as F
import binarylm.notokenlm_gen55_native as nt
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
rawb=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
segs=np.stack([np.asarray(rawb[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)])
x=torch.from_numpy(segs.astype(np.int64)).cuda()
def bench(name,fn,reps=5,warm=2):
 for _ in range(warm): fn()
 torch.cuda.synchronize(); t=time.monotonic()
 for _ in range(reps): fn()
 torch.cuda.synchronize(); print(name+'_ms',round((time.monotonic()-t)/reps*1000,2),flush=True)
def full():
 m.zero_grad(set_to_none=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16): lg=m(input_ids=x).logits
 F.cross_entropy(lg[:,:-1].reshape(-1,256).float(),x[:,1:].reshape(-1)).backward()
bench('FULL_STEP',full)
def fwd_only():
 with torch.no_grad():
  with torch.amp.autocast('cuda',dtype=torch.bfloat16): return m(input_ids=x).logits
bench('FULL_FWD_NOGRAD',fwd_only,reps=8,warm=2)
docs=nt.doc_ids(x); theta=float(m.config.theta)
with torch.no_grad():
 with torch.amp.autocast('cuda',dtype=torch.bfloat16): ent=m.patcher(x,docs)
lays=[m._layout(x[i],ent[i],theta) for i in range(4)]
def emb():
 with torch.no_grad():
  with torch.amp.autocast('cuda',dtype=torch.bfloat16):
   return [m._embed(segs[i],x[i],docs[i]) for i in range(4)]
bench('EMBED_NOGRAD',emb,reps=5,warm=2)
with torch.no_grad():
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  hl=[m._embed(segs[i],x[i],docs[i])[0] for i in range(4)]
  hb=torch.cat(hl,0)
  h=hb
  for L in m.enc: h=L(h,docs,x)
  hb2=nt.rms_norm(h,m.enc_nf)
  pvs=[]
  for i in range(4):
   l=lays[i]; n=l['n_closed']; pdc=docs[i][l['starts']]
   pv=m.pool(hb2[i:i+1],l['starts'],l['lens']); pvs.append((pv,pdc,n))
  Ch=m.config.chunk; max_n=max(n for _,_,n in pvs); max_pad=((max_n+Ch-1)//Ch)*Ch
  pvb=[];pdb=[];vb=[]
  for bi,(pv,pdc,n) in enumerate(pvs):
   pad=max_pad-n; pvb.append(F.pad(pv,(0,0,0,pad)))
   pdb.append(torch.cat([pdc,torch.full((pad,),-5-bi,dtype=pdc.dtype,device='cuda')]))
   vb.append(torch.cat([torch.ones(n,dtype=torch.bool,device='cuda'),torch.zeros(pad,dtype=torch.bool,device='cuda')]))
  pv_b=torch.stack(pvb); pd_b=torch.stack(pdb); val_b=torch.stack(vb)
def poolfn():
 with torch.no_grad():
  with torch.amp.autocast('cuda',dtype=torch.bfloat16):
   for i in range(4):
    l=lays[i]; m.pool(hb2[i:i+1],l['starts'],l['lens'])
bench('POOL_NOGRAD',poolfn,reps=8,warm=2)
def trunk_fb():
 pv=pv_b.detach().clone().requires_grad_(True)
 m.zero_grad(set_to_none=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16): y=m._trunk_batch(pv,pd_b,val_b,single_doc=True)
 y.float().sum().backward()
bench('TRUNK_FB',trunk_fb,reps=5,warm=2)
def trunk_fwd():
 with torch.no_grad():
  with torch.amp.autocast('cuda',dtype=torch.bfloat16): return m._trunk_batch(pv_b,pd_b,val_b,single_doc=True)
bench('TRUNK_FWD_NOGRAD',trunk_fwd,reps=8,warm=2)
def dec_fb():
 u=torch.randn(4,2048,cfg['d_loc'],device='cuda',dtype=torch.bfloat16,requires_grad=True)
 m.zero_grad(set_to_none=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  ub=u
  for Lb in m.dec: ub=Lb(ub,docs,x)
  lg=nt.rms_norm(ub,m.dec_nf)@(m.head-m.head.mean(1,keepdim=True))
 lg.float().sum().backward()
bench('DEC_HEAD_FB',dec_fb,reps=5,warm=2)
def enc_fb():
 hh=hb2.detach().clone().requires_grad_(True)
 m.zero_grad(set_to_none=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  h=hh
  for L in m.enc: h=L(h,docs,x)
  h=nt.rms_norm(h,m.enc_nf)
 h.float().sum().backward()
bench('ENC_FB_AUTOCAST',enc_fb,reps=5,warm=2)
def patcher_nograd():
 with torch.no_grad():
  with torch.amp.autocast('cuda',dtype=torch.bfloat16): m.patcher(x,docs)
bench('PATCHER_NOGRAD',patcher_nograd,reps=5,warm=2)
print(subprocess.check_output(['nvidia-smi','--query-gpu=clocks.sm,power.draw','--format=csv,noheader']).decode(),flush=True)
