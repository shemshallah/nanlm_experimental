import time,torch,numpy as np,torch.nn.functional as F
import binarylm.notokenlm_gen55_native as nt
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
rawb=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8); segs_np=np.stack([np.asarray(rawb[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)])
x=torch.from_numpy(segs_np.astype(np.int64)).cuda(); docs=nt.doc_ids(x)
def sync(): torch.cuda.synchronize()
def timed(name,fn):
 for p in m.parameters(): p.grad=None
 fn(); sync(); t=time.monotonic(); fn(); sync(); print(name,round(time.monotonic()-t,4),flush=True)
with torch.no_grad(): ent=m.patcher(x,docs)
lays=[m._layout(x[i],ent[i],float(m.config.theta)) for i in range(4)]
# build pv_b under autocast? embed under autocast
def get_pv():
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  h_list=[m._embed(segs_np[i],x[i],docs[i])[0] for i in range(4)]
  hb=torch.cat(h_list,0)
  for L in m.enc: hb=L(hb,docs,x)
  hb=nt.rms_norm(hb,m.enc_nf)
  pvs=[];max_n=0
  for i in range(4):
   l=lays[i]; n=l['n_closed']; pdc=docs[i][l['starts']] if n>0 else torch.zeros(0,dtype=torch.long,device='cuda'); pv=m.pool(hb[i:i+1],l['starts'],l['lens'])
   pvs.append((pv,pdc,n)); max_n=max(max_n,n)
  Ch=m.config.chunk; mp=((max_n+Ch-1)//Ch)*Ch
  pvt=[];pdt=[];vt=[]
  for i,(pv,pdc,n) in enumerate(pvs):
   pad=mp-n; pvt.append(F.pad(pv,(0,0,0,pad))); pdt.append(torch.cat([pdc,torch.full((pad,),-5-i,dtype=pdc.dtype,device='cuda')])); vt.append(torch.cat([torch.ones(n,dtype=torch.bool,device='cuda'),torch.zeros(pad,dtype=torch.bool,device='cuda')]))
  return hb,torch.stack(pvt),torch.stack(pdt),torch.stack(vt)
hb,pv_b,pd_b,val_b=get_pv()
# full
def full_fb():
 for p in m.parameters(): p.grad=None
 with torch.amp.autocast('cuda',dtype=torch.bfloat16): lg=m(input_ids=x).logits
 loss=F.cross_entropy(lg[:,:-1].reshape(-1,256).float(),x[:,1:].reshape(-1)); loss.backward()
timed('FULL_FB_AUTOCAST',full_fb)
def trunk_fb():
 pv=pv_b.detach().requires_grad_(True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16): y=m._trunk_batch(pv,pd_b,val_b,single_doc=True)
 y.sum().backward()
timed('TRUNK_FB_AUTOCAST',trunk_fb)
def enc_fb():
 hh=torch.cat([m._embed(segs_np[i],x[i],docs[i])[0] for i in range(4)],0).detach().requires_grad_(True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  h=hh
  for L in m.enc: h=L(h,docs,x)
  h=nt.rms_norm(h,m.enc_nf)
 h.sum().backward()
timed('ENC_EMB_FB_AUTOCAST',enc_fb)
def dec_fb():
 u=torch.randn(4,2048,cfg['d_loc'],device='cuda',dtype=torch.bfloat16,requires_grad=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  ub=u
  for Lb in m.dec: ub=Lb(ub,docs,x)
  lg=nt.rms_norm(ub,m.dec_nf)@m.head
 lg.float().sum().backward()
timed('DEC_FB_AUTOCAST',dec_fb)
