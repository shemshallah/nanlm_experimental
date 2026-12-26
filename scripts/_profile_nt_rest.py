import os,time,torch,numpy as np,torch.nn.functional as F
import binarylm.notokenlm_gen55_native as nt
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
p='/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt'; raw=torch.load(p,map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; sd=raw['weights']['notokenlm']
m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(sd,strict=True); m.cuda().train(); m.config.theta=2.4163
rawb=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
segs=[np.asarray(rawb[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)]
x=torch.from_numpy(np.stack(segs).astype(np.int64)).cuda(); segs_np=np.stack(segs)
def sync(): torch.cuda.synchronize()
def timed(name,fn):
 fn(); sync(); t=time.monotonic(); r=fn(); sync(); print(name,round(time.monotonic()-t,4),flush=True); return r
# forward stages with no_grad for attribution
with torch.no_grad():
 ent=timed('patcher_no_grad',lambda:m.patcher(x,nt.doc_ids(x)))
 docs=nt.doc_ids(x)
 lays=[m._layout(x[i],ent[i],float(m.config.theta)) for i in range(4)]
 def emb():
  return [m._embed(segs_np[i],x[i],docs[i]) for i in range(4)]
 e=timed('embed_no_grad',emb)
 h_list=[z[0] for z in e]; hb=torch.cat(h_list,0)
 def enc():
  h=hb
  for L in m.enc: h=L(h,docs,x)
  return nt.rms_norm(h,m.enc_nf)
 hb2=timed('enc_no_grad',enc)
 def pool():
  for i in range(4):
   l=lays[i]; n=l['n_closed']; m.pool(hb2[i:i+1],l['starts'],l['lens'])
 timed('pool_no_grad',pool)
 # full forward no_grad
 def fwd():
  with torch.amp.autocast('cuda',dtype=torch.bfloat16): return m(input_ids=x).logits
 timed('FULL_FWD_NOGRAD',fwd)
# forward with grad and backward split
m.zero_grad(set_to_none=True)
def fw():
 with torch.amp.autocast('cuda',dtype=torch.bfloat16): return m(input_ids=x).logits
lg=timed('FULL_FWD_GRAD',fw)
def ce():
 return F.cross_entropy(lg[:,:-1].reshape(-1,256).float(),x[:,1:].reshape(-1))
loss=timed('CE_FWD',ce)
def bwd(): loss.backward()
timed('BWD_ALL',bwd)
