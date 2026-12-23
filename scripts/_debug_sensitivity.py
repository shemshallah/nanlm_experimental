import torch,numpy as np
import binarylm.notokenlm_gen55_native as nt
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
rawb=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
segs=np.stack([np.asarray(rawb[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)])
x=torch.from_numpy(segs.astype(np.int64)).cuda()
orig=nt._triton_wkv7_recur
def chunked_ref(r,lw,k,v,kk,a,reset,lens):
 with torch.amp.autocast('cuda',enabled=False):
  doc=torch.cumsum(reset>0.5,1).long()-1
  masks=nt._chunk_doc_masks(doc,16)
  ych,_=nt._wkv7_chunked_pure(r,lw,k,v,kk,a,16,masks,mode='blocked',group=4)
 return ych
def run(fn):
 nt._triton_wkv7_recur=fn
 with torch.no_grad():
  with torch.amp.autocast('cuda',dtype=torch.bfloat16): lg=m(input_ids=x).logits
 return lg.detach().float()
base=run(chunked_ref)
base2=run(chunked_ref)
print('repeat chunked max/mean',float((base-base2).abs().max()),float((base-base2).abs().mean()),flush=True)
none=run(None)
print('chunked_ref vs model_none max/mean',float((base-none).abs().max()),float((base-none).abs().mean()),flush=True)
tri=run(orig)
print('chunked vs tri logits max/mean',float((base-tri).abs().max()),float((base-tri).abs().mean()),flush=True)
for eps in [0.0,1e-7,1e-6,1e-5,1e-4]:
 torch.manual_seed(0)
 def noisy(r,lw,k,v,kk,a,reset,lens,eps=eps):
  y=chunked_ref(r,lw,k,v,kk,a,reset,lens)
  return y + eps*torch.randn_like(y)
 lg=run(noisy)
 print('noise',eps,'logits max/mean vs base',float((base-lg).abs().max()),float((base-lg).abs().mean()),flush=True)
# compare trunk latents directly via wrapper
def capture(fn):
 nt._triton_wkv7_recur=fn
 cap={}
 orig_tb=m._trunk_batch
 def wrap(pv,pdoc,valid,single_doc=False):
  out=orig_tb(pv,pdoc,valid,single_doc=single_doc)
  cap['out']=out.detach().clone(); cap['valid']=valid.detach().clone()
  return out
 m._trunk_batch=wrap
 with torch.no_grad():
  with torch.amp.autocast('cuda',dtype=torch.bfloat16): m(input_ids=x)
 m._trunk_batch=orig_tb
 return cap
cb=capture(chunked_ref); tb=capture(orig)
mask=cb['valid']
print('trunk latents max/mean on real',float((cb['out']-tb['out'])[mask].abs().max()),float((cb['out']-tb['out'])[mask].abs().mean()),flush=True)
nt._triton_wkv7_recur=orig
