import torch,numpy as np
import binarylm.notokenlm_gen55_native as nt
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
rawb=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
segs=np.stack([np.asarray(rawb[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)])
x=torch.from_numpy(segs.astype(np.int64)).cuda()
orig=nt._triton_wkv7_recur; cnt=[0]
def wrap(r,lw,k,v,kk,a,reset,lens):
 y=orig(r,lw,k,v,kk,a,reset,lens)
 with torch.no_grad():
  doc=torch.cumsum(reset>0.5,1).long()-1
  masks=nt._chunk_doc_masks(doc,16)
  with torch.amp.autocast('cuda',enabled=False):
   ych,_=nt._wkv7_chunked_pure(r.float(),lw.float(),k.float(),v.float(),kk.float(),a.float(),16,masks,mode='blocked',group=4)
  mask=torch.zeros_like(r,dtype=torch.bool)
  for b in range(r.shape[0]): mask[b,:int(lens[b])]=True
  d=(y-ych)[mask].abs()
  print('WKV call',cnt[0],'ymax',float(y[mask].abs().max()),'diffmax',float(d.max()),'diffmean',float(d.mean()),'lwminmax',float(lw.min()),float(lw.max()),'vmax',float(v.abs().max()),flush=True)
 cnt[0]+=1
 return y
nt._triton_wkv7_recur=wrap
with torch.no_grad():
 with torch.amp.autocast('cuda',dtype=torch.bfloat16): lg=m(input_ids=x).logits
nt._triton_wkv7_recur=orig
