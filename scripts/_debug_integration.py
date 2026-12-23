import os,torch,numpy as np
import binarylm.notokenlm_gen55_native as ntmod
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
rawb=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
segs=np.stack([np.asarray(rawb[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)])
x=torch.from_numpy(segs.astype(np.int64)).cuda()
orig=ntmod._triton_wkv7_recur
cap={}
def wrap(r,lw,k,v,kk,a,reset,lens):
 y=orig(r,lw,k,v,kk,a,reset,lens)
 if 'r' not in cap:
  cap.update(r=r.detach().clone(),lw=lw.detach().clone(),k=k.detach().clone(),v=v.detach().clone(),kk=kk.detach().clone(),a=a.detach().clone(),reset=reset.detach().clone(),lens=lens.detach().clone(),y=y.detach().clone())
 return y
ntmod._triton_wkv7_recur=wrap
with torch.no_grad():
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  lg=m(input_ids=x).logits
ntmod._triton_wkv7_recur=orig
r,lw,k,v,kk,a,reset,lens,y=cap['r'],cap['lw'],cap['k'],cap['v'],cap['kk'],cap['a'],cap['reset'],cap['lens'],cap['y']
print('shapes',r.shape,lw.shape,k.shape,v.shape,kk.shape,a.shape,'dtypes',r.dtype,lw.dtype,k.dtype,v.dtype,kk.dtype,a.dtype,'contig',[t.is_contiguous() for t in (r,lw,k,v,kk,a)],flush=True)
print('reset',reset.shape,reset.dtype,'lens',lens.tolist(),'reset_true_counts',[int(reset[b].sum()) for b in range(reset.shape[0])],flush=True)
for b in range(reset.shape[0]):
 idx=(reset[b]>0.5).nonzero().flatten()
 print('row',b,'reset_idx',idx.tolist(),'vals',reset[b,idx].tolist(),flush=True)
doc=torch.cumsum(reset > 0.5, 1).long() - (reset > 0.5).long()
print('doc unique per row',[doc[b].unique().tolist() for b in range(doc.shape[0])],flush=True)
masks=ntmod._chunk_doc_masks(doc,16)
with torch.no_grad():
 ych,S=ntmod.wkv7_chunked(r,lw,k,v,kk,a,16,doc,masks=masks,mode='blocked',group=4)
for b in range(r.shape[0]):
 n=int(lens[b])
 d=(y[b,:n]-ych[b,:n]).abs()
 print('row',b,'n',n,'maxdiff real',float(d.max()),'mean',float(d.mean()),'pad_y_absmax',float(y[b,n:].abs().max()) if n<r.shape[1] else 0,flush=True)
print('overall max diff',float((y-ych).abs().max()),flush=True)
# also check reset/lens alignment with doc
