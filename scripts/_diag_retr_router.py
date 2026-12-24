import numpy as np, torch, torch.nn.functional as F, itertools
from binarylm.sscf_external_unified import external_view_specs
from binarylm.sscf_joint_diff import torch_logits_to_bit_logits, bytes_to_bits, bayes_router_torch
LN2=np.log(2.0)
ck=torch.load('/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt',map_location='cpu',weights_only=False)
ext=ck['config']['external_hybrid']; ps=ck['config'].get('portable_static',{})
lgs=torch.load('/home/ubuntu/data/calib_arch1_logits.pt',map_location='cpu')
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
cal_lo=17_500_000; B,T=4,2048
segs=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
seg=torch.from_numpy(segs.astype(np.int64)); tgt=seg[:,1:]; y=bytes_to_bits(seg)
view_t={str(v['id']):float(v.get('bit_temperature',1.0)) for v in external_view_specs(ext)}
def bits(k,temp): return F.pad(torch_logits_to_bit_logits(lgs[k],tgt,temp),(0,0,1,0))
canb=bits('canonical',float(ext['canonical'].get('bit_temperature',1.0)))
nt={vid:bits(vid,view_t[vid]) for vid in view_t if vid.startswith('notokenlm')}
by56=bits('bytelm56',view_t['bytelm56']); static=bits('bytelm64',float(ps.get('bit_temperature',1.0)))
fusion={}
for fe in ext.get('fusion_experts') or []:
 name=str(fe.get('name','wb')); fb=float(fe.get('canonical_weight',0.0))*canb
 for vid,w in (fe.get('external_weights') or {}).items():
  fb=fb+float(w)*(nt[vid] if vid in nt else by56)
 fusion[name]=fb
experts={'static':static,'canonical':canb,'bytelm56':by56}; experts.update(nt); experts.update(fusion)
# retrieval bits
ctx=np.fromfile('/home/ubuntu/data/retr2_b0.f32',dtype=np.float32).reshape(B,T,8)[:,1:]
ctx_full=torch.zeros((B,T,8)); ctx_full[:,1:,:]=torch.from_numpy(ctx)
cmeta=np.fromfile('/home/ubuntu/data/retr2_meta.i32',dtype=np.int32).reshape(B,T)[:,1:]
corder=(cmeta>>24)
ctx_gated=ctx_full.clone(); ctx_gated[:,1:,:]*=torch.from_numpy((corder>=8).astype(np.float32))[:,:,None]
word=np.fromfile('/home/ubuntu/data/wretr_b0.f32',dtype=np.float32).reshape(B,T,8)[:,1:]
wmeta=np.fromfile('/home/ubuntu/data/wretr_meta.i32',dtype=np.int32).reshape(B,T)[:,1:]
wlen=(wmeta>>24)
word_full=torch.zeros((B,T,8)); word_full[:,1:,:]=torch.from_numpy(word)
word_gated=word_full.clone(); word_gated[:,1:,:]*=torch.from_numpy((wlen>=4).astype(np.float32))[:,:,None]
experts['ctx_retr']=ctx_full; experts['ctx_gate']=ctx_gated; experts['word_retr']=word_full; experts['word_gate']=word_gated
r=ext['router']; cur=list(r['experts']); cur_pri=list(r['priors'])
def ev(names,priors,alpha,gamma):
 z=torch.stack([experts[n].reshape(B,-1) for n in names],1) # [B,E,T*8]
 out=bayes_router_torch(z,y.reshape(B,-1),torch.tensor(alpha),torch.tensor(gamma),torch.tensor(priors,dtype=torch.float32))
 out=out.reshape(B,T,8)
 full=float(F.binary_cross_entropy_with_logits(out,y).item()/LN2*8)
 tail=float(F.binary_cross_entropy_with_logits(out[:,1:],y[:,1:]).item()/LN2*8)
 return full,tail
# map cur names
cur_m=[('static' if n in ('static_warm','st') else n) for n in cur]
print('CUR',ev(cur_m,cur_pri,r['alpha'],r['gamma']),flush=True)
base7=cur_m[:7] # static and 5 wb + bytelm
for label,names in [
 ('base7+syn20',base7+['syn20']),
 ('base7+syn20+ctx',base7+['syn20','ctx_retr']),
 ('base7+syn20+word',base7+['syn20','word_retr']),
 ('base7+syn20+wordgate',base7+['syn20','word_gate']),
 ('base7+syn20+ctxgate',base7+['syn20','ctx_gate']),
 ('base7+syn20+word+ctx',base7+['syn20','word_retr','ctx_retr']),
 ('base7+syn20+wordgate+ctxgate',base7+['syn20','word_gate','ctx_gate']),
 ('current+word',cur_m+['word_retr']),
 ('current+ctx',cur_m+['ctx_retr']),
 ('current+word+ctx',cur_m+['word_retr','ctx_retr']),
 ('all15+word+ctx',['static','canonical']+sorted(nt.keys())+['bytelm56']+sorted(fusion.keys())+['word_gate','ctx_gate']),
]:
 pri=[0.0]*len(names)
 # keep static prior high like config
 if names[0]=='static': pri[0]=8192.0
 for a in [1.5,1.98]:
  for g in [0.949,0.97,0.985]:
   full,tail=ev(names,pri,a,g)
   print(label,'a',a,'g',g,'full',round(full,6),'tail',round(tail,6),flush=True)
