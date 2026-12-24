import numpy as np, torch, torch.nn.functional as F, math
from binarylm.sscf_external_unified import external_view_specs
from binarylm.sscf_joint_diff import torch_logits_to_bit_logits, bytes_to_bits, bayes_router_torch
LN2=math.log(2.0); dev=torch.device('cuda')
ck=torch.load('/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt',map_location='cpu',weights_only=False)
ext=ck['config']['external_hybrid']; ps=ck['config'].get('portable_static',{})
lgs=torch.load('/home/ubuntu/data/calib_arch1_logits.pt',map_location='cpu')
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
cal_lo=17_500_000; B,T=4,2048
segs=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
seg=torch.from_numpy(segs.astype(np.int64)); tgt=seg[:,1:]; y=bytes_to_bits(seg); Y=y.to(dev)
view_t={str(v['id']):float(v.get('bit_temperature',1.0)) for v in external_view_specs(ext)}
def bits(k,temp): return F.pad(torch_logits_to_bit_logits(lgs[k],tgt,temp),(0,0,1,0))
canb=bits('canonical',float(ext['canonical'].get('bit_temperature',1.0)))
nt={vid:bits(vid,view_t[vid]) for vid in view_t if vid.startswith('notokenlm')}
by56=bits('bytelm56',view_t['bytelm56']); static=bits('bytelm64',float(ps.get('bit_temperature',1.0)))
fusion={}
for fe in ext.get('fusion_experts') or []:
 name=str(fe.get('name','wb')); fb=float(fe.get('canonical_weight',0.0))*canb
 for vid,w in (fe.get('external_weights') or {}).items(): fb=fb+float(w)*(nt[vid] if vid in nt else by56)
 fusion[name]=fb
experts={'static':static,'canonical':canb,'bytelm56':by56}; experts.update(nt); experts.update(fusion)
r=ext['router']; cur=list(r['experts']); cur_pri=list(r['priors']); cur_m=[('static' if n in ('static_warm','st') else n) for n in cur]
zb=torch.stack([experts[n].reshape(B,-1).to(dev) for n in cur_m],1).float()
def load_full(path):
 b=np.fromfile(path,dtype=np.float32).reshape(B,T,8)[:,1:].copy(); full=torch.zeros((B,T,8)); full[:,1:,:]=torch.from_numpy(b); return full.to(dev)
ctx=load_full('/home/ubuntu/data/retr3_a3.f32')
word=load_full('/home/ubuntu/data/wretr_b0.f32')
meta_full=np.zeros((B,T),dtype=np.int32); meta_full[:,1:]=np.fromfile('/home/ubuntu/data/retr3_meta.i32',dtype=np.int32).reshape(B,T)[:,1:]
order=torch.from_numpy((meta_full>>24).astype(np.float32)).to(dev)[...,None]
count=torch.from_numpy((meta_full&0xffffff).astype(np.float32)).to(dev)[...,None]
wmeta_full=np.zeros((B,T),dtype=np.int32); wmeta_full[:,1:]=np.fromfile('/home/ubuntu/data/wretr_meta.i32',dtype=np.int32).reshape(B,T)[:,1:]
wlen=torch.from_numpy((wmeta_full>>24).astype(np.float32)).to(dev)[...,None]
def ev(extra,alpha=1.5,gamma=0.949,extra_names=None):
 z=torch.cat([zb]+[x.reshape(B,-1).to(dev).float().unsqueeze(1) for x in extra],1)
 pri=torch.tensor(list(cur_pri)+[0.0]*len(extra),dtype=torch.float32,device=dev)
 out=bayes_router_torch(z,Y.reshape(B,-1),torch.tensor(alpha,device=dev),torch.tensor(gamma,device=dev),pri).reshape(B,T,8)
 full=float(F.binary_cross_entropy_with_logits(out,Y).item()/LN2*8)
 tail=float(F.binary_cross_entropy_with_logits(out[:,1:],Y[:,1:]).item()/LN2*8)
 return out,full,tail
Rnew,full,tail=ev([ctx]); print('CTX1.0',round(full,6),round(tail,6),flush=True)
for a in [1.2,1.35,1.5,1.65,1.8]:
 for g in [0.93,0.94,0.949,0.955,0.965]:
  _,f,t=ev([ctx],a,g)
  print('GRID a',a,'g',g,round(f,6),round(t,6),flush=True)
# temperature scale ctx
for sc in [0.75,1.1,1.25,1.5]:
 _,f,t=ev([ctx*sc]); print('CTXSCALE',sc,round(f,6),round(t,6),flush=True)
# combine word into ctx single expert
wg=word*((wlen>=4).float())
for w in [0.1,0.25,0.5,1.0]:
 _,f,t=ev([ctx+w*wg]); print('COMB_ADD',w,round(f,6),round(t,6),flush=True)
 p1=torch.sigmoid(ctx); p2=torch.sigmoid(word);
 for w in [0.05,0.1,0.2,0.3]:
  pm=(1-w)*p1+w*p2; c=torch.log(pm.clamp(1e-6,1-1e-6)/(1-pm.clamp(1e-6,1-1e-6)))
  _,f,t=ev([c]); print('COMB_PROB',w,round(f,6),round(t,6),flush=True)
# gated ctx by order
for k in [8,10,12,16]:
 gctx=ctx*(order>=k).float()
 _,f,t=ev([gctx]); print('CTXGATE',k,round(f,6),round(t,6),flush=True)
# additive correction on Rnew with ctx gated
def bp(z): return float(F.binary_cross_entropy_with_logits(z,Y).item()/LN2*8)
for k in [0,8,12,16]:
 for w in [0.02,0.05,0.1]:
  gate=(order>=k).float() if k>0 else 1.0
  print('RADD',k,w,round(bp(Rnew+w*ctx*gate),6),flush=True)
# fit per-order residual weights on all calib? diagnostic upper bound via grid only additive uniform per order additive not train
