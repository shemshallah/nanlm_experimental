import numpy as np, torch, torch.nn.functional as F, math
from binarylm.sscf_external_unified import external_view_specs
from binarylm.sscf_joint_diff import torch_logits_to_bit_logits, bytes_to_bits, bayes_router_torch
LN2=math.log(2.0)
dev=torch.device('cuda')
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
# retr3 alpha1 index 3
ctx=np.fromfile('/home/ubuntu/data/retr3_a3.f32',dtype=np.float32).reshape(B,T,8)[:,1:].copy(); ctx_full=torch.zeros((B,T,8)); ctx_full[:,1:,:]=torch.from_numpy(ctx)
meta=np.fromfile('/home/ubuntu/data/retr3_meta.i32',dtype=np.int32).reshape(B,T)[:,1:]
order=torch.from_numpy((meta>>24).astype(np.float32)); count=torch.from_numpy((meta&0xffffff).astype(np.float32))
word=np.fromfile('/home/ubuntu/data/wretr_b0.f32',dtype=np.float32).reshape(B,T,8)[:,1:]; word_full=torch.zeros((B,T,8)); word_full[:,1:,:]=torch.from_numpy(word)
wmeta=np.fromfile('/home/ubuntu/data/wretr_meta.i32',dtype=np.int32).reshape(B,T)[:,1:]; wlen=torch.from_numpy((wmeta>>24).astype(np.float32))
# router with ctx
zb_stack=torch.stack([experts[n].reshape(B,-1).to(dev) for n in cur_m],1).float()
z=torch.cat([zb_stack, ctx_full.reshape(B,-1).to(dev).unsqueeze(1)],1)
pri=torch.tensor(list(cur_pri)+[0.0],dtype=torch.float32,device=dev)
Rnew=bayes_router_torch(z,Y.reshape(B,-1),torch.tensor(1.5,device=dev),torch.tensor(0.949,device=dev),pri).reshape(B,T,8)
Rbase=bayes_router_torch(zb_stack,Y.reshape(B,-1),torch.tensor(r['alpha'],device=dev),torch.tensor(r['gamma'],device=dev),torch.tensor(cur_pri,dtype=torch.float32,device=dev)).reshape(B,T,8)
def bp(zb): return float(F.binary_cross_entropy_with_logits(zb,Y).item()/LN2*8)
print('Rbase full',bp(Rbase),'Rnew full',bp(Rnew),'tail',float(F.binary_cross_entropy_with_logits(Rnew[:,1:],Y[:,1:]).item()/LN2*8),flush=True)
# features per [B,T,8] tail use t>=1
R=Rnew[:,1:].float(); C=ctx_full[:,1:].float().to(dev); W=word_full[:,1:].float().to(dev)
od=order.unsqueeze(-1).expand(-1,-1,8).to(dev); ct=torch.log1p(count).unsqueeze(-1).expand(-1,-1,8).to(dev)
wl=wlen.unsqueeze(-1).expand(-1,-1,8).to(dev)
hw=(wlen>=4).float().unsqueeze(-1).to(dev)
feats=[torch.ones_like(R), R, C, C*(od>=8).float(), C*(od>=12).float(), C*(od>=16).float(), C*(count==1).float().unsqueeze(-1).to(dev), C*((count>=2)&(count<10)).float().unsqueeze(-1).to(dev), C*(count>=10).float().unsqueeze(-1).to(dev),
       torch.log1p(torch.abs(C)), W*hw, W*(wl>=6).float()]
X=torch.stack(feats,-1).to(dev); Yt=Y[:,1:].float().to(dev)
print('X',X.shape,flush=True)
def fit(tr,te):
 Xtr=X[tr].reshape(-1,X.shape[-1]); Ytr=Yt[tr].reshape(-1); Rtr=R[tr].reshape(-1)
 Xte=X[te].reshape(-1,X.shape[-1]); Yte=Yt[te].reshape(-1); Rte=R[te].reshape(-1)
 # linear residual model with L2, solve via LBFGS
 w=torch.zeros(X.shape[-1],device=dev,requires_grad=True)
 opt=torch.optim.LBFGS([w],lr=0.5,max_iter=100,line_search_fn='strong_wolfe')
 def closure():
  opt.zero_grad(); out=Rtr+Xtr@w; loss=F.binary_cross_entropy_with_logits(out,Ytr)+1e-2*(w[1:]**2).sum(); loss.backward(); return loss
 opt.step(closure)
 with torch.no_grad():
  outte=Rte+Xte@w; outtr=Rtr+Xtr@w
  print('tr',tr,'te',te,'val',round(float(F.binary_cross_entropy_with_logits(outte,Yte).item()/LN2*8),6),'train',round(float(F.binary_cross_entropy_with_logits(outtr,Ytr).item()/LN2*8),6),'w', [round(float(v),3) for v in w[:10]],flush=True)
for tr,te in [([0,1],[2,3]),([2,3],[0,1]),([0,2],[1,3])]: fit(tr,te)
