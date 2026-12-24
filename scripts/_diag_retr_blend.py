import numpy as np, torch, torch.nn.functional as F, time
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs, _fusion_experts_from_config
from binarylm.sscf_joint_diff import JointBitHead, torch_logits_to_bit_logits, bytes_to_bits, bayes_router_torch
from scripts.train_unified_joint_1h import canonical_logits, nt_logits, bytm_dual_view_logits
LN2=np.log(2.0)
p='/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt'
sys=SSCFUnifiedExternalByteSystem(p,device='cuda',load_external=True)
head=JointBitHead(sys.external_config,sys.portable_static_config).cuda().eval()
cfg=sys.external_config
nt_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='notokenlm']
bytm_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='bytelm_local64']
static_window=int(sys.portable_static_config.get('local_window',64))
nt=sys._backbones['notokenlm'][1]; by=sys._backbones['bytelm'][1]
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
cal_lo=17_500_000; B,T=4,2048
segs=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
seg=torch.from_numpy(segs.astype(np.int64)).cuda(); tgt=seg[:,1:]; yb=bytes_to_bits(tgt); y_full=bytes_to_bits(seg)
with torch.no_grad(), torch.amp.autocast('cuda',dtype=torch.bfloat16):
 can=canonical_logits(sys,seg,use_autocast=False)
 lgs={str(v['id']):nt_logits(nt,v,seg,use_autocast=False) for v in nt_views}
 dual=bytm_dual_view_logits(by,seg,[56,64])
with torch.no_grad():
 canb=torch_logits_to_bit_logits(can,tgt,head.temp('canonical'))
 ext_bits={str(v['id']):torch_logits_to_bit_logits(lgs[str(v['id'])],tgt,head.temp(str(v['id']))) for v in nt_views}
 for v in bytm_views:
  vid=str(v['id']); w=int(v.get('local_window',static_window)); ext_bits[vid]=torch_logits_to_bit_logits(dual[w][:,1:],tgt,head.temp(vid))
 static_bits=torch_logits_to_bit_logits(dual[64][:,1:],tgt,head.temp('static'))
 fusion_bits,fd,sfb=head.fusion_from_bits(canb,ext_bits,static_bits)
 z=head.router_expert_stack(static_bits,fusion_bits,fd,sfb,ext_bits,canb)
 zfull=F.pad(z.reshape(B,z.shape[1],(T-1)*8),(8,0))
 rflat=bayes_router_torch(zfull,y_full.reshape(B,T*8),head.alpha(),head.gamma(),head.router_priors)
 router_bits=rflat.reshape(B,T,8)[:,1:,:]
retr=torch.from_numpy(np.load('/home/ubuntu/data/retr_calib_bits.npy')).float().cuda()
meta=torch.from_numpy(np.load('/home/ubuntu/data/retr_calib_meta.npy'))
orders=(meta>>24).long(); counts=(meta&0xffffff).float()
def bpb(z,y=yb): return float(F.binary_cross_entropy_with_logits(z,y).item()/LN2*8.0)
print('ROUTER',round(bpb(router_bits),6),'RETR',round(bpb(retr),6),flush=True)
# grid scale of retr added to router
for w in [0.0,0.02,0.05,0.1,0.2,0.4]:
 print('ADD',w,round(bpb(router_bits+w*retr),6),flush=True)
# logistic combine per order counts; fit on segments 0,1 evaluate 2,3 and reverse
def fit_linear(X,y,steps=100): # X [N,F] float, minimize BCE with w,b
 w=torch.zeros(X.shape[1],device=X.device,requires_grad=True); b=torch.zeros((),device=X.device,requires_grad=True)
 opt=torch.optim.Adam([w,b],lr=0.05)
 for _ in range(steps):
  loss=F.binary_cross_entropy_with_logits(X@w+b,y); opt.zero_grad(); loss.backward(); opt.step()
 return w.detach(),b.detach()
# features: router_bits, retr logits scaled and gated by orders, counts
r=router_bits; rb=yb
feats=[r,retr,torch.log1p(counts)[...,None].expand_as(retr),retr*(orders[...,None]>=8).float(),retr*(counts[...,None]<10).float(),retr*(counts[...,None]>=10).float()*(counts[...,None]<100).float(),retr*(counts[...,None]>=100).float()]
X=torch.stack(feats,-1) # B,L,8,F
for tr_idx,te_idx in [([0,1],[2,3]),([2,3],[0,1])]:
 w,b=fit_linear(X[tr_idx].reshape(-1,X.shape[-1]),rb[tr_idx].reshape(-1),300)
 pred=(X[te_idx]@w+b).reshape(2,T-1,8)
 print('LINEAR_HOLD',tr_idx,te_idx,round(bpb(pred,rb[te_idx]),6),flush=True)
# oracle linear fit on all calib (diagnostic upper bound)
w,b=fit_linear(X.reshape(-1,X.shape[-1]),rb.reshape(-1),500)
pred=(X@w+b).reshape(B,T-1,8)
print('LINEAR_ALL',round(bpb(pred),6),flush=True)
