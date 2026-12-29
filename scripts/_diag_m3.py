import numpy as np,torch,time,json
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
from binarylm.sscf_joint_diff import JointBitHead, torch_logits_to_bit_logits, bytes_to_bits
from scripts.train_unified_joint_1h import canonical_logits, nt_logits, bytm_dual_view_logits
LN2=np.log(2.0)
p='/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt'
sys=SSCFUnifiedExternalByteSystem(p,device='cuda',load_external=True)
head=JointBitHead(sys.external_config,sys.portable_static_config).cuda().eval()
cfg=sys.external_config
nt_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='notokenlm']
bytm_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='bytelm_local64']
nt=sys._backbones['notokenlm'][1]; by=sys._backbones['bytelm'][1]
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
cal_lo=17_500_000; B,T=4,2048
segs=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
seg=torch.from_numpy(segs.astype(np.int64)).cuda(); tgt=seg[:,1:]
with torch.no_grad(), torch.amp.autocast('cuda',dtype=torch.bfloat16):
 can=canonical_logits(sys,seg,use_autocast=False)
 lgs={str(v['id']):nt_logits(nt,v,seg,use_autocast=False) for v in nt_views}
 dual=bytm_dual_view_logits(by,seg,[56,64])
can_np=can.float().cpu().numpy()
ext_all={}
for v in nt_views:
 vid=str(v['id']); ext_all[vid]=lgs[vid].float().cpu().numpy()
for v in bytm_views:
 vid=str(v['id']); w=int(v.get('local_window',64)); ext_all[vid]=dual[w][:,1:].float().cpu().numpy()
# m2_data
bundle=np.load('/home/ubuntu/data/m3/m2_data.npz')
for j in range(B):
 pref=f'train_calib__{j}'
 X=np.asarray(bundle[pref+'__X'],dtype=np.float32); y=np.asarray(bundle[pref+'__y'],dtype=np.float32); zb=np.asarray(bundle[pref+'__zbase'],dtype=np.float32); rawn=np.asarray(bundle[pref+'__rawn'],dtype=np.float32)
 ext={k:v[j] for k,v in ext_all.items()}
 if j==0:
  _se_save=sys.self_extension
  print('DIAG_PRIORS', sys.external_config['router']['priors'], 'headcfg_is', sys.bit_first_head.cfg is sys.external_config, flush=True)
  sys.self_extension=None
  T=len(segs[j]); zeros=np.zeros((T-1,256),dtype=np.float32)
  extz={k:zeros for k in ext}
  rzz=sys.score_segment(segs[j], X, y, zb, rawn=rawn, canonical_logits=zeros, external_logits=extz)
  print('DIAG_ZERO_SCORE',round(float(rzz['bpb']),6),flush=True)
  sys.self_extension=_se_save
 st=zb+np.concatenate([X,rawn],1)@sys.m3_warm_w
 if j==0:
  from binarylm.sscf_unified import _get_kernels, bpb as _bpb
  hb=sys.bit_first_head; canb,extb=hb.feeder_bits(segs[j],can_np[j],ext)
  fb,fd=hb.fuse(canb,extb)
  Tj=len(segs[j]); zeros2=np.zeros((Tj-1,256),dtype=np.float32); extz2={k:zeros2 for k in ext}
  canbz,extbz=hb.feeder_bits(segs[j],zeros2,extz2); fbz,fdz=hb.fuse(canbz,extbz)
  pr=np.asarray(sys.external_config['router']['priors'],dtype=np.float32)
  pz=hb.route(st,fbz,fdz,extbz,y,base_bits=zb)
  pr_out=hb.route(st,fb,fd,extb,y,base_bits=zb)
  print('MANUAL kind',_get_kernels()[0],'priors0',pr[:2],'pz',round(_bpb(pz,y),6),'pr_out',round(_bpb(pr_out,y),6),'pr_vs_st',float(np.max(np.abs(pr_out-st))),flush=True)
  # also single static only route with dummy all-zero others but real static is st
 res=sys.score_segment(segs[j], X, y, zb, rawn=rawn, canonical_logits=can_np[j], external_logits=ext)
 print('M3',pref,'score',round(float(res['bpb']),6),'st_bpb',round(float(__import__('binarylm.sscf_unified',fromlist=['bpb']).bpb(st,y)),6),'pred_vs_st_rel',round(float(np.std(res['bit_logits']-st)),4),flush=True)
 if j==0:
  se=sys.self_extension; sys.self_extension=None
  res0=sys.score_segment(segs[j], X, y, zb, rawn=rawn, canonical_logits=can_np[j], external_logits=ext)
  sys.self_extension=se
  print('M3_NOEXT',pref,round(float(res0['bpb']),6),'pred_vs_st_max',float(np.max(np.abs(res0['bit_logits']-st))),flush=True)
