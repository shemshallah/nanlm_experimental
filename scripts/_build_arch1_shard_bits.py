import time, numpy as np, torch, torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
from binarylm.sscf_joint_diff import JointBitHead, bayes_router_torch, bytes_to_bits, torch_logits_to_bit_logits
from scripts.train_unified_joint_1h import canonical_logits, nt_logits, bytm_dual_view_logits
LN2=np.log(2.0)
ck=torch.load('/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt',map_location='cpu',weights_only=False)
sys=SSCFUnifiedExternalByteSystem(ck,device='cuda',verbose=False,load_external=True)
head=JointBitHead(sys.external_config,sys.portable_static_config).cuda().eval()
cfg=sys.external_config
nt_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='notokenlm']
bytm_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='bytelm_local64']
static_window=int(sys.portable_static_config.get('local_window',64))
nt=sys._backbones['notokenlm'][1]; by=sys._backbones['bytelm'][1]
arr=np.fromfile('/home/ubuntu/data/wikishards_queries.bin',dtype=np.uint8).reshape(-1,2048)
N=arr.shape[0]; B=4; T=2048
router_list=[]; expert_list=[]; y_list=[]
t0=time.monotonic()
with torch.no_grad():
 for bi in range(0,N,B):
  segs=arr[bi:bi+B]; b=len(segs)
  seg=torch.from_numpy(segs.astype(np.int64)).cuda(); tgt=seg[:,1:]; y_full=bytes_to_bits(seg)
  with torch.amp.autocast('cuda',dtype=torch.bfloat16):
   can=canonical_logits(sys,seg,use_autocast=False)
   lgs={str(v['id']):nt_logits(nt,v,seg,use_autocast=False) for v in nt_views}
   dual=bytm_dual_view_logits(by,seg,sorted(set([int(v.get('local_window',static_window)) for v in bytm_views]+[static_window])))
  canb=torch_logits_to_bit_logits(can,tgt,head.temp('canonical'))
  ext_bits={}
  for v in nt_views:
   vid=str(v['id']); ext_bits[vid]=torch_logits_to_bit_logits(lgs[vid],tgt,head.temp(vid))
  for v in bytm_views:
   vid=str(v['id']); w=int(v.get('local_window',static_window)); ext_bits[vid]=torch_logits_to_bit_logits(dual[w][:,1:],tgt,head.temp(vid))
  static_bits=torch_logits_to_bit_logits(dual[static_window][:,1:],tgt,head.temp('static'))
  fbs,fd,sfb=head.fusion_from_bits(canb,ext_bits,static_bits)
  z=head.router_expert_stack(static_bits,fbs,fd,sfb,ext_bits,canb)
  E=z.shape[1]; zfull=F.pad(z.reshape(b,E,(T-1)*8),(8,0))
  rflat=bayes_router_torch(zfull,y_full.reshape(b,T*8),head.alpha(),head.gamma(),head.router_priors)
  router=rflat.reshape(b,T,8)
  slots=head.expert_slots_for_extension(static_bits,canb,ext_bits,fbs) # [b,15,T-1,8]
  slots_full=F.pad(slots,(0,0,1,0))
  router_list.append(router.cpu().half()); expert_list.append(slots_full.cpu().half()); y_list.append(y_full.cpu().half())
  if (bi//B)%5==0: print('BATCH',bi,'/',N,'sec',round(time.monotonic()-t0,1),flush=True)
router=torch.cat(router_list,0); experts=torch.cat(expert_list,0); y=torch.cat(y_list,0)
torch.save({'router_bits':router,'expert_bits':experts,'y_bits':y},'/home/ubuntu/data/arch1_wikishard_cache.pt')
def bpb(z):
 z=z.float(); yf=y.float(); p=torch.sigmoid(z)
 p0=torch.sigmoid(z[:,0]); pt=torch.sigmoid(z[:,1:]); yt=yf[:,1:]
 loss=-(yt*torch.log(pt.clamp_min(1e-9))+(1-yt)*torch.log((1-pt).clamp_min(1e-9))).mean()/LN2*8
 return float(loss)
print('DONE N',N,'router tail bpb',round(bpb(router),6),'experts',experts.shape,flush=True)
