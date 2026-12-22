import torch, numpy as np, math, argparse, time
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
from binarylm.sscf_joint_diff import JointBitHead, torch_logits_to_bit_logits, bytes_to_bits, bayes_router_torch
import scripts.train_unified_joint_1h as JT
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
p='/home/ubuntu/data/ckpt/sscf_unified_external_byte_portable_reasoning_shared_ext.pt'
sys=SSCFUnifiedExternalByteSystem(p,device='cuda',load_external=True,verbose=False)
ext=sys.self_extension
for m in [sys.base,sys.wiki_shared,sys.wiki_delta,sys._backbones['notokenlm'][1],sys._backbones['bytelm'][1],ext]: m.train(); [q.requires_grad_(True) for q in m.parameters()]
for q in sys._backbones['notokenlm'][1].patcher.parameters(): q.requires_grad_(False)
head=JointBitHead(sys.external_config,sys.portable_static_config).cuda().train()
cfg=sys.external_config; nt=sys._backbones['notokenlm'][1]; by=sys._backbones['bytelm'][1]
nt_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='notokenlm']; by_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='bytelm_local64']; static_window=int(sys.portable_static_config.get('local_window',64))
B,T,T_ext=4,2048,256; n_slots=15
rb_s=torch.zeros(B,T_ext,8,device='cuda',requires_grad=True); eb_s=torch.zeros(B,n_slots,T_ext,8,device='cuda',requires_grad=True); yb_s=torch.zeros(B,T_ext,8,device='cuda')
wrapper=JT.ExtTrainWrapper(ext); t=time.monotonic(); extg=torch.cuda.make_graphed_callables(wrapper,(rb_s,eb_s,yb_s),num_warmup_iters=1); torch.cuda.synchronize(); print('capture',round(time.monotonic()-t,1),flush=True); del rb_s,eb_s,yb_s; torch.cuda.empty_cache()
a=argparse.Namespace(seq=2048,wiki_weight=0.35,seed=7101,wiki_train='/home/ubuntu/data/v3data/wiki.train.raw',general_dir='/home/ubuntu/data/general_train',cal_lo=17_500_000,cal_hi=17_508_192,holdout_bytes=2_000_000)
sampler=JT.CorpusSampler(a); seg=sampler.sample_batch(B)[0].cuda(); tgt=seg[:,1:]; y_full=bytes_to_bits(seg); y_flat=y_full.reshape(B,T*8)
with torch.amp.autocast('cuda',dtype=torch.bfloat16):
 can_lg=JT.canonical_logits(sys,seg,use_autocast=False)
 nt_lg=JT.nt_logits(nt,nt_views[0],seg,use_autocast=False)
 dual=JT.bytm_dual_view_logits(by,seg,[56,64])
canb=torch_logits_to_bit_logits(can_lg,tgt,head.temp('canonical')); ext_bits={}
for v in nt_views:
 vid=str(v['id'])
 if vid=='notokenlm_ft18': ext_bits[vid]=torch_logits_to_bit_logits(nt_lg,tgt,head.temp(vid))
 else:
  with torch.no_grad(): ext_bits[vid]=torch_logits_to_bit_logits(nt_lg.detach(),tgt,head.temp(vid).detach())
for v in by_views:
 vid=str(v['id']); w=int(v.get('local_window',static_window)); ext_bits[vid]=torch_logits_to_bit_logits(dual[w][:,1:],tgt,head.temp(vid))
static_bits=torch_logits_to_bit_logits(dual[static_window][:,1:],tgt,head.temp('static'))
fb,fd,sfb=head.fusion_from_bits(canb,ext_bits,static_bits); z=head.router_expert_stack(static_bits,fb,fd,sfb,ext_bits,canb)
z_flat=z.reshape(B,z.shape[1],(T-1)*8); z_full=torch.nn.functional.pad(z_flat,(8,0)); r_flat=bayes_router_torch(z_full,y_flat,head.alpha(),head.gamma(),head.router_priors); router_bits=r_flat.reshape(B,T,8)
ce_router=torch.nn.functional.binary_cross_entropy_with_logits(router_bits[:,1:],y_full[:,1:]);
slots=head.expert_slots_for_extension(static_bits,canb,ext_bits,fb); slots_full=torch.nn.functional.pad(slots,(0,0,8,0))
starts=torch.randint(1,T-T_ext+1,(B,),device='cuda'); ar=torch.arange(T_ext,device='cuda'); idx=starts[:,None]+ar[None,:]
rb_sl=torch.gather(router_bits,1,idx[:,:,None].expand(-1,-1,8)).contiguous(); y_sl=torch.gather(y_full,1,idx[:,:,None].expand(-1,-1,8)).contiguous(); eb_idx=idx[:,None,:,None].expand(B,slots_full.shape[1],T_ext,8); eb_sl=torch.gather(slots_full,2,eb_idx).contiguous()
out_ext,aux=extg(rb_sl,eb_sl,y_sl); ce_ext=torch.nn.functional.binary_cross_entropy_with_logits(out_ext,y_sl); loss=ce_router+ce_ext+aux
print('forward',float(loss),float(ce_router),float(ce_ext),float(aux),flush=True)
loss.backward()
for name,mod in [('canon_base',sys.base),('wiki_shared',sys.wiki_shared),('wiki_delta',sys.wiki_delta),('nt',nt),('by',by),('ext',ext),('head',head)]:
 gs=[(pn,q.grad) for pn,q in mod.named_parameters() if q.grad is not None]
 bad=[(pn,int(torch.isnan(g).sum()),int(torch.isinf(g).sum()),float(g.detach().float().nan_to_num().abs().max())) for pn,g in gs if not torch.isfinite(g).all()]
 mx=max([float(g.abs().max()) for _,g in gs if torch.isfinite(g).all()] or [0]); nn=sum(1 for _,g in gs if torch.isfinite(g).all()); print(name,'n',len(gs),'finite',nn,'max',mx,'bad',bad[:5],flush=True)
print('base big grads',flush=True)
for pn,q in sys.base.named_parameters():
 if q.grad is not None:
  m=float(q.grad.detach().float().nan_to_num().abs().max())
  if m>100 or not torch.isfinite(q.grad).all(): print(' ',pn,'gradmax',m,'finite',bool(torch.isfinite(q.grad).all()),flush=True)
