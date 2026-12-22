import torch, numpy as np, math, time
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs, _fusion_experts_from_config
from binarylm.sscf_joint_diff import JointBitHead, torch_logits_to_bit_logits, bytes_to_bits, bayes_router_torch
import scripts.train_unified_joint_1h as JT
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
p='/home/ubuntu/data/ckpt/sscf_unified_external_byte_portable_reasoning_shared_ext.pt'
sys=SSCFUnifiedExternalByteSystem(p,device='cuda',load_external=True,verbose=False)
ext=sys.self_extension
head=JointBitHead(sys.external_config,sys.portable_static_config).cuda().eval()
cfg=sys.external_config; nt=sys._backbones['notokenlm'][1]; by=sys._backbones['bytelm'][1]
nt_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='notokenlm']; by_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='bytelm_local64']; sw=int(sys.portable_static_config.get('local_window',64))
raw=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
calib=np.stack([np.asarray(raw[17_500_000+j*2048:17_500_000+(j+1)*2048],dtype=np.uint8).copy() for j in range(4)])
seg=torch.from_numpy(calib.astype(np.int64)).cuda(); B,T=seg.shape; L=T-1; tgt=seg[:,1:]; y_full=bytes_to_bits(seg); y_flat=y_full.reshape(B,T*8)
for m in [sys.base,sys.wiki_shared,sys.wiki_delta,nt,by,ext]: m.eval()
with torch.no_grad():
 can_lg=JT.canonical_logits(sys,seg)
 canb=torch_logits_to_bit_logits(can_lg,tgt,float(head.temp('canonical')))
 ext_bits={}
 for v in nt_views:
  vid=str(v['id']); lg=JT.nt_logits(nt,v,seg); ext_bits[vid]=torch_logits_to_bit_logits(lg,tgt,float(head.temp(vid)))
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  dual=JT.bytm_dual_view_logits(by,seg,[56,sw])
 for v in by_views:
  vid=str(v['id']); w=int(v.get('local_window',sw)); ext_bits[vid]=torch_logits_to_bit_logits(dual[w][:,1:],tgt,float(head.temp(vid)))
 static_bits=torch_logits_to_bit_logits(dual[sw][:,1:],tgt,float(head.temp('static')))
 fb,fd,sfb=head.fusion_from_bits(canb,ext_bits,static_bits)
 z=head.router_expert_stack(static_bits,fb,fd,sfb,ext_bits,canb); E=z.shape[1]
 zf=z.reshape(B,E,L*8); zfull=torch.nn.functional.pad(zf,(8,0))
 r=bayes_router_torch(zfull,y_flat,head.alpha(),head.gamma(),head.router_priors).reshape(B,T,8)
 slots=head.expert_slots_for_extension(static_bits,canb,ext_bits,fb)
 slots_full=torch.nn.functional.pad(slots,(0,0,8,0))
Z=np.load('/home/ubuntu/data/calib_cache_portable_shared.npz',allow_pickle=False)
print('r_diff_cache',float((r.cpu()-torch.from_numpy(np.stack([Z[f'train_calib__{j}__router'] for j in range(4)]))).abs().max()),flush=True)
print('slots_diff_cache',float((slots_full.cpu()-torch.from_numpy(np.stack([Z[f'train_calib__{j}__expert'] for j in range(4)]))).abs().max()),flush=True)
# per-slot diff
cache_slots=torch.from_numpy(np.stack([Z[f'train_calib__{j}__expert'] for j in range(4)]))
for e in range(15): print('slot',e,float((slots_full[:,e].cpu()-cache_slots[:,e]).abs().max()),flush=True)
# graph eval on cached arrays and on our own arrays
ext.eval()
g=JT.ExtEvalStatefulGraph(ext,batch=4,n_experts=15,chunk=256)
def bpb(pred,y):
 return float(torch.nn.functional.binary_cross_entropy_with_logits(pred.reshape(-1),y.reshape(-1))/math.log(2)*8)
rb_c=torch.from_numpy(cache_slots.new_tensor(0)) if False else torch.from_numpy(np.stack([Z[f'train_calib__{j}__router'] for j in range(4)])).cuda().float()
eb_c=torch.from_numpy(np.stack([Z[f'train_calib__{j}__expert'] for j in range(4)])).cuda().float()
y_c=torch.from_numpy(np.stack([Z[f'train_calib__{j}__y'] for j in range(4)])).cuda().float()
with torch.no_grad():
 out_c=g.run_full(rb_c,eb_c,y_c)
 out_o=g.run_full(r.contiguous(),slots_full.contiguous(),y_full.contiguous())
print('graph_cached_bpb',bpb(out_c[0].cpu(),y_c[0].cpu()),'mean',np.mean([bpb(out_c[j].cpu(),y_c[j].cpu()) for j in range(4)]),flush=True)
print('graph_ours_bpb',bpb(out_o[0].cpu(),y_full[0].cpu()),'mean',np.mean([bpb(out_o[j].cpu(),y_full[j].cpu()) for j in range(4)]),flush=True)
print('out_diff_cached_vs_ours',float((out_c-out_o).abs().max()),flush=True)
