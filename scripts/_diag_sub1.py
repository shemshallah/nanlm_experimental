import json,time,torch,numpy as np,torch.nn.functional as F
from pathlib import Path
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs, _fusion_experts_from_config
from binarylm.sscf_joint_diff import JointBitHead, torch_logits_to_bit_logits, bytes_to_bits, bayes_router_torch
from scripts.train_unified_joint_1h import canonical_logits, nt_logits, set_nt_view, bytm_dual_view_logits, ExtEvalStatefulGraph, evaluate_unified
from binarylm.sscf_self_v6 import CausalCountMemory
LN2=np.log(2.0)
p='/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt'
raw=torch.load(p,map_location='cpu',weights_only=False)
sys=SSCFUnifiedExternalByteSystem(p,device='cuda',load_external=True)
head=JointBitHead(sys.external_config,sys.portable_static_config).cuda().eval()
cfg=sys.external_config
nt_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='notokenlm']
bytm_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='bytelm_local64']
static_window=int(sys.portable_static_config.get('local_window',64))
ext_keys=sorted([str(v['id']) for v in external_view_specs(cfg)])
fusion_keys=sorted([str(fe.get('name','wb')) for fe in _fusion_experts_from_config(cfg)])
n_slots=2+len(ext_keys)+len(fusion_keys)
nt=sys._backbones['notokenlm'][1]; by=sys._backbones['bytelm'][1]
# calib segments
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
cal_lo=17_500_000; B=4; T=2048
segs=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
seg=torch.from_numpy(segs.astype(np.int64)).cuda(); tgt=seg[:,1:]; yb=bytes_to_bits(tgt)
from binarylm.sscf_joint_diff import bytes_to_bits as b2b
y_full=b2b(seg)
def bit_bpb(z): return float(F.binary_cross_entropy_with_logits(z,yb).item()/LN2*8.0)
logits={}
with torch.no_grad():
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  t0=time.monotonic(); logits['canonical']=canonical_logits(sys,seg,use_autocast=False); print('t can',time.monotonic()-t0,flush=True)
  for v in nt_views:
   t0=time.monotonic(); logits[str(v['id'])]=nt_logits(nt,v,seg,use_autocast=False); print('t',v['id'],round(time.monotonic()-t0,3),flush=True)
  t0=time.monotonic(); dual=bytm_dual_view_logits(by,seg,[56,64]); logits['bytelm56']=dual[56][:,1:]; logits['bytelm64']=dual[64][:,1:]; print('t bytm',round(time.monotonic()-t0,3),flush=True)
# individual BPBs
print('TEMPS',{k:float(head.temp(k).detach().cpu()) for k in list(head.temps.keys())},flush=True)
for k,lg in logits.items():
 print('EXPERT',k,'shape',tuple(lg.shape),'byte_bpb',round(float(F.cross_entropy(lg.reshape(-1,256).float(),tgt.reshape(-1)).item()/LN2),6),flush=True)
# bit-converted with own temp and default 1.0
for k,lg in logits.items():
 tname={'bytm56':'bytelm56','bytm64':'static'}.get(k,k)
 t=float(head.temps[tname].detach().cpu().exp()) if tname in head.temps else 1.0
 bl=torch_logits_to_bit_logits(lg,tgt,t)
 print('BITEXP',k,'temp',round(t,4),'bpb',round(bit_bpb(bl),6),flush=True)
# current eval baseline
ext_eval=ExtEvalStatefulGraph(sys.self_extension,batch=4,n_experts=n_slots,chunk=256)
try:
 ev=evaluate_unified(sys,head,ext_eval,seg,nt_views,bytm_views,static_window,n_slots)
 print('CURRENT_EVAL',json.dumps({k:v for k,v in ev.items() if not isinstance(v,list)}),flush=True)
except Exception as e:
 print('EVAL_ERR',e,flush=True)
# manual router/extension bits for blends
with torch.no_grad():
 canb=torch_logits_to_bit_logits(logits['canonical'],tgt,head.temp('canonical'))
 ext_bits={}
 for v in nt_views:
  vid=str(v['id']); ext_bits[vid]=torch_logits_to_bit_logits(logits[vid],tgt,head.temp(vid))
 for v in bytm_views:
  vid=str(v['id']); w=int(v.get('local_window',static_window)); ext_bits[vid]=torch_logits_to_bit_logits(logits[f'bytelm{56}' if w==56 else 'bytelm64'],tgt,head.temp(vid))
 static_bits=torch_logits_to_bit_logits(logits['bytelm64'],tgt,head.temp('static'))
 fusion_bits,fusion_default,static_fusion_bits=head.fusion_from_bits(canb,ext_bits,static_bits)
 z=head.router_expert_stack(static_bits,fusion_bits,fusion_default,static_fusion_bits,ext_bits,canb)
 zf=z.reshape(B,z.shape[1],(T-1)*8); zfull=F.pad(zf,(8,0))
 rflat=bayes_router_torch(zfull,y_full.reshape(B,T*8),head.alpha(),head.gamma(),head.router_priors)
 router_bits=rflat.reshape(B,T,8)[:,1:,:]
 slots=head.expert_slots_for_extension(static_bits,canb,ext_bits,fusion_bits)
 slots_full=F.pad(slots,(0,0,1,0))
 ext_pred=ext_eval.run_full(router_bits.contiguous()[:,None] if False else torch.nn.functional.pad(router_bits,(0,0,1,0))[:,:, :].contiguous(), slots_full.contiguous(), y_full.contiguous()) if False else None
 # Correct ext eval needs router bits [B,T,8] including first byte zero? eval pads z to T; use bytes_to_bits(seg) full with first bits from pad zero.
 rb_full=torch.cat([torch.zeros(B,1,8,device='cuda'),router_bits],1)
 ext_pred=ext_eval.run_full(rb_full.contiguous(),slots_full.contiguous(),y_full.contiguous())[:,1:,:]
 print('MANUAL router',round(bit_bpb(router_bits),6),'ext',round(bit_bpb(ext_pred),6),flush=True)
# oracle bitwise expert selector
expert_logits=[torch_logits_to_bit_logits(logits[k],tgt,1.0) for k in logits]
stack=torch.stack(expert_logits,0) # E,B,L,8
losses=F.binary_cross_entropy_with_logits(stack,yb.unsqueeze(0),reduction='none')
print('ORACLE_MIN_BIT',round(float(losses.amin(0).mean().item()/LN2*8.0),6),'best_experts',{k:round(bit_bpb(bl),6) for k,bl in zip(logits.keys(),expert_logits)},flush=True)
# probability-level mixtures (byte distributions)
def probs_mix_bpb(names,weights=None,temps=True):
 ps=[]
 for k in names:
  t=float(head.temps[k].detach().cpu().exp()) if (temps and k in head.temps) else 1.0
  ps.append(torch.softmax(logits[k].float()*t,-1))
 if weights is None: weights=[1.0/len(ps)]*len(ps)
 mix=sum(w*pr for w,pr in zip(weights,ps))
 bl=torch_logits_to_bit_logits(torch.log(mix.clamp_min(1e-30)),tgt,1.0)
 return bit_bpb(bl)
nt_names=[str(v['id']) for v in nt_views]
by_names=['bytelm56','bytelm64']
for label,names in [('nt_uniform',nt_names),('nt_all_weights',nt_names+by_names),('all_uniform',['canonical']+nt_names+by_names),('nt24_20',['notokenlm_ft24','notokenlm_ft20']),('nt_best2',['notokenlm_ft18','notokenlm_ft16'])]:
 try: print('PROBMIX',label,round(probs_mix_bpb(names),6),flush=True)
 except Exception as e: print('PROBMIX_ERR',label,e,flush=True)
# logit average variant
for label,names in [('nt_uniform',nt_names),('all_uniform',['canonical']+nt_names+by_names)]:
 try:
  zz=torch.stack([torch_logits_to_bit_logits(logits[k],tgt,1.0) for k in names],0).mean(0); print('BITAVG',label,round(bit_bpb(zz),6),flush=True)
 except Exception as e: print('BITAVG_ERR',label,e,flush=True)
# local in-stream causal count memory expert
try:
 t0=time.monotonic(); cm=np.zeros((B,T,8),dtype=np.float32)
 for b in range(B):
  mem=CausalCountMemory(orders=(1,2,3,4,6,8),max_entries_per_order=200000)
  cm[b]=mem.forward_bits(segs[b],update=True)
 print('COUNT_TIME',round(time.monotonic()-t0,2),'nonzero',int((np.abs(cm)>1e-6).sum()),flush=True)
 cb=torch.from_numpy(cm[:,1:]).cuda()
 print('COUNT_BPB_STANDALONE',round(bit_bpb(cb),6),flush=True)
 for w in [0.05,0.1,0.2,0.3,0.5]:
  print('COUNT_BLEND',w,round(bit_bpb(router_bits + w*cb),6),flush=True)
except Exception as e:
 print('COUNT_ERR',e,flush=True)
