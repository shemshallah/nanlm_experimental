#!/usr/bin/env python3
"""Temporary diagnostic: cache all calibrated feature tensors for fast offline experiments."""
import json, math, time
import numpy as np, torch, torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs, _fusion_experts_from_config
from binarylm.sscf_joint_diff import JointBitHead, torch_logits_to_bit_logits, bytes_to_bits
from binarylm.sscf_unified import CausalCorpusMemory, normalize_backbone_stream_context_config
import scripts.train_unified_joint_1h as JT
CKPT="/home/ubuntu/data/ckpt/sscf_unified_retrieval_best/sscf_unified_external_byte_joint_best.pt"
WIKI="/home/ubuntu/data/v3data/wiki.train.raw"; T=2048
def load_state_into(model,path):
 st=torch.load(path,map_location="cpu",weights_only=False); sd=st.get("state_dict",st.get("model_state_dict",st))
 sd={str(k).replace("_orig_mod.","").replace("module.",""):(v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k,v in sd.items()}
 model.load_state_dict(sd,strict=True)
system=SSCFUnifiedExternalByteSystem(CKPT,device="cuda",verbose=False,load_external=True)
load_state_into(system._backbones["bytelm"][1],"/home/ubuntu/data/final_states/bytelm_neighbor_best.pt")
load_state_into(system._backbones["notokenlm"][1],"/home/ubuntu/data/final_states/notokenlm_neighbor_best.pt")
system.backbone_stream_context=normalize_backbone_stream_context_config({"enabled":True})
old=system.corpus_memory
cm=CausalCorpusMemory(old.corpus_path,orders=old.orders,alphas=old.alphas,word_K=old.word_K,word_betas=old.word_betas,exclude_span=old.exclude_span,holdout_bytes=old.holdout_bytes,cache_dir=str(old.cache_dir) if old.cache_dir else None,extra_corpus_paths=old.extra_corpus_paths,long_orders=old.long_orders,long_alpha=old.long_alpha,word_bigram_betas=old.word_bigram_betas,retrieval_v2=True)
system.corpus_memory=cm
cfg=system.external_config
nt_views=[dict(v) for v in external_view_specs(cfg) if v.get("kind")=="notokenlm"]
bytm_views=[dict(v) for v in external_view_specs(cfg) if v.get("kind")=="bytelm_local64"]
static_window=int(system.portable_static_config.get("local_window",64)); extra_views=getattr(system,"extra_router_views",None) or []
head=JointBitHead(system.external_config,system.portable_static_config).cuda().eval()
raw=np.memmap(WIKI,mode="r",dtype=np.uint8)
seg_np=np.stack([np.asarray(raw[17500000+j*T:17500000+(j+1)*T],dtype=np.uint8).copy() for j in range(4)])
seg_t=torch.from_numpy(seg_np.astype(np.int64)).cuda(); tgt=seg_t[:,1:]; y_full=bytes_to_bits(seg_t)
can_logits,nt_lg_map,dual_all,extra_lgs=system.stream_backbone_logits(seg_t,nt_views,bytm_views,static_window,extra_views=extra_views)
pack=cm.scan_v2(seg_np)
with torch.no_grad():
 canb=torch_logits_to_bit_logits(can_logits,tgt,float(head.temp("canonical")))
 ext_bits={}
 for v in nt_views:
  vid=str(v["id"]); ext_bits[vid]=torch_logits_to_bit_logits(nt_lg_map[vid],tgt,float(head.temp(vid)))
 for v in bytm_views:
  vid=str(v["id"]); w=int(v.get("local_window",static_window)); ext_bits[vid]=torch_logits_to_bit_logits(dual_all[w],tgt,float(head.temp(vid)))
 static_bits=torch_logits_to_bit_logits(dual_all[int(static_window)],tgt,float(head.temp("static")))
 router_ext_bits=dict(ext_bits)
 for v in extra_views:
  vid=str(v["id"]); lg=extra_lgs[vid].to(seg_t.device); router_ext_bits[vid]=torch_logits_to_bit_logits(lg,tgt,float(v.get("bit_temperature",1.0)))
 fusion_bits,fusion_default,static_fusion_bits=head.fusion_from_bits(canb,ext_bits,static_bits)
 slots=head.expert_slots_for_extension(static_bits,canb,ext_bits,fusion_bits); slots_full=F.pad(slots,(0,0,1,0))
 # save all expert tensors aligned [B,T-1,8] as half for offline router/head experiments
 exp={
  "static_warm": static_bits.half().cpu(),
  "base": canb.half().cpu(),
  **{k: v.half().cpu() for k,v in ext_bits.items()},
 }
 for k,v in fusion_bits.items(): exp["fusion:"+k]=v.half().cpu()
 for k,v in static_fusion_bits.items(): exp["sf:"+k]=v.half().cpu()
 for k,v in router_ext_bits.items():
  if k not in exp: exp["router:"+k]=v.half().cpu()
 torch.save({
  "experts": exp,
  "fusion_experts": _fusion_experts_from_config(cfg),
  "static_fusion_experts": cfg.get("static_fusion_experts") or [],
  "router_cfg": cfg.get("router"),
  "extra_router_views": getattr(system,"extra_router_views",None) or [],
  "slots_full": slots_full.half().cpu(),
  "y_full": y_full.half().cpu(),
  "seg_np": seg_np,
  "ctx_bits": torch.from_numpy(pack[0]).half(),
  "ctx_meta": torch.from_numpy(pack[1]).int(),
  "word_bits": torch.from_numpy(pack[2]).half(),
  "word_meta": torch.from_numpy(pack[3]).int(),
 }, "/home/ubuntu/data/calib_feat_cache.pt")
print("SAVED", flush=True)
