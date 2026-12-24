#!/usr/bin/env python3
import json, math, time
import numpy as np, torch, torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
from binarylm.sscf_joint_diff import JointBitHead, torch_logits_to_bit_logits, bytes_to_bits
from binarylm.sscf_unified import CausalCorpusMemory, CausalRetrievalFusionHead, normalize_backbone_stream_context_config
import scripts.train_unified_joint_1h as JT
CKPT="/home/ubuntu/data/ckpt/sscf_unified_retrieval_best/sscf_unified_external_byte_joint_best.pt"
WIKI="/home/ubuntu/data/v3data/wiki.train.raw"
T=2048
def load_state_into(model,path):
 st=torch.load(path,map_location="cpu",weights_only=False); sd=st.get("state_dict",st.get("model_state_dict",st))
 sd={str(k).replace("_orig_mod.","").replace("module.",""):(v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k,v in sd.items()}
 model.load_state_dict(sd,strict=True)
system=SSCFUnifiedExternalByteSystem(CKPT,device="cuda",verbose=False,load_external=True)
load_state_into(system._backbones["bytelm"][1],"/home/ubuntu/data/ft_pilot_bytm_nb2/bytelm_best.pt")
load_state_into(system._backbones["notokenlm"][1],"/home/ubuntu/data/ft_pilot_nt_multitheta/notokenlm_best.pt")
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
t0=time.time()
can_logits,nt_lg_map,dual_all,extra_lgs=system.stream_backbone_logits(seg_t,nt_views,bytm_views,static_window,extra_views=extra_views)
pack=cm.scan_v2(seg_np)
print("PREP",round(time.time()-t0,1),flush=True)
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
 retrieval_arg=torch.from_numpy(np.asarray(pack[0][0][:,1:,:],dtype=np.float32)).to(seg_t.device)
 z=head.router_expert_stack(static_bits,fusion_bits,fusion_default,static_fusion_bits,router_ext_bits,canb,retrieval_bits=retrieval_arg)
 E=z.shape[1]; z_bits_full=F.pad(z,(0,0,1,0))
 if bool(getattr(system,"stream_state_carry",False)):
  z_stream=z_bits_full.permute(1,0,2,3).reshape(1,E,4*T,8); y_stream=y_full.reshape(1,4*T,8); seg_stream=seg_t.reshape(1,4*T)
  router_bits=JT._route_expert_bits_torch(system,head,z_stream,y_stream,seg_stream).reshape(4,T,8)
 else:
  router_bits=JT._route_expert_bits_torch(system,head,z_bits_full,y_full,seg_t).reshape(4,T,8)
 slots=head.expert_slots_for_extension(static_bits,canb,ext_bits,fusion_bits); slots_full=F.pad(slots,(0,0,1,0))
def bpb(pred,y):
 return float(F.binary_cross_entropy_with_logits(pred.float(),y.float()).item()/math.log(2)*8)
print("BASE_ROUTER",round(bpb(router_bits,y_full),6),flush=True)
ctx_bits_np,ctx_meta_np,word_bits_np,word_meta_np=pack
ctx_bits=[torch.as_tensor(ctx_bits_np[i],device="cuda",dtype=torch.float32) for i in range(3)]
word_bits=[torch.as_tensor(word_bits_np[i],device="cuda",dtype=torch.float32) for i in range(3)]
ctx_meta=torch.as_tensor(ctx_meta_np,device="cuda",dtype=torch.int64)
word_meta=torch.as_tensor(word_meta_np,device="cuda",dtype=torch.int64)
for name,path,ver,hid,drop in [("v1","/home/ubuntu/data/head_v2_mlp128/head_best.pt",1,128,0.0),("rich","/home/ubuntu/data/head_v2_rich256/head_best.pt",2,256,0.1)]:
 st=torch.load(path,map_location="cpu",weights_only=False); sd={k.replace("_orig_mod.",""):v for k,v in st["state_dict"].items()}
 if ver==1:
  from binarylm.sscf_unified import CausalRetrievalFusionHead
  m=CausalRetrievalFusionHead(fin=st["fin"],hid=st["hid"])
 else:
  from binarylm.sscf_unified import CausalRetrievalFusionHeadV2
  m=CausalRetrievalFusionHeadV2(fin=st["fin"],hid=st["hid"],dropout=st.get("dropout",0.1))
 m.load_state_dict(sd,strict=True); m=m.cuda().eval()
 X=m.build_features(router_bits.float(),slots_full.float(),ctx_bits,ctx_meta,word_bits,word_meta,y_full.float())
 with torch.no_grad():
  xflat=X[:,1:,:,:].reshape(-1,X.shape[-1]); rflat=router_bits[:,1:,:].reshape(-1).float()
  out=m(xflat,rflat).reshape(4,T-1,8)
 pred=router_bits.clone(); pred[:,1:,:]=out
 print(name,"BPB",round(bpb(pred,y_full),6),"segs",[round(bpb(pred[j],y_full[j]),5) for j in range(4)],flush=True)
