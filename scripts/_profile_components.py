import time, torch, numpy as np, argparse, gc
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
from binarylm.sscf_joint_diff import torch_logits_to_bit_logits, bytes_to_bits
import scripts.train_unified_joint_1h as JT
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
p='/home/ubuntu/data/ckpt/sscf_unified_external_byte_portable_reasoning_shared_ext.pt'
sys=SSCFUnifiedExternalByteSystem(p,device='cuda',load_external=True,verbose=False)
ext=sys.self_extension
for m in [sys.base,sys.wiki_shared,sys.wiki_delta,sys._backbones['notokenlm'][1],sys._backbones['bytelm'][1]]:
 m.train(); [q.requires_grad_(True) for q in m.parameters()]
for q in sys._backbones['notokenlm'][1].patcher.parameters(): q.requires_grad_(False)
raw=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
seg=torch.from_numpy(np.stack([np.asarray(raw[20_000_000+i*3000:20_000_000+i*3000+2048]).copy() for i in range(4)]).astype(np.int64)).cuda()
tgt=seg[:,1:]; y=bytes_to_bits(seg)[:,1:]
nt=sys._backbones['notokenlm'][1]; by=sys._backbones['bytelm'][1]
views={v['id']:dict(v) for v in external_view_specs(sys.external_config) if v.get('kind')=='notokenlm'}
def run_timed(fn, warm=1):
 for _ in range(warm): fn(); torch.cuda.synchronize()
 torch.cuda.synchronize(); t=time.monotonic(); fn(); torch.cuda.synchronize(); return time.monotonic()-t
# canonical chunk tests
for ch in [64,128,256]:
 sys.base.chunk=ch
 def f():
  for q in list(sys.base.parameters())+list(sys.wiki_shared.parameters())+list(sys.wiki_delta.parameters()): q.grad=None
  with torch.amp.autocast('cuda',dtype=torch.bfloat16):
   lg=JT.canonical_logits(sys,seg,use_autocast=False)
  bits=torch_logits_to_bit_logits(lg,tgt,torch.tensor(0.65)); loss=torch.nn.functional.binary_cross_entropy_with_logits(bits,y); loss.backward(); return lg.detach()
 lg=f() if ch==64 else None
 # run twice; keep output if first
 torch.cuda.synchronize(); sys.base.zero_grad(set_to_none=True); sys.wiki_shared.zero_grad(set_to_none=True); sys.wiki_delta.zero_grad(set_to_none=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  lgt=JT.canonical_logits(sys,seg,use_autocast=False)
 # reference separately once before timing
 print('CANON chunk',ch,'ref_diff',float((lgt.float()-lg).abs().max()) if lg is not None else None,flush=True)
 def stepc():
  sys.base.zero_grad(set_to_none=True); sys.wiki_shared.zero_grad(set_to_none=True); sys.wiki_delta.zero_grad(set_to_none=True)
  with torch.amp.autocast('cuda',dtype=torch.bfloat16):
   lg2=JT.canonical_logits(sys,seg,use_autocast=False)
  bits=torch_logits_to_bit_logits(lg2,tgt,torch.tensor(0.65)); loss=torch.nn.functional.binary_cross_entropy_with_logits(bits,y); loss.backward(); return loss.detach()
 print('CANON chunk',ch,'sec',round(run_timed(stepc),3),flush=True)
sys.base.chunk=64
# NT views
for vid in ['notokenlm_ft18','notokenlm_ft10','notokenlm_ft24']:
 v=views[vid]
 def stepn():
  nt.zero_grad(set_to_none=True)
  with torch.amp.autocast('cuda',dtype=torch.bfloat16):
   lg=JT.nt_logits(nt,v,seg,use_autocast=False)
  bits=torch_logits_to_bit_logits(lg,tgt,torch.tensor(0.9)); loss=torch.nn.functional.binary_cross_entropy_with_logits(bits,y); loss.backward(); return loss.detach()
 print('NT',vid,'sec',round(run_timed(stepn),3),flush=True)
# bytelm dual
def stepb():
 by.zero_grad(set_to_none=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  outs=JT.bytm_dual_view_logits(by,seg,[56,64])
 l=(torch_logits_to_bit_logits(outs[56][:,1:],tgt,torch.tensor(1.2))-torch_logits_to_bit_logits(outs[64][:,1:],tgt,torch.tensor(1.2))).abs().mean()
 l.backward(); return l.detach()
print('BYTM dual sec',round(run_timed(stepb),3),flush=True)
