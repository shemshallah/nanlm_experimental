import time,torch,numpy as np,torch.nn.functional as F
import binarylm.notokenlm_gen55_native as nt
p='/home/ubuntu/data/ckpt/sscf_unified_external_byte_portable_reasoning_shared_ext.pt'
ck=torch.load(p,map_location='cpu',weights_only=False); ec=ck['config']['external_hybrid']; bb=[b for b in ec['backbones'] if b['id']=='notokenlm'][0]
m=nt.NoTokenGen55ForCausalLM(nt.NoTokenGen55Config(**bb['model_config'])); m.load_state_dict(ck['weights']['external_state_dicts']['notokenlm'],strict=True); m.cuda(); m.train(); m.config.theta=1.8
raw=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8); code=np.memmap('/home/ubuntu/data/general_train/train_code.raw',mode='r',dtype=np.uint8); math=np.memmap('/home/ubuntu/data/general_train/train_openwebmath.raw',mode='r',dtype=np.uint8)
segs=[np.asarray(raw[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)]
segs[1]=np.asarray(code[100_000:102_048]).copy(); segs[2]=np.asarray(math[100_000:102_048]).copy()
x=torch.from_numpy(np.stack(segs).astype(np.int64)).cuda()
m.eval()
with torch.no_grad():
 ref=torch.stack([m._forward_one(s) for s in segs],0)
 out=m._forward_many(np.stack(segs))
 print('EQUIV_NODOC maxdiff',float((ref-out).abs().max()),'meandiff',float((ref-out).abs().mean()),flush=True)
# multi-doc test: insert EOD zeros
segs2=[s.copy() for s in segs]; segs2[0][::700]=0; segs2[2][100]=0; segs2[2][1200]=0
x2=torch.from_numpy(np.stack(segs2).astype(np.int64)).cuda()
with torch.no_grad():
 ref2=torch.stack([m._forward_one(s) for s in segs2],0)
 out2=m._forward_many(np.stack(segs2))
 print('EQUIV_MULTIDOC maxdiff',float((ref2-out2).abs().max()),'meandiff',float((ref2-out2).abs().mean()),flush=True)
# speed train step
m.train(); m.zero_grad(set_to_none=True)
tgt=x[:,1:]
def step():
 m.zero_grad(set_to_none=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  lg=m(input_ids=x[:,:-1]).logits
 loss=F.cross_entropy(lg.reshape(-1,256),tgt.reshape(-1)); loss.backward(); return float(loss.detach())
torch.cuda.synchronize(); lv=step(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
t=time.monotonic(); lv=step(); torch.cuda.synchronize(); dt=time.monotonic()-t
print('NT_FAST_STEP sec',round(dt,3),'loss',round(lv,4),'memGB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
