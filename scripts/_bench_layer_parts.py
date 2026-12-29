import os,time,torch,numpy as np,torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
import binarylm.notokenlm_gen55_native as nt
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
print('CFG',{k:getattr(m.config,k) for k in ['d','n_block','pattern','ffn','head_dim','d_loc','n_dec','loc_window','chunk']},flush=True)
# dtype check under autocast
x0=torch.randn(2112,768,device='cuda',dtype=torch.bfloat16)
with torch.amp.autocast('cuda',dtype=torch.bfloat16):
 a=torch.randn(2112,768,device='cuda',dtype=torch.float32); b=torch.randn(768,768,device='cuda',dtype=torch.float32)
 print('autocast fp32 matmul out dtype', (a@b).dtype, flush=True)
# steady raw matmul timing, long warmup
w1=torch.randn(768,1792,device='cuda',dtype=torch.float32,requires_grad=True)
w2=torch.randn(1792,768,device='cuda',dtype=torch.float32,requires_grad=True)
def raw_gemm():
 x=x0.detach().requires_grad_(True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  y=(F.silu(x@w1)*(x@w1))@w2
 y.sum().backward()
for _ in range(30): raw_gemm()
torch.cuda.synchronize(); t=time.monotonic()
for _ in range(30): raw_gemm()
torch.cuda.synchronize(); print('RAW_GEMM_SWIGLU_FB_ms',round((time.monotonic()-t)/30*1000,3),flush=True)
# build layer input
B,max_pad=4,528; dev='cuda'
pd=torch.zeros(B,max_pad,dtype=torch.long,device=dev); val=torch.ones(B,max_pad,dtype=torch.bool,device=dev)
h0=torch.randn(B,max_pad,m.config.d,device=dev,dtype=torch.bfloat16,requires_grad=True)
b=2;j=0; Lr=m.trunk[f'l{j}']; s=m._lscale(b,j)
def rwkv_layer():
 hh=h0.detach().requires_grad_(True)
 for p in m.parameters(): p.grad=None
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  h=nt.rms_norm(hh,Lr.n1[b])*s
  vf=torch.zeros_like(h); xprev=F.pad(h,(0,0,1,0))[:,:-1]
  def wk(r,lw,k,v,kk,a): return nt.wkv7_chunked(r,lw,k,v,kk,a,m.config.chunk,pd)[0]
  y,vf=nt.rwkv_tmix(Lr.mix,b,h,vf,False,xprev,wk,m.config)
  h2=nt.rms_norm(h+y,Lr.n2[b])*s
  f=Lr.ffn
  out=F.silu(h2@f.w1[b])*(h2@f.w3[b])@f.w2[b]
  z=h+y+out
 z.float().sum().backward()
def attn_layer():
 hh=h0.detach().requires_grad_(True)
 for p in m.parameters(): p.grad=None
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  h=nt.rms_norm(hh,Lr.n1[b])*s
  y,k,v=nt.trunk_attention(Lr.mix,b,h,pd,val,m.config,use_sdpa=True)
  h2=nt.rms_norm(h+y,Lr.n2[b])*s
  f=Lr.ffn
  out=F.silu(h2@f.w1[b])*(h2@f.w3[b])@f.w2[b]
  z=h+y+out
 z.float().sum().backward()
for fn,name in [(rwkv_layer,'RWKV'),(attn_layer,'ATTN')]:
 for _ in range(15): fn()
 torch.cuda.synchronize(); t=time.monotonic()
 for _ in range(15): fn()
 torch.cuda.synchronize(); print(name+'_LAYER_FB_ms',round((time.monotonic()-t)/15*1000,3),flush=True)
 with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA], record_shapes=False) as prof:
  fn(); torch.cuda.synchronize()
 print('---PROFILE',name,'---',flush=True)
 print(prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=22),flush=True)
