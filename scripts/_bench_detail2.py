import os,time,subprocess,torch,numpy as np,torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
import binarylm.notokenlm_gen55_native as nt
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
B,T,d=4,528,768; dev='cuda'
pd=torch.zeros(B,T,dtype=torch.long,device=dev); val=torch.ones(B,T,dtype=torch.bool,device=dev)
h0=torch.randn(B,T,d,device=dev,dtype=torch.bfloat16)
def bench(name,fn,reps=15,warm=10):
 for _ in range(warm): fn()
 torch.cuda.synchronize(); t=time.monotonic()
 for _ in range(reps): fn()
 torch.cuda.synchronize(); print(name+'_ms',round((time.monotonic()-t)/reps*1000,3),flush=True)
# CUDA stream busy time via events with sync each? already wall; use torch.cuda.Event around fn per call to see GPU span
# Raw GEMM peak
for M in [2112, 8192, 16384]:
 x=torch.randn(M,768,device=dev,dtype=torch.float32,requires_grad=True); W=torch.randn(768,1792,device=dev,dtype=torch.float32,requires_grad=True)
 def f():
  x.grad=None; W.grad=None
  with torch.amp.autocast('cuda',dtype=torch.bfloat16):
   y=F.linear(x,W)
  y.sum().backward()
 bench('RAW_GEMM_M%d_fb'%M,f,reps=10,warm=5)
# FFN only at T
Lr=m.trunk['l0']; ffn=Lr.ffn; b=2
def ffn_fb():
 hh=h0.float().requires_grad_(True)
 for p in ffn.parameters(): p.grad=None
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  out=(F.silu(hh@ffn.w1[b])*(hh@ffn.w3[b]))@ffn.w2[b]
 out.sum().backward()
bench('FFN_FB',ffn_fb)
# rmsnorm only
xr=h0.float().requires_grad_(True); w=Lr.n1[b]
def rn_fb():
 xx=xr.detach().requires_grad_(True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  y=nt.rms_norm(xx,w)
 y.sum().backward()
bench('RMSNORM_FB',rn_fb)
# WKV function inside autocast as in model (inputs float)
H=12; N=64; L=16; nC=T//L
r=torch.randn(B,T,H,N,device=dev,requires_grad=True); lw=-torch.rand(B,T,H,N,device=dev); k=torch.randn(B,T,H,N,device=dev,requires_grad=True); v=torch.randn(B,T,H,N,device=dev,requires_grad=True); kk=torch.randn(B,T,H,N,device=dev,requires_grad=True); a=torch.sigmoid(torch.randn(B,T,H,N,device=dev))
def wkv_ac():
 for p in [r,k,v,kk]: p.grad=None
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  y,_=nt.wkv7_chunked(r,lw,k,v,kk,a,L,pd)
 y.sum().backward()
# must reset grads each call; but autograd expects grad accumulation; use zeroing inside
os.environ['NOTOKEN_SCAN_MODE']='blocked'
bench('WKV_AUTOCAST_FB',wkv_ac,reps=10,warm=5)
# tmix projection/gating only (no wkv): do all gates and r,k,v and ln etc using fake y
mx=Lr.mix; s=m._lscale(b,0)
def tmix_nogwkv_fb():
 xin=h0.float().detach().requires_grad_(True)
 for p in mx.parameters(): p.grad=None
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  xprev=F.pad(xin,(0,0,1,0))[:,:-1]; xx=xprev-xin
  g_=lambda nm:getattr(mx,nm)[b]
  xr,xw,xk,xv,xa,xg=[xin+xx*g_(n).to(xin.dtype) for n in ('x_r','x_w','x_k','x_v','x_a','x_g')]
  rr,kk,vv=xr@g_('Wr'),xk@g_('Wk'),xv@g_('Wv')
  wl=g_('w0')+torch.tanh(xw.float()@g_('w1'))@g_('w2')
  lw_=-torch.sigmoid(wl)*0.6065306597126334
  aa=torch.sigmoid(g_('a0')+(xa.float()@g_('a1'))@g_('a2'))
  gg=torch.sigmoid(xg.float()@g_('g1'))@g_('g2')
  r32,k32,v32=rr.float(),kk.float(),vv.float()
  kk2=k32*g_('k_k'); kk2=kk2/torch.sqrt((kk2*kk2).sum(-1,keepdim=True)+1e-24)
  k32=k32*(1+(aa-1)*g_('k_a'))
  y=torch.randn(B,T,H,N,device=dev)*0.1
  mu=y.mean(-1,keepdim=True); var=((y-mu)**2).mean(-1,keepdim=True)
  y=((y-mu)*torch.rsqrt(var+64e-5)).reshape(B,T,d)*g_('ln_w')+g_('ln_b')
  y=y+((r32.reshape(B,T,H,N)*k32.reshape(B,T,H,N)*g_('r_k')).sum(-1,keepdim=True)*v32.reshape(B,T,H,N)).reshape(B,T,d)
  out=(y*gg).to(xin.dtype)@g_('Wo')
 out.sum().backward()
bench('TMIX_NO_WKV_FB',tmix_nogwv_fb)
# attention layer proper j=1
LrA=m.trunk['l1']; mxA=LrA.mix; sA=m._lscale(b,1)
def attn_layer():
 hh=h0.float().detach().requires_grad_(True)
 for p in LrA.parameters(): p.grad=None
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  h=nt.rms_norm(hh,LrA.n1[b])*sA
  y,k1,v1=nt.trunk_attention(mxA,b,h,pd,val,m.config,use_sdpa=True)
  h2=nt.rms_norm(h+y,LrA.n2[b])*sA
  out=F.silu(h2@LrA.ffn.w1[b])*(h2@LrA.ffn.w3[b])@LrA.ffn.w2[b]
  z=h+y+out
 z.float().sum().backward()
bench('ATTN_LAYER_FB',attn_layer)
with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
 attn_layer(); torch.cuda.synchronize()
print('---ATTN PROFILE---',flush=True)
print(prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=18),flush=True)
# python tiny op overhead
xx=torch.randn(1024,device=dev)
t=time.monotonic()
for _ in range(5000): yy=xx+1
torch.cuda.synchronize(); print('tiny_add_us',round((time.monotonic()-t)/5000*1e6,2),flush=True)
print(subprocess.check_output(['nvidia-smi','--query-gpu=clocks.sm,power.draw,utilization.gpu','--format=csv,noheader']).decode(),flush=True)
