import os,time,math,torch,numpy as np,torch.nn.functional as F
import binarylm.notokenlm_gen55_native as nt
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM, doc_ids, rms_norm, trunk_attention, rwkv_tmix, wkv7_chunked
p='/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt'
raw=torch.load(p,map_location='cpu',weights_only=False); cfg=raw['config']['backbones']['notokenlm']['model_config']; sd=raw['weights']['notokenlm']
m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(sd,strict=True); m.cuda().train(); m.config.theta=2.4163
rawb=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
segs=[np.asarray(rawb[8_000_000+i*5000:8_000_000+i*5000+2048]).copy() for i in range(4)]
x_np=np.stack(segs); x=torch.from_numpy(x_np.astype(np.int64)).cuda()
def sync(): torch.cuda.synchronize()
def timed(name,fn,reps=1):
 fn(); sync(); t=time.monotonic()
 for _ in range(reps): r=fn()
 sync(); dt=(time.monotonic()-t)/reps
 print(name,round(dt,4),flush=True); return r
# full train step
opt=torch.optim.AdamW(m.parameters(),lr=1e-6,fused=True)
def fullstep():
 opt.zero_grad(set_to_none=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  lg=m(input_ids=x).logits
 loss=F.cross_entropy(lg[:,:-1].reshape(-1,256).float(),x[:,1:].reshape(-1)); loss.backward(); opt.step(); return loss.detach()
timed('FULL_STEP',fullstep)
# build stages manually like _forward_many
B,T=x_np.shape; dev=torch.device('cuda'); docs=doc_ids(x); theta=float(m.config.theta)
with torch.no_grad(): ent=m.patcher(x,docs)
layouts=[m._layout(x[i],ent[i],theta) for i in range(B)]
h_list=[]; p1s=[]; bks=[]
for i in range(B):
 h,p1,bk=m._embed(x_np[i],x[i],docs[i]); h_list.append(h); p1s.append(p1); bks.append(bk)
h_batch=torch.cat(h_list,0)
with torch.amp.autocast('cuda',dtype=torch.bfloat16):
 for L in m.enc: h_batch=L(h_batch,docs,x)
h_batch=rms_norm(h_batch,m.enc_nf)
# pools
pvs=[]; max_n=0
for i in range(B):
 n=layouts[i]['n_closed']; pdc=docs[i][layouts[i]['starts']] if n>0 else torch.zeros(0,dtype=torch.long,device=dev)
 pv=m.pool(h_batch[i:i+1],layouts[i]['starts'],layouts[i]['lens']) if n>0 else torch.zeros((0,cfg['d_loc']),device=dev)
 pvs.append((pv,pdc,n)); max_n=max(max_n,n)
Ch=m.config.chunk; max_pad=((max_n+Ch-1)//Ch)*Ch
pv_batch=[];pd_batch=[];valid_batch=[]
for i,(pv,pdc,n) in enumerate(pvs):
 pad=max_pad-n; pv_i=F.pad(pv,(0,0,0,pad)); pd_i=torch.cat([pdc,torch.full((pad,),-5-i,dtype=pdc.dtype,device=dev)])
 val_i=torch.cat([torch.ones(n,dtype=torch.bool,device=dev),torch.zeros(pad,dtype=torch.bool,device=dev)])
 pv_batch.append(pv_i);pd_batch.append(pd_i);valid_batch.append(val_i)
pv_b=torch.stack(pv_batch); pd_b=torch.stack(pd_batch); val_b=torch.stack(valid_batch)
print('max_n',max_n,'max_pad',max_pad,'total_n',sum(n for _,_,n in pvs),flush=True)
# trunk only fwd+bwd (requires_grad inputs)
def trunk_fb():
 pv=pv_b.detach().clone().requires_grad_(True)
 y=m._trunk_batch(pv,pd_b,val_b,single_doc=True)
 y.sum().backward()
 return y
y=timed('TRUNK_FB_sumloss',trunk_fb)
# trunk forward only grad
def trunk_f():
 pv=pv_b.detach().clone().requires_grad_(True); return m._trunk_batch(pv,pd_b,val_b,single_doc=True)
y=timed('TRUNK_FWD_grad',trunk_f)
def trunk_bwd():
 pv=pv_b.detach().clone().requires_grad_(True); y=m._trunk_batch(pv,pd_b,val_b,single_doc=True)
 t=time.monotonic(); y.sum().backward(); sync(); print('TRUNK_BWD_only',round(time.monotonic()-t,4),flush=True)
 return y
trunk_bwd()
# encoder fwd/bwd
def enc_fb():
 hb=h_batch.detach().clone().requires_grad_(True)
 for L in m.enc: hb=L(hb,docs,x)
 hb=rms_norm(hb,m.enc_nf); hb.sum().backward(); return hb
timed('ENC_FB',enc_fb)
# single RWKV layer block fwd/bwd and attention/FFN using trunk loop structures
# extract h after some layer not needed: run one block on random h shape B,max_pad,d
h0=torch.randn(B,max_pad,m.config.d,device=dev,dtype=torch.bfloat16,requires_grad=True)
b=2;j=0; Lr=m.trunk[f'l{j}']; s=m._lscale(b,j)
def rwkv_layer_fb():
 hh=h0.detach().clone().requires_grad_(True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  h=rms_norm(hh,Lr.n1[b])*s
  vf=torch.zeros_like(h); xprev=F.pad(h,(0,0,1,0))[:,:-1]
  def wk(r,lw,k,v,kk,a): return wkv7_chunked(r,lw,k,v,kk,a,m.config.chunk,pd_b)[0]
  y,vf=rwkv_tmix(Lr.mix,b,h,vf,False,xprev,wk,m.config)
  h2=rms_norm(h+y,Lr.n2[b])*s
  out=F.silu(h2@Lr.ffn.w1[b])*(h2@Lr.ffn.w3[b])@Lr.ffn.w2[b]
  z=h+y+out
 z.sum().backward()
timed('RWKV_LAYER_FB',rwkv_layer_fb)
b=2;j=1; Lr=m.trunk[f'l{j}']; s=m._lscale(b,j)
def attn_layer_fb():
 hh=h0.detach().clone().requires_grad_(True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  h=rms_norm(hh,Lr.n1[b])*s
  y,k,v=trunk_attention(Lr.mix,b,h,pd_b,val_b,m.config,use_sdpa=True)
  h2=rms_norm(h+y,Lr.n2[b])*s
  out=F.silu(h2@Lr.ffn.w1[b])*(h2@Lr.ffn.w3[b])@Lr.ffn.w2[b]
  z=h+y+out
 z.sum().backward()
timed('ATTN_LAYER_FB',attn_layer_fb)
# pure wkv function fwd+bwd
B2,H,N,L=4,m.config.d//m.config.head_dim,m.config.head_dim,m.config.chunk
nC=max_pad//L
r=torch.randn(B2,nC*L,H,N,device=dev,requires_grad=True); lw=-torch.rand(B2,nC*L,H,N,device=dev); k=torch.randn(B2,nC*L,H,N,device=dev,requires_grad=True); v=torch.randn(B2,nC*L,H,N,device=dev,requires_grad=True); kk=torch.randn(B2,nC*L,H,N,device=dev,requires_grad=True); a=torch.sigmoid(torch.randn(B2,nC*L,H,N,device=dev))
pd_flat=pd_b.reshape(B2,-1)
def wkv_fb():
 y,_=wkv7_chunked(r,lw,k,v,kk,a,L,pd_flat); y.sum().backward()
# need zero grads each run? params not leaf? leaves grads accumulate; just measure
r.grad=None;k.grad=None;v.grad=None;kk.grad=None
timed('WKV_FUNC_FB',wkv_fb)
# decoder/head
def dec_fb():
 u=torch.randn(B,T,cfg['d_loc'],device=dev,dtype=torch.bfloat16,requires_grad=True)
 with torch.amp.autocast('cuda',dtype=torch.bfloat16):
  ub=u
  for Lb in m.dec: ub=Lb(ub,docs,x)
  lg=rms_norm(ub,m.dec_nf)@m.head
 lg.float().sum().backward()
timed('DEC_HEAD_FB',dec_fb)
