import os,time,math,torch
import binarylm.notokenlm_gen55_native as nt
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
raw=torch.load('/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt',map_location='cpu',weights_only=False)
cfg=raw['config']['backbones']['notokenlm']['model_config']; m=NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); m.load_state_dict(raw['weights']['notokenlm'],strict=True); m.cuda().train(); m.config.theta=2.4163
B,T=4,528; C=768; H=12; N=64; L=16; dev='cuda'
b=2; Lr=m.trunk['l0']; mx=Lr.mix; f=Lr.ffn
params=(mx.Wr[b],mx.Wk[b],mx.Wv[b],mx.Wo[b],mx.w1[b],mx.w2[b],mx.a1[b],mx.a2[b],mx.g1[b],mx.g2[b],mx.v1[b],mx.v2[b],mx.x_r[b],mx.x_w[b],mx.x_k[b],mx.x_v[b],mx.x_a[b],mx.x_g[b],mx.w0[b],mx.a0[b],mx.v0[b],mx.k_k[b],mx.k_a[b],mx.ln_w[b],mx.ln_b[b],mx.r_k[b],Lr.n1[b],Lr.n2[b],f.w1[b],f.w3[b],f.w2[b])
pd=torch.randint(0,3,(B,T),device=dev,dtype=torch.long)
masks=nt._chunk_doc_masks(pd,L)
doc_start=torch.cat([torch.ones(B,1,dtype=torch.bool,device=dev),pd[:,1:]!=pd[:,:-1]],1)
keep_prev=(~doc_start).to(torch.bfloat16)[...,None]
x=torch.randn(B,T,C,device=dev,dtype=torch.bfloat16)
vf=torch.randn(B,T,C,device=dev,dtype=torch.bfloat16)
scale_t=torch.tensor([1.0/math.sqrt(3)],device=dev,dtype=torch.bfloat16)

def rwkv_fn(x, keep_prev, masks, vf, params, scale_t, first):
    (Wr,Wk,Wv,Wo,w1,w2,a1,a2,g1,g2,v1,v2,x_r,x_w,x_k,x_v,x_a,x_g,w0,a0,v0,k_k,k_a,ln_w,ln_b,r_k,n1,n2,fw1,fw3,fw2)=params
    dt=x.dtype
    h=nt.rms_norm(x,n1)*scale_t
    xprev=torch.cat([torch.zeros_like(h[:,:1]),h[:,:-1]],1)*keep_prev
    xx=xprev-h
    xr=x+xx*x_r.to(dt); xw=x+xx*x_w.to(dt); xk=x+xx*x_k.to(dt)
    xv=x+xx*x_v.to(dt); xa=x+xx*x_a.to(dt); xg=x+xx*x_g.to(dt)
    r=xr@Wr.to(dt); k=xk@Wk.to(dt); v=xv@Wv.to(dt)
    wl=w0+torch.tanh(xw@w1.to(dt))@w2.to(dt)
    lw=-torch.sigmoid(wl)*math.exp(-0.5)
    if first:
        vf_new=v
        v2_=v
    else:
        v2_=v+(vf-v)*torch.sigmoid(v0+(xv@v1.to(dt))@v2.to(dt)).to(dt)
        vf_new=vf
    a=torch.sigmoid(a0+(xa@a1.to(dt))@a2.to(dt))
    g=torch.sigmoid(xg@g1.to(dt))@g2.to(dt)
    r32,k32,v32=r.float(),k.float(),v2_.float()
    kk=(k32*k_k).reshape(B,T,H,N)
    kk=kk/torch.sqrt((kk*kk).sum(-1,keepdim=True)+1e-24)
    k32_=k32*(1+(a-1)*k_a)
    kk=kk.reshape(B,T,H,N)
    def rs(t): return t.reshape(B,T,H,N)
    y,_=nt._wkv7_chunked_pure(rs(r32),rs(lw),rs(k32_),rs(v32),kk,rs(a),L,masks,mode='blocked',group=4)
    mu=y.mean(-1,keepdim=True); var=((y-mu)**2).mean(-1,keepdim=True)
    y=((y-mu)*torch.rsqrt(var+64e-5)).reshape(B,T,C)*ln_w+ln_b
    y=y+((rs(r32)*rs(k32_)*r_k).sum(-1,keepdim=True)*rs(v32)).reshape(B,T,C)
    out=(y*g).to(dt)@Wo.to(dt)
    xx2=x+out
    h2=nt.rms_norm(xx2,n2)*scale_t
    xx2=xx2+(torch.nn.functional.silu(h2@fw1.to(dt))*(h2@fw3.to(dt)))@fw2.to(dt)
    return xx2, vf_new

def run_eager():
    for p in params:
        p.grad=None
    xx=x.detach().requires_grad_(True)
    o,vfn=rwkv_fn(xx,keep_prev,masks,vf.detach(),params,scale_t,False)
    (o.float().sum()+vfn.float().sum()).backward()
    return o.detach(),xx.grad

with torch.amp.autocast('cuda',enabled=False):
    eo,eg=run_eager(); torch.cuda.synchronize()
    for _ in range(4): run_eager()
    torch.cuda.synchronize(); t=time.monotonic()
    for _ in range(8): run_eager()
    torch.cuda.synchronize(); print('EAGER_FN_FB_ms',round((time.monotonic()-t)/8*1000,2),flush=True)
    # compiled
    try:
        t0=time.monotonic(); cf=torch.compile(rwkv_fn, dynamic=False); print('compile_obj_s',round(time.monotonic()-t0,2),flush=True)
        def run_c():
            for p in params: p.grad=None
            xx=x.detach().requires_grad_(True)
            o,vfn=cf(xx,keep_prev,masks,vf.detach(),params,scale_t,False)
            (o.float().sum()+vfn.float().sum()).backward()
            return o.detach(),xx.grad
        t0=time.monotonic(); co,cg=run_c(); torch.cuda.synchronize(); print('compile_first_s',round(time.monotonic()-t0,2),flush=True)
        print('COMPILED_PARITY out',float((eo-co).abs().max()),'xin',float((eg-cg).abs().max()),flush=True)
        for _ in range(3): run_c()
        torch.cuda.synchronize(); t=time.monotonic()
        for _ in range(8): run_c()
        torch.cuda.synchronize(); print('COMPILED_FN_FB_ms',round((time.monotonic()-t)/8*1000,2),flush=True)
        print('peakGB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
    except Exception:
        import traceback; traceback.print_exc()
print('DONE',flush=True)
