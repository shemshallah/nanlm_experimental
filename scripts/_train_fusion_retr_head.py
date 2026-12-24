import os, time, math, json
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
from binarylm.sscf_joint_diff import JointBitHead, torch_logits_to_bit_logits, bytes_to_bits, bayes_router_torch
LN2=math.log(2.0); dev=torch.device('cuda')
torch.backends.cuda.matmul.allow_tf32=False
def build_features(router, experts, ctx_bits, ctx_meta, word_bits, word_meta, y):
    # router [N,T,8], experts [N,15,T,8], ctx_bits list of 3 [N,T,8], ctx_meta [N,T] int32, word_bits list 3, word_meta [N,T] int32, y [N,T,8]
    router=router.float(); ctx_bits=[c.float() for c in ctx_bits]; word_bits=[w.float() for w in word_bits]; yf=y.float()
    N,T,_=router.shape
    order=(ctx_meta>>24).float()/16.0; count=torch.log1p((ctx_meta&0xffffff).float())/10.0; cov=((ctx_meta&0xffffff)>0).float()
    wlen=(word_meta>>24).float()/16.0; wcount=torch.log1p((word_meta&0xffffff).float())/10.0; wcov=((word_meta&0xffffff)>0).float()
    # expand meta to bit dim
    order=order[:,:,None].expand(-1,-1,8); count=count[:,:,None].expand(-1,-1,8); cov=cov[:,:,None].expand(-1,-1,8)
    wlen=wlen[:,:,None].expand(-1,-1,8); wcount=wcount[:,:,None].expand(-1,-1,8); wcov=wcov[:,:,None].expand(-1,-1,8)
    ctx1=ctx_bits[1]; word0=word_bits[0]
    corder=(ctx_meta>>24).float()[:,:,None]
    wlen_i=(word_meta>>24).float()[:,:,None]; wcnt_i=(word_meta&0xffffff).float()[:,:,None]
    # causal prefix bits within current byte
    yb=(yf>0.5)
    pref=torch.zeros((N,T,8,7),device=router.device,dtype=torch.float32)
    for b in range(1,8):
        for j in range(b): pref[:,:,b,j]=yb[:,:,j].float()
    bitoh=torch.eye(8,device=router.device,dtype=torch.float32).view(1,1,8,8).expand(N,T,8,8)
    e=experts.float().permute(0,2,3,1) # [N,T,8,15] -- this is huge float32; caller can keep half but here okay
    stats=torch.stack([e.mean(-1),e.std(-1,unbiased=False),e.amax(-1),e.amin(-1)],-1)
    feats=[router.unsqueeze(-1)] + [c.unsqueeze(-1) for c in ctx_bits] + [w.unsqueeze(-1) for w in word_bits]
    feats += [pref,bitoh,stats,
              order.unsqueeze(-1),count.unsqueeze(-1),cov.unsqueeze(-1),wlen.unsqueeze(-1),wcount.unsqueeze(-1),wcov.unsqueeze(-1),
              (ctx1*(corder>=8).float()).unsqueeze(-1), (ctx1*(corder>=12).float()).unsqueeze(-1),
              (ctx1*((ctx_meta&0xffffff)<10).float()[:,:,None]).unsqueeze(-1), (ctx1*((ctx_meta&0xffffff)>=100).float()[:,:,None]).unsqueeze(-1),
              (word0*(wlen_i>=4).float()).unsqueeze(-1), (word0*(wlen_i>=6).float()).unsqueeze(-1), (word0*(wcnt_i<100).float()).unsqueeze(-1)]
    return torch.cat(feats,-1).contiguous()
class Head(nn.Module):
    def __init__(self,fin,hid=128):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(fin,hid),nn.GELU(),nn.Linear(hid,hid),nn.GELU(),nn.Linear(hid,1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,r): return r + self.net(x).squeeze(-1)
def bpb_mask(pred,y,mask=None):
    l=F.binary_cross_entropy_with_logits(pred.float(),y.float(),reduction='none')
    if mask is not None: l=l[mask]
    return float(l.mean().item()/LN2*8.0)

def eval_calib(ckpt_path):
    ck=torch.load('/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt',map_location='cpu',weights_only=False)
    ext=ck['config']['external_hybrid']; ps=ck['config'].get('portable_static',{})
    lgs=torch.load('/home/ubuntu/data/calib_arch1_logits.pt',map_location='cpu')
    mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
    cal_lo=17_500_000; B=4; T=2048
    segs=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
    seg=torch.from_numpy(segs.astype(np.int64)); tgt=seg[:,1:]; y=bytes_to_bits(seg)
    view_t={str(v['id']):float(v.get('bit_temperature',1.0)) for v in external_view_specs(ext)}
    def bits(k,temp): return F.pad(torch_logits_to_bit_logits(lgs[k],tgt,temp),(0,0,1,0))
    canb=bits('canonical',float(ext['canonical'].get('bit_temperature',1.0)))
    nt={vid:bits(vid,view_t[vid]) for vid in view_t if vid.startswith('notokenlm')}
    by56=bits('bytelm56',view_t['bytelm56']); static=bits('bytelm64',float(ps.get('bit_temperature',1.0)))
    fusion={}
    for fe in ext.get('fusion_experts') or []:
        name=str(fe.get('name','wb')); fb=float(fe.get('canonical_weight',0.0))*canb
        for vid,w in (fe.get('external_weights') or {}).items(): fb=fb+float(w)*(nt[vid] if vid in nt else by56)
        fusion[name]=fb
    experts={'static':static,'canonical':canb,'bytelm56':by56}; experts.update(nt); experts.update(fusion)
    head=JointBitHead(ext,ps).eval()
    ext_bits={v['id']:experts[v['id']] for v in external_view_specs(ext)}
    fbs,fd,sfb=head.fusion_from_bits(canb,ext_bits,static)
    z=head.router_expert_stack(static,fbs,fd,sfb,ext_bits,canb)
    zf=F.pad(z.reshape(B,z.shape[1],(T-1)*8),(8,0))
    yf=bytes_to_bits(seg).reshape(B,T*8)
    Rbase=bayes_router_torch(zf,yf,head.alpha(),head.gamma(),head.router_priors).reshape(B,T,8).to(dev).float()
    slots=F.pad(head.expert_slots_for_extension(static,canb,ext_bits,fbs),(0,0,1,0)).to(dev)
    ctx_bits=[]
    for ai in [2,3,4]:
        arr=np.fromfile(f'/home/ubuntu/data/retr3_a{ai}.f32',dtype=np.float32).reshape(B,T,8)
        ctx_bits.append(torch.from_numpy(arr).to(dev))
    ctx_meta=torch.from_numpy(np.fromfile('/home/ubuntu/data/retr3_meta.i32',dtype=np.int32).reshape(B,T)).to(dev)
    word_bits=[]
    for bi in [0,2,4]:
        arr=np.fromfile(f'/home/ubuntu/data/wretr_b{bi}.f32',dtype=np.float32).reshape(B,T,8)
        word_bits.append(torch.from_numpy(arr).to(dev))
    word_meta=torch.from_numpy(np.fromfile('/home/ubuntu/data/wretr_meta.i32',dtype=np.int32).reshape(B,T)).to(dev)
    Yg=y.to(dev).float()
    def bp(z): return float(F.binary_cross_entropy_with_logits(z.float(),Yg).item()/LN2*8)
    print('CALIB Rbase full',round(bp(Rbase),6),'tail',round(float(F.binary_cross_entropy_with_logits(Rbase[:,1:],Yg[:,1:]).item()/LN2*8),6),flush=True)
    X=build_features(Rbase,slots,ctx_bits,ctx_meta,word_bits,word_meta,y.to(dev))
    obj=torch.load(ckpt_path,map_location='cpu',weights_only=False)
    model=Head(obj['fin'],obj['hid']).to(dev); model.load_state_dict(obj['state_dict']); model.eval()
    with torch.no_grad():
        pred=model(X.reshape(-1,obj['fin']),Rbase.reshape(-1)).reshape(B,T,8)
    print('CALIB head full',round(bp(pred),6),'tail',round(float(F.binary_cross_entropy_with_logits(pred[:,1:],Yg[:,1:]).item()/LN2*8),6),flush=True)
    return pred

def main():
    cache=torch.load('/home/ubuntu/data/arch1_wikishard_cache.pt',map_location='cpu',weights_only=False)
    router=cache['router_bits'].to(dev); experts=cache['expert_bits'].to(dev); y=cache['y_bits'].to(dev)
    N,T,_=router.shape
    ctx_bits=[torch.from_numpy(np.fromfile(f'/home/ubuntu/data/wq_ctx_a{i}.f32',dtype=np.float32).reshape(N,T,8)).to(dev) for i in range(3)]
    ctx_meta=torch.from_numpy(np.fromfile('/home/ubuntu/data/wq_ctx_meta.i32',dtype=np.int32).reshape(N,T)).to(dev)
    word_bits=[torch.from_numpy(np.fromfile(f'/home/ubuntu/data/wq_word_b{i}.f32',dtype=np.float32).reshape(N,T,8)).to(dev) for i in range(3)]
    word_meta=torch.from_numpy(np.fromfile('/home/ubuntu/data/wq_word_meta.i32',dtype=np.int32).reshape(N,T)).to(dev)
    print('loaded',router.shape,experts.shape,'ctx order cov',float((ctx_meta>0).float().mean()),'word cov',float((word_meta>0).float().mean()),flush=True)
    # split shards
    val_idx=[i for i in range(N) if i%5==0]; tr_idx=[i for i in range(N) if i%5!=0]
    # build features in chunks to save peak memory
    Xtr_list=[]; Ytr_list=[]; Rtr_list=[]
    for i in tr_idx:
        Xtr_list.append(build_features(router[i:i+1],experts[i:i+1],[c[i:i+1] for c in ctx_bits],ctx_meta[i:i+1],[w[i:i+1] for w in word_bits],word_meta[i:i+1],y[i:i+1])[:,1:])
    Xtr=torch.cat(Xtr_list,0); Rtr=torch.stack([router[i,1:] for i in tr_idx],0); Ytr=torch.stack([y[i,1:] for i in tr_idx],0)
    del Xtr_list; torch.cuda.empty_cache()
    Xva_list=[]
    for i in val_idx:
        Xva_list.append(build_features(router[i:i+1],experts[i:i+1],[c[i:i+1] for c in ctx_bits],ctx_meta[i:i+1],[w[i:i+1] for w in word_bits],word_meta[i:i+1],y[i:i+1])[:,1:])
    Xva=torch.cat(Xva_list,0); Rva=torch.stack([router[i,1:] for i in val_idx],0); Yva=torch.stack([y[i,1:] for i in val_idx],0)
    del Xva_list; torch.cuda.empty_cache()
    fin=Xtr.shape[-1]; print('features',fin,'train bits',Xtr.numel()//fin,'val bits',Xva.numel()//fin,flush=True)
    Xtr_flat=Xtr.reshape(-1,fin); Rtr_flat=Rtr.reshape(-1); Ytr_flat=Ytr.reshape(-1)
    Xva_flat=Xva.reshape(-1,fin); Rva_flat=Rva.reshape(-1); Yva_flat=Yva.reshape(-1)
    print('BASE shard val tail',round(bpb_mask(Rva_flat,Yva_flat),6),'train',round(bpb_mask(Rtr_flat,Ytr_flat),6),flush=True)
    base_train=bpb_mask(Rtr_flat,Ytr_flat)
    model=Head(fin,128).to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-3,weight_decay=1e-4)
    steps=2500; batch=16384; best=(9,None); t0=time.monotonic()
    for s in range(steps):
        idx=torch.randint(0,Xtr_flat.shape[0],(batch,),device=dev)
        out=model(Xtr_flat[idx],Rtr_flat[idx])
        loss=F.binary_cross_entropy_with_logits(out,Ytr_flat[idx])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if (s+1)%250==0:
            with torch.no_grad():
                vv=bpb_mask(model(Xva_flat,Rva_flat),Yva_flat)
                tt=bpb_mask(model(Xtr_flat[:200000],Rtr_flat[:200000]),Ytr_flat[:200000])
            print('STEP',s+1,'loss',round(float(loss.detach()),5),'val',round(vv,6),'train_sub',round(tt,6),'sec',round(time.monotonic()-t0,1),flush=True)
            if vv<best[0]:
                best=(vv,s+1); torch.save({'state_dict':model.state_dict(),'fin':fin,'hid':128,'step':s+1,'val_bpb':vv},'/home/ubuntu/data/fusion_retr_head.pt')
    torch.save({'state_dict':model.state_dict(),'fin':fin,'hid':128,'step':steps,'val_bpb':bpb_mask(model(Xva_flat,Rva_flat),Yva_flat)},'/home/ubuntu/data/fusion_retr_head_last.pt')
    print('BEST',best,flush=True)
    for pth in ['/home/ubuntu/data/fusion_retr_head.pt','/home/ubuntu/data/fusion_retr_head_last.pt']:
        if os.path.exists(pth):
            print('EVAL',pth,flush=True); eval_calib(pth)
if __name__=='__main__': main()
