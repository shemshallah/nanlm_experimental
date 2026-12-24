import json, time, os
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs, BitFirstSymbioticHead
from binarylm.sscf_joint_diff import JointBitHead, torch_logits_to_bit_logits, bytes_to_bits, bayes_router_torch
from binarylm.sscf_retrieval_unified import probs_to_bit_logits
from scripts.train_unified_joint_1h import canonical_logits, nt_logits, bytm_dual_view_logits
LN2=np.log(2.0)
p='/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt'
sys=SSCFUnifiedExternalByteSystem(p,device='cuda',load_external=True)
head=JointBitHead(sys.external_config,sys.portable_static_config).cuda().eval()
cfg=sys.external_config
nt_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='notokenlm']
bytm_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='bytelm_local64']
print('NT_VIEWS',[v['id'] for v in nt_views],'BYTM_VIEWS',[(v['id'],v.get('local_window')) for v in bytm_views], 'STATIC_WINDOW', sys.portable_static_config.get('local_window'), flush=True)
nt=sys._backbones['notokenlm'][1]; by=sys._backbones['bytelm'][1]
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
cal_lo=17_500_000; B,T=4,2048
segs=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
cache_path='/home/ubuntu/data/calib_arch1_logits.pt'
if os.path.exists(cache_path):
    logits=torch.load(cache_path)
    print('LOADED_LOGITS', list(logits.keys()), flush=True)
else:
    seg=torch.from_numpy(segs.astype(np.int64)).cuda()
    with torch.no_grad():
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            lgs={'canonical':canonical_logits(sys,seg,use_autocast=False)}
            for v in nt_views: lgs[str(v['id'])]=nt_logits(nt,v,seg,use_autocast=False)
            dual=bytm_dual_view_logits(by,seg,[56,64])
        lgs['bytelm56']=dual[56][:,1:].float().cpu()
        lgs['bytelm64']=dual[64][:,1:].float().cpu()
        lgs['canonical']=lgs['canonical'].float().cpu()
        for v in nt_views: lgs[str(v['id'])]=lgs[str(v['id'])].float().cpu()
        logits=lgs
    torch.save(logits,cache_path)
    print('SAVED_LOGITS', flush=True)
seg=torch.from_numpy(segs.astype(np.int64)).cuda(); tgt=seg[:,1:]; yb=bytes_to_bits(tgt); y_full=bytes_to_bits(seg)
def bit_bpb(z): return float(F.binary_cross_entropy_with_logits(z.float(),yb.float()).item()/LN2*8.0)
# per expert bit bpb
with torch.no_grad():
    canb=torch_logits_to_bit_logits(logits['canonical'].cuda(),tgt,head.temp('canonical'))
    ext_bits={}
    for v in nt_views:
        vid=str(v['id']); ext_bits[vid]=torch_logits_to_bit_logits(logits[vid].cuda(),tgt,head.temp(vid))
    for v in bytm_views:
        vid=str(v['id']); w=int(v.get('local_window',64)); key=f'bytelm{w}'
        ext_bits[vid]=torch_logits_to_bit_logits(logits[key].cuda(),tgt,head.temp(vid))
    static_bits=torch_logits_to_bit_logits(logits['bytelm64'].cuda(),tgt,head.temp('static'))
    fbs,fd,sfb=head.fusion_from_bits(canb,ext_bits,static_bits)
    z=head.router_expert_stack(static_bits,fbs,fd,sfb,ext_bits,canb)
    E=z.shape[1]; zfull=F.pad(z.reshape(B,E,(T-1)*8),(8,0))
    rflat=bayes_router_torch(zfull,y_full.reshape(B,T*8),head.alpha(),head.gamma(),head.router_priors)
    router_bits=rflat.reshape(B,T,8)[:,1:,:]
print('EXPERT_BPB', {k: round(bit_bpb(torch_logits_to_bit_logits(logits[k].cuda(),tgt,1.0)),6) for k in logits}, flush=True)
print('PORTABLE_ROUTER_BPB', round(bit_bpb(router_bits),6), 'per_seg', [round(float(F.binary_cross_entropy_with_logits(router_bits[j].float(),yb[j].float()).item()/LN2*8),6) for j in range(B)], flush=True)
# numpy bits per segment for old route comparison
def np_bits(logit_key, temp):
    arr=logits[logit_key].numpy()
    return np.stack([probs_to_bit_logits(torch.softmax(float(temp)*torch.from_numpy(arr[j]),-1),segs[j]) for j in range(B)],0)
can_np=np_bits('canonical', float(head.temp('canonical').detach().cpu()))
ext_np={str(v['id']): np_bits(str(v['id']) if str(v['id']) in logits else ('bytelm56' if int(v.get('local_window',64))==56 else 'bytelm64'), float(head.temp(str(v['id'])).detach().cpu())) for v in nt_views+bytm_views}
static_np=np_bits('bytelm64', float(head.temp('static').detach().cpu()))
# load m2 cached features
Z=np.load('/home/ubuntu/data/m3/m2_data.npz')
hb=BitFirstSymbioticHead(sys.external_config)
st_m3=[]; syn20=[]; st_static=[]; ys=[]
for j in range(B):
    pref=f'train_calib__{j}'
    X=np.asarray(Z[pref+'__X'],dtype=np.float32); rawn=np.asarray(Z[pref+'__rawn'],dtype=np.float32)
    y=np.asarray(Z[pref+'__y'],dtype=np.float32); zb=np.asarray(Z[pref+'__zbase'],dtype=np.float32)
    st_m3.append((zb+np.concatenate([X,rawn],1)@sys.m3_warm_w).astype(np.float32))
    ys.append(y)
    # build fusion bits for this segment
    canb1, extb1 = hb.feeder_bits(segs[j], logits['canonical'][j].numpy(), {k:v[j].numpy() for k,v in logits.items() if k in ext_np})
    fb1,fd1=hb.fuse(canb1,extb1)
    syn20.append(fb1['syn20'])
st_m3=np.stack(st_m3); syn20=np.stack(syn20); ys=np.stack(ys)
# hb.route expects per-segment arrays; test old path full score and manual route with static choices
def old_route_per_seg(static_arr, y_arr=ys):
    bps=[]
    for j in range(B):
        canb, extb = hb.feeder_bits(segs[j], logits['canonical'][j].numpy(), {k:v[j].numpy() for k,v in logits.items() if k in ext_np})
        fb,fd=hb.fuse(canb,extb)
        pred=hb.route(static_arr[j], fb, fd, extb, y_arr[j], base_bits=None)
        bps.append(float(F.binary_cross_entropy_with_logits(torch.from_numpy(pred),torch.from_numpy(y_arr[j])).item()/LN2*8))
    return bps
for name, arr in [('st_m3',st_m3),('syn20',syn20),('bytelm64',static_np)]:
    bps=old_route_per_seg(arr)
    print('OLDROUTE',name,'mean',round(float(np.mean(bps)),6),'per_seg',[round(v,6) for v in bps], flush=True)
# also manual score_segment full check
bps=[]
for j in range(B):
    pref=f'train_calib__{j}'
    X=np.asarray(Z[pref+'__X'],dtype=np.float32); rawn=np.asarray(Z[pref+'__rawn'],dtype=np.float32)
    y=np.asarray(Z[pref+'__y'],dtype=np.float32); zb=np.asarray(Z[pref+'__zbase'],dtype=np.float32)
    ext_j={k:v[j].numpy() for k,v in logits.items() if k in ext_np}
    res=sys.score_segment(segs[j],X,y,zb,rawn=rawn,canonical_logits=logits['canonical'][j].numpy(),external_logits=ext_j)
    bps.append(float(res['bpb']))
print('OLD_FULL_MEAN',round(float(np.mean(bps)),6),'per_seg',[round(v,6) for v in bps], flush=True)
# expert rotation compensation trick? check static_m3 residual with syn20 blend
for w in [0.0,0.1,0.2,0.5]:
    arr=(1-w)*st_m3 + w*syn20
    bps=old_route_per_seg(arr)
    print('MIXST',w,round(float(np.mean(bps)),6),flush=True)
