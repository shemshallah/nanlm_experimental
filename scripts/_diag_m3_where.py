import numpy as np, torch, torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs, BitFirstSymbioticHead
from binarylm.sscf_joint_diff import JointBitHead, torch_logits_to_bit_logits, bytes_to_bits, bayes_router_torch
from binarylm.sscf_retrieval_unified import probs_to_bit_logits
from scripts.train_unified_joint_1h import canonical_logits, nt_logits, bytm_dual_view_logits
LN2=np.log(2.0)
p='/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt'
sys=SSCFUnifiedExternalByteSystem(p,device='cpu',load_external=False,verbose=False)
L=torch.load('/home/ubuntu/data/calib_arch1_logits.pt',map_location='cpu')
cfg=sys.external_config
nt_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='notokenlm']
bytm_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='bytelm_local64']
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
cal_lo=17_500_000; B,T=4,2048
segs=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
seg=torch.from_numpy(segs.astype(np.int64)); tgt=seg[:,1:]; y=bytes_to_bits(tgt)
head=JointBitHead(cfg,sys.portable_static_config).eval()
canb=torch_logits_to_bit_logits(L['canonical'],tgt,head.temp('canonical'))
ext_bits={}
for v in nt_views:
    vid=str(v['id']); ext_bits[vid]=torch_logits_to_bit_logits(L[vid],tgt,head.temp(vid))
for v in bytm_views:
    vid=str(v['id']); w=int(v.get('local_window',64)); ext_bits[vid]=torch_logits_to_bit_logits(L[f'bytelm{w}'],tgt,head.temp(vid))
static_bits=torch_logits_to_bit_logits(L['bytelm64'],tgt,head.temp('static'))
fbs,fd,sfb=head.fusion_from_bits(canb,ext_bits,static_bits)
z=head.router_expert_stack(static_bits,fbs,fd,sfb,ext_bits,canb)
zfull=F.pad(z.reshape(B,z.shape[1],(T-1)*8),(8,0))
y_full=bytes_to_bits(seg)
rflat=bayes_router_torch(zfull,y_full.reshape(B,T*8),head.alpha(),head.gamma(),head.router_priors)
portable=rflat.reshape(B,T,8)[:,1:,:]
# M3 old route
Z=np.load('/home/ubuntu/data/m3/m2_data.npz')
hb=BitFirstSymbioticHead(cfg)
# build canb_np/ext_names
ext_names=[str(v['id']) for v in nt_views+bytm_views]
portable_bits=portable.detach().numpy()
m3_bits=np.zeros_like(portable_bits)
for j in range(B):
    pref=f'train_calib__{j}'
    X=np.asarray(Z[pref+'__X'],dtype=np.float32); rawn=np.asarray(Z[pref+'__rawn'],dtype=np.float32)
    yj=np.asarray(Z[pref+'__y'],dtype=np.float32); zb=np.asarray(Z[pref+'__zbase'],dtype=np.float32)
    st=(zb+np.concatenate([X,rawn],1)@sys.m3_warm_w).astype(np.float32)
    ext_j={}
    for v in nt_views+bytm_views:
        vid=str(v['id']); w=int(v.get('local_window',64)) if v.get('kind')=='bytelm_local64' else 0
        key=vid if v.get('kind')=='notokenlm' else f'bytelm{w}'
        ext_j[vid]=L[key][j].numpy()
    canb1,extb1=hb.feeder_bits(segs[j],L['canonical'][j].numpy(),ext_j)
    fb1,fd1=hb.fuse(canb1,extb1)
    pred=hb.route(st,fb1,fd1,extb1,yj,base_bits=zb)
    m3_bits[j]=torch.from_numpy(pred).reshape(T,8)[1:]
def per_byte_bpb(z):
    p=1/(1+np.exp(-np.clip(z,-30,30)))
    return -np.mean(np.where(y.numpy()>0.5,np.log2(np.maximum(p,1e-9)),np.log2(np.maximum(1-p,1e-9))),axis=-1)*8 # [B,T-1]
pb=per_byte_bpb(portable_bits); mb=per_byte_bpb(m3_bits)
print('port',pb.mean(),'m3',mb.mean(),'delta',(mb-pb).mean(),flush=True)
# top positions where M3 improves
diff=mb-pb # negative better
flat=np.argsort(diff.reshape(-1))
print('TOP M3 BETTER (pos, delta, pbyte, mbyte, context,target):',flush=True)
for idx in flat[:30]:
    j,t=divmod(int(idx),T-1)
    # t index in tail (0..2046) corresponds target byte index t+1
    bt=t+1
    ctx=bytes(segs[j][max(0,bt-40):bt]).decode('utf-8','replace')
    tgtb=bytes([int(segs[j][bt])]).decode('utf-8','replace')
    print(j,bt,round(float(diff[j,t]),3),round(float(pb[j,t]),3),round(float(mb[j,t]),3),repr(ctx[-35:]),repr(tgtb),flush=True)
print('TOP PORTABLE BETTER:',flush=True)
for idx in flat[-15:][::-1]:
    j,t=divmod(int(idx),T-1); bt=t+1
    ctx=bytes(segs[j][max(0,bt-40):bt]).decode('utf-8','replace'); tgtb=bytes([int(segs[j][bt])]).decode('utf-8','replace')
    print(j,bt,round(float(diff[j,t]),3),round(float(pb[j,t]),3),round(float(mb[j,t]),3),repr(ctx[-35:]),repr(tgtb),flush=True)
# gain by byte category
chars=segs[:,1:].astype(int)
for name,mask in [('lower',(chars>=97)&(chars<=122)),('upper',(chars>=65)&(chars<=90)),('digit',(chars>=48)&(chars<=57)),('space',chars==32),('punct',(chars<48)|((chars>57)&(chars<65))|((chars>90)&(chars<97))|(chars>122)),('utf8',chars>=128)]:
    print('CAT',name,'frac',round(float(mask.mean()),3),'port',round(float(pb[mask].mean()),4),'m3',round(float(mb[mask].mean()),4),'delta',round(float((mb-pb)[mask].mean()),4),'contrib',round(float((mb-pb)[mask].sum()/mask.size),4),flush=True)
np.save('/home/ubuntu/data/calib_where_pb.npy',pb); np.save('/home/ubuntu/data/calib_where_mb.npy',mb)
