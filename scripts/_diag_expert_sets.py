import numpy as np, torch, torch.nn.functional as F, itertools, time
from binarylm.sscf_external_unified import external_view_specs
from binarylm.sscf_joint_diff import torch_logits_to_bit_logits, bytes_to_bits
from binarylm.sscf_unified import bayes_tier_router
LN2=np.log(2.0)
ck=torch.load('/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt',map_location='cpu',weights_only=False)
ext=ck['config']['external_hybrid']; ps=ck['config'].get('portable_static',{})
lgs=torch.load('/home/ubuntu/data/calib_arch1_logits.pt',map_location='cpu')
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
cal_lo=17_500_000; B,T=4,2048
segs=np.stack([np.asarray(mm[cal_lo+j*T:cal_lo+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
seg=torch.from_numpy(segs.astype(np.int64)); tgt=seg[:,1:]; y=bytes_to_bits(seg)
def bits_from_byte(kk,temp):
    b=torch_logits_to_bit_logits(lgs[kk],tgt,temp) # [4,2047,8]
    return F.pad(b,(0,0,1,0))
can_t=float(ext['canonical'].get('bit_temperature',1.0))
view_t={str(v['id']):float(v.get('bit_temperature',1.0)) for v in external_view_specs(ext)}
static_t=float(ps.get('bit_temperature',1.0))
canb=bits_from_byte('canonical',can_t)
nt={vid:bits_from_byte(vid,view_t[vid]) for vid in view_t if vid.startswith('notokenlm')}
by56=bits_from_byte('bytelm56',view_t['bytelm56'])
static=bits_from_byte('bytelm64',static_t)
# fusion experts from config
fusion={}
for fe in ext.get('fusion_experts') or []:
    name=str(fe.get('name','wb'))
    fb=float(fe.get('canonical_weight',0.0))*canb
    for vid,w in (fe.get('external_weights') or {}).items():
        src=nt[vid] if vid in nt else (by56 if vid=='bytelm56' else None)
        if src is None: raise ValueError((name,vid))
        fb=fb+float(w)*src
    fusion[name]=fb
experts={'static':static,'canonical':canb,'bytelm56':by56}
experts.update(nt); experts.update(fusion)
print('experts',list(experts.keys()),flush=True)
def eval_router(names,alpha,gamma,priors=None):
    zlist=[experts[n] for n in names]
    # per segment
    outs=[]
    for j in range(B):
        z=torch.stack([x[j].reshape(-1) for x in zlist],0).numpy()
        yy=y[j].reshape(-1).numpy()
        pr=None
        if priors is not None:
            pr=np.asarray(priors,dtype=np.float32)
        o=bayes_tier_router(z,yy,alpha=float(alpha),gamma=float(gamma),priors=pr)
        p=jnp=1/(1+np.exp(-np.clip(o,-30,30)))
        loss=-np.mean(yy*np.log2(np.maximum(p,1e-9))+(1-yy)*np.log2(np.maximum(1-p,1e-9)))*8
        # tail only last 2047 bytes (skip first 8 bits)
        o2=o[8:]; y2=yy[8:]; p2=1/(1+np.exp(-np.clip(o2,-30,30)))
        loss2=-np.mean(y2*np.log2(np.maximum(p2,1e-9))+(1-y2)*np.log2(np.maximum(1-p2,1e-9)))*8
        outs.append((loss,loss2))
    return float(np.mean([a for a,b in outs])), float(np.mean([b for a,b in outs])), [round(b,6) for a,b in outs]
r=ext['router']; cur=list(r['experts']); cur_pri=list(r['priors'])
# map current names: static_warm, wb_*, bytelm56, syn20
alias={'static_warm':'static','st':'static','bytelm56':'bytelm56'}
cur_mapped=[]
for n in cur:
    if n in ('static_warm','st'): cur_mapped.append('static')
    elif n in experts: cur_mapped.append(n)
    else: raise ValueError(n)
print('current',cur_mapped,flush=True)
print('CURRENT',eval_router(cur_mapped,r['alpha'],r['gamma'],cur_pri),flush=True)
all15=['static','canonical']+sorted(nt.keys())+['bytelm56']+sorted(fusion.keys())
print('all15',all15,flush=True)
base_pri=[0.0]*len(all15)
print('ALL15 uniform',eval_router(all15,r['alpha'],r['gamma'],base_pri),flush=True)
raw_set=['static']+sorted(nt.keys())+['bytelm56']
print('RAWSET',eval_router(raw_set,r['alpha'],r['gamma'],[0.0]*len(raw_set)),flush=True)
raw_can=['static','canonical']+sorted(nt.keys())+['bytelm56']
print('RAWCAN',eval_router(raw_can,r['alpha'],r['gamma'],[0.0]*len(raw_can)),flush=True)
fus_set=['static']+sorted(fusion.keys())+['bytelm56']
print('FUSSET',eval_router(fus_set,r['alpha'],r['gamma'],[0.0]*len(fus_set)),flush=True)
# grid alpha gamma on all15, no priors
best=(9,None)
for alpha in [0.5,1.0,1.5,1.98,2.5,3.0]:
    for gamma in [0.92,0.949,0.97,0.985,0.995,0.999]:
        full,tail,_=eval_router(all15,alpha,gamma,base_pri)
        if full<best[0]: best=(full,(alpha,gamma,tail))
print('BEST_ALL15_GRID',best,flush=True)
# best on current expert list too
bestc=(9,None)
for alpha in [1.0,1.5,1.98,2.5,3.0]:
    for gamma in [0.92,0.949,0.97,0.985,0.995,0.999]:
        full,tail,_=eval_router(cur_mapped,alpha,gamma,cur_pri)
        if full<bestc[0]: bestc=(full,(alpha,gamma,tail))
print('BEST_CURRENT_GRID',bestc,flush=True)
# static high prior variants for all15
for pw in [0.0,0.00025,1.0,8.0]:
    pr=[pw]+[0.0]*(len(all15)-1)
    print('ALL15 prior',pw,eval_router(all15,r['alpha'],r['gamma'],pr),flush=True)
