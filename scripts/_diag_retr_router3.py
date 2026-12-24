import numpy as np, torch, torch.nn.functional as F, itertools, os
from binarylm.sscf_external_unified import external_view_specs
from binarylm.sscf_joint_diff import torch_logits_to_bit_logits, bytes_to_bits, bayes_router_torch
LN2=np.log(2.0)
dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ck=torch.load('/home/ubuntu/data/ckpt/sscf_unified_arch1/sscf_unified_external_byte_joint_best.pt',map_location='cpu',weights_only=False)
ext=ck['config']['external_hybrid']; ps=ck['config'].get('portable_static',{})
lgs=torch.load('/home/ubuntu/data/calib_arch1_logits.pt',map_location='cpu')
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
cal_lo=17_500_000; B,T=4,2048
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
 for vid,w in (fe.get('external_weights') or {}).items():
  fb=fb+float(w)*(nt[vid] if vid in nt else by56)
 fusion[name]=fb
experts={'static':static,'canonical':canb,'bytelm56':by56}; experts.update(nt); experts.update(fusion)
r=ext['router']; cur=list(r['experts']); cur_pri=list(r['priors'])
cur_m=[('static' if n in ('static_warm','st') else n) for n in cur]
Y=y.to(dev); Yflat=Y.reshape(B,-1)
names_order=['canonical','notokenlm_ft18','notokenlm_ft20','notokenlm_ft16','notokenlm_ft14','notokenlm_ft24','notokenlm_ft10','bytelm56']
def ev_arrays(zlist,priors,alpha,gamma):
 z=torch.stack([x.reshape(B,-1).to(dev) for x in zlist],1).float()
 out=bayes_router_torch(z,Yflat,torch.tensor(alpha,device=dev),torch.tensor(gamma,device=dev),torch.tensor(priors,dtype=torch.float32,device=dev)).reshape(B,T,8)
 full=float(F.binary_cross_entropy_with_logits(out,Y).item()/LN2*8)
 tail=float(F.binary_cross_entropy_with_logits(out[:,1:],Y[:,1:]).item()/LN2*8)
 return full,tail
base=[experts[n] for n in cur_m]
base_pri=list(cur_pri)
print('CUR',ev_arrays(base,base_pri,r['alpha'],r['gamma']),flush=True)
# load retr3 bits
alphas_lbl=[0.05,0.2,0.5,1.0,2.0,5.0]
retr_files=[f'/home/ubuntu/data/retr3_a{i}.f32' for i in range(len(alphas_lbl))]
if all(os.path.exists(f) for f in retr_files):
    retr=[]
    for f in retr_files:
        b=np.fromfile(f,dtype=np.float32).reshape(B,T,8)[:,1:].copy()
        full=torch.zeros((B,T,8)); full[:,1:,:]=torch.from_numpy(b)
        retr.append(full)
    pri=base_pri+[0.0]
    for ai,al in enumerate(alphas_lbl):
        for sc in [0.5,1.0]:
            x=retr[ai]*sc
            for a,g in [(1.5,0.949),(1.98,0.949),(1.5,0.97)]:
                full,tail=ev_arrays(base+[x],pri,a,g)
                print('CTX3',al,'sc',sc,'a',a,'g',g,'full',round(full,6),'tail',round(tail,6),flush=True)
    # try pair of alphas
    for ai,aj in [(0,3),(1,3),(2,3),(0,4)]:
        for a,g in [(1.5,0.949),(1.98,0.949)]:
            full,tail=ev_arrays(base+[retr[ai],retr[aj]],base_pri+[0.0,0.0],a,g)
            print('PAIR',alphas_lbl[ai],alphas_lbl[aj],'a',a,'g',g,'full',round(full,6),'tail',round(tail,6),flush=True)
else:
    print('no retr3 yet',flush=True)
