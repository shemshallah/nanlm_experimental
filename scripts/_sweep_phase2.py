import os, json, copy, time, traceback, glob
import numpy as np, torch
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs, _fusion_experts_from_config
from binarylm.sscf_joint_diff import JointBitHead
from binarylm.sscf_unified import (CausalCorpusMemory, normalize_online_adaptation_config,
    normalize_context_router_config, normalize_expert_temperature_config,
    normalize_dynamic_eval_config, normalize_extra_router_views)
import scripts.train_unified_joint_1h as JT
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
CKPT='/home/ubuntu/data/ckpt/sscf_unified_retrieval/sscf_unified_external_byte_joint_best.pt'
OUT='/home/ubuntu/data/ckpt/sscf_unified_retrieval/sweep_results.json'
sys=SSCFUnifiedExternalByteSystem(CKPT,device='cuda',verbose=True,load_external=True)
base_router=copy.deepcopy(sys.external_config['router'])
base_cm=sys.corpus_memory
base_cm_args=dict(corpus_path=base_cm.corpus_path,orders=base_cm.orders,alphas=base_cm.alphas,
    word_K=base_cm.word_K,word_betas=base_cm.word_betas,exclude_span=base_cm.exclude_span,
    holdout_bytes=base_cm.holdout_bytes,cache_dir=str(base_cm.cache_dir) if base_cm.cache_dir else None,
    extra_corpus_paths=base_cm.extra_corpus_paths,long_orders=base_cm.long_orders,
    long_alpha=base_cm.long_alpha,word_bigram_betas=base_cm.word_bigram_betas)
mm=np.memmap('/home/ubuntu/data/v3data/wiki.train.raw',mode='r',dtype=np.uint8)
T=2048; B=4
calib_np=np.stack([np.asarray(mm[17_500_000+j*T:17_500_000+(j+1)*T],dtype=np.uint8).copy() for j in range(B)])
calib_seg=torch.from_numpy(calib_np.astype(np.int64)).cuda()
cfg=sys.external_config
nt_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='notokenlm']
bytm_views=[dict(v) for v in external_view_specs(cfg) if v.get('kind')=='bytelm_local64']
static_window=int(sys.portable_static_config.get('local_window',64))
ext_keys=sorted([str(v['id']) for v in external_view_specs(cfg)])
fusion_keys=sorted([str(fe.get('name','wb')) for fe in _fusion_experts_from_config(cfg)])
n_slots=2+len(ext_keys)+len(fusion_keys)
results=[]
if os.path.exists(OUT):
    try: results=json.load(open(OUT))
    except Exception: results=[]
def save():
    tmp=OUT+'.tmp'; json.dump(results,open(tmp,'w'),indent=2); os.replace(tmp,OUT)
# initial graph for non-ext variants
base_graph=JT.ExtEvalStatefulGraph(sys.self_extension,batch=4,n_experts=n_slots,chunk=256)
print('PHASE2_READY',flush=True)
def reset_state():
    sys.external_config['router']=copy.deepcopy(base_router)
    sys.corpus_memory=base_cm
    sys.online_adaptation=normalize_online_adaptation_config(False)
    sys.context_router=normalize_context_router_config(False)
    sys.expert_temperature=normalize_expert_temperature_config(False)
    sys.dynamic_eval=normalize_dynamic_eval_config(False)
    sys.stream_state_carry=False
    sys.extra_router_views=[]
def add_router_experts(names, priors=0.0):
    r=sys.external_config['router']; experts=list(r.get('experts') or []); pr=list(r.get('priors') or []) if r.get('priors') is not None else None
    for nm in names:
        if nm not in experts:
            experts.append(nm)
            if pr is not None: pr.append(float(priors))
    r['experts']=experts
    if pr is not None: r['priors']=pr
def run(name, setup=None):
    if name in [x.get('name') for x in results]:
        print('SKIP_EXISTING',name,flush=True); return
    t0=time.monotonic()
    try:
        reset_state()
        if setup: setup()
        head=JointBitHead(sys.external_config,sys.portable_static_config).cuda().eval()
        ev=JT.evaluate_unified(sys,head,base_graph,calib_seg,nt_views,bytm_views,static_window,n_slots)
        rec={'name':name,'extension_bpb':ev['extension_bpb'],'router_bpb':ev['router_bpb'],
             'base_router_bpb':ev.get('base_router_bpb'),'extension_segments':ev['extension_segments'],
             'sec':round(time.monotonic()-t0,2)}
        if 'dynamic_eval_modules' in ev: rec['dynamic_eval_modules']=ev['dynamic_eval_modules']
    except Exception as e:
        rec={'name':name,'error':repr(e),'trace':traceback.format_exc()[-1800:],'sec':round(time.monotonic()-t0,2)}
    results.append(rec); save(); print('RESULT',json.dumps(rec),flush=True)
# dynamic eval variants (test canonical first, then NT, then bytelm)
for tag,cfgd in [
 ('dyn_canonical_lr1e-4',{'enabled':True,'modules':['canonical'],'lr':1e-4,'block':256,'steps':1,'optimizer':'sgd'}),
 ('dyn_canonical_lr3e-4',{'enabled':True,'modules':['canonical'],'lr':3e-4,'block':256,'steps':1,'optimizer':'sgd'}),
 ('dyn_nt_lr1e-5',{'enabled':True,'modules':['notokenlm'],'lr':1e-5,'block':256,'steps':1,'optimizer':'sgd'}),
 ('dyn_nt_lr3e-5',{'enabled':True,'modules':['notokenlm'],'lr':3e-5,'block':256,'steps':1,'optimizer':'sgd'}),
 ('dyn_bytelm_lr1e-5',{'enabled':True,'modules':['bytelm'],'lr':1e-5,'block':256,'steps':1,'optimizer':'sgd'}),
 ('dyn_nt_bytelm_lr1e-5',{'enabled':True,'modules':['notokenlm','bytelm'],'lr':1e-5,'block':256,'steps':1,'optimizer':'sgd'}),
]:
    def setup_dyn(c=cfgd): sys.dynamic_eval=normalize_dynamic_eval_config(c)
    run(tag,setup_dyn)
# multi-corpus retrieval
extra_paths=[]
for pat in ['/home/ubuntu/data/public_mix/train_*.raw','/home/ubuntu/data/extra/train_code_extra.raw']:
    for fp in sorted(glob.glob(pat)):
        try:
            if os.path.isfile(fp) and os.path.getsize(fp)>0: extra_paths.append(fp)
        except OSError: pass
if extra_paths:
    def setup_multicorpus():
        args=dict(base_cm_args); args['extra_corpus_paths']=tuple(extra_paths)
        sys.corpus_memory=CausalCorpusMemory(**args)
    run('retr_multicorpus',setup_multicorpus)
else:
    print('NO_EXTRA_CORPUS_PATHS',flush=True)
print('PHASE2_DONE',len(results),flush=True)
