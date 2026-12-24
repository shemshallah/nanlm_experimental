import os, json, copy, time, traceback, math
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
base_rs=int(sys.self_extension.reasoning_steps)
base_gate=float(sys.self_extension.self_gate.detach().cpu())
base_pl_lr=float(sys.self_extension.plasticity.lr); base_pl_decay=float(sys.self_extension.plasticity.decay); base_pl_norm=float(sys.self_extension.plasticity.max_norm)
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
ext_graph=JT.ExtEvalStatefulGraph(sys.self_extension,batch=4,n_experts=n_slots,chunk=256)
print('HARNESS_READY','nt_views',[v['id'] for v in nt_views],'bytm',[v.get('local_window') for v in bytm_views],'static_window',static_window,'n_slots',n_slots,flush=True)
results=[]
if os.path.exists(OUT):
    try: results=json.load(open(OUT))
    except Exception: results=[]
def save():
    tmp=OUT+'.tmp'; json.dump(results,open(tmp,'w'),indent=2); os.replace(tmp,OUT)
def reset_state():
    sys.external_config['router']=copy.deepcopy(base_router)
    sys.corpus_memory=base_cm
    sys.online_adaptation=normalize_online_adaptation_config(False)
    sys.context_router=normalize_context_router_config(False)
    sys.expert_temperature=normalize_expert_temperature_config(False)
    sys.dynamic_eval=normalize_dynamic_eval_config(False)
    sys.stream_state_carry=False
    sys.extra_router_views=[]
    sys.external_config['extra_router_views']=[] if False else base_router.get('extra_router_views',[]) if False else []
    sys.self_extension.reasoning_steps=base_rs
    sys.self_extension.cfg['reasoning_steps']=base_rs
    sys.self_extension.self_gate.data.fill_(base_gate)
    sys.self_extension.plasticity.lr=base_pl_lr; sys.self_extension.plasticity.decay=base_pl_decay; sys.self_extension.plasticity.max_norm=base_pl_norm
def add_router_experts(names, priors=0.0):
    r=sys.external_config['router']; experts=list(r.get('experts') or []); pr=list(r.get('priors') or []) if r.get('priors') is not None else None
    for nm in names:
        if nm not in experts:
            experts.append(nm)
            if pr is not None: pr.append(float(priors))
    r['experts']=experts
    if pr is not None: r['priors']=pr
def run(name, setup=None, need_graph=False):
    if name in [x.get('name') for x in results]:
        print('SKIP_EXISTING',name,flush=True); return
    t0=time.monotonic()
    try:
        reset_state()
        graph=ext_graph
        if setup is not None:
            out=setup()
            if need_graph or out is True:
                graph=JT.ExtEvalStatefulGraph(sys.self_extension,batch=4,n_experts=n_slots,chunk=256)
        head=JointBitHead(sys.external_config,sys.portable_static_config).cuda().eval()
        ev=JT.evaluate_unified(sys,head,graph,calib_seg,nt_views,bytm_views,static_window,n_slots)
        rec={'name':name,'extension_bpb':ev['extension_bpb'],'router_bpb':ev['router_bpb'],
             'base_router_bpb':ev.get('base_router_bpb'),'extension_segments':ev['extension_segments'],
             'sec':round(time.monotonic()-t0,2)}
        if 'dynamic_eval_modules' in ev: rec['dynamic_eval_modules']=ev['dynamic_eval_modules']
        if ev.get('stream_state_carry'): rec['stream_state_carry']=True
    except Exception as e:
        rec={'name':name,'error':repr(e),'trace':traceback.format_exc()[-1500:],'sec':round(time.monotonic()-t0,2)}
    results.append(rec); save()
    print('RESULT',json.dumps(rec),flush=True)
    if need_graph:
        try: ext_graph_local=None
        except Exception: pass
# --- baseline
run('base')
# --- online adaptation
for tag,cfg_o in [
 ('online_lr1e-3',{'enabled':True,'lr':1e-3}),
 ('online_lr2e-3',{'enabled':True,'lr':2e-3}),
 ('online_lr5e-3',{'enabled':True,'lr':5e-3}),
 ('online_lr1e-2',{'enabled':True,'lr':1e-2}),
 ('online_lr2e-3_prior0',{'enabled':True,'lr':2e-3,'base_prior':0.0}),
 ('online_lr2e-3_notemp',{'enabled':True,'lr':2e-3,'temperature_grid':[]}),
 ('online_lr2e-3_nobias',{'enabled':True,'lr':2e-3,'use_bias_strategy':False}),
 ('online_lr5e-3_prior0',{'enabled':True,'lr':5e-3,'base_prior':0.0}),
]:
    run(tag,lambda c=cfg_o: setattr(sys,'online_adaptation',normalize_online_adaptation_config(c)))
# --- per-bit router
run('per_bit',lambda: sys.external_config['router'].update({'per_bit_positions':True}))
run('per_bit_a1.5_g0.96',lambda: sys.external_config['router'].update({'per_bit_positions':True,'alpha':1.5,'gamma':0.96}))
# --- context router
for tag,cfg_c in [
 ('ctx_b0.25',{'enabled':True,'beta':0.25}),
 ('ctx_b0.5',{'enabled':True,'beta':0.5}),
 ('ctx_b1.0',{'enabled':True,'beta':1.0}),
 ('ctx_b0.5_a0.5_g0.95',{'enabled':True,'beta':0.5,'alpha_bucket':0.5,'gamma_bucket':0.95}),
]:
    def setup_ctx(c=cfg_c):
        norm=normalize_context_router_config(c); sys.context_router=norm; sys.external_config['router']['context_buckets']=norm
    run(tag,setup_ctx)
# --- expert temp
for tag,cfg_e in [
 ('et_lr0.005',{'enabled':True,'lr':0.005}),
 ('et_lr0.01',{'enabled':True,'lr':0.01}),
 ('et_lr0.02',{'enabled':True,'lr':0.02}),
 ('et_lr0.01_shared',{'enabled':True,'lr':0.01,'per_bit':False}),
]:
    def setup_et(c=cfg_e):
        norm=normalize_expert_temperature_config(c); sys.expert_temperature=norm; sys.external_config['router']['online_expert_temperature']=norm
    run(tag,setup_et)
# --- stream carry
run('stream_carry',lambda: setattr(sys,'stream_state_carry',True))
def setup_online_sc():
    sys.stream_state_carry=True; sys.online_adaptation=normalize_online_adaptation_config({'enabled':True,'lr':2e-3})
run('stream_carry_online2e-3',setup_online_sc)
# --- extra views
def make_view(id,kind,**kw):
    v={'id':id,'kind':kind,'bit_temperature':float(kw.pop('bit_temperature',0.9 if kind=='notokenlm' else 1.19))}; v.update(kw); return v
for tag,v in [
 ('extra_nt_theta1.2',make_view('extra_nt_theta12','notokenlm',theta=1.2)),
 ('extra_nt_theta2.2',make_view('extra_nt_theta22','notokenlm',theta=2.2)),
 ('extra_bt_w48',make_view('extra_bt_w48','bytelm_local64',local_window=48)),
 ('extra_bt_w72',make_view('extra_bt_w72','bytelm_local64',local_window=72)),
 ('extra_bt_w96',make_view('extra_bt_w96','bytelm_local64',local_window=96)),
]:
    def setup_ev(vv=v):
        views=normalize_extra_router_views([vv]); sys.extra_router_views=views; sys.external_config['extra_router_views']=views; add_router_experts([vv['id']])
    run(tag,setup_ev)
# --- retrieval expansion named experts
def setup_retr(update,names):
    def fn():
        args=dict(base_cm_args); args.update(update)
        sys.corpus_memory=CausalCorpusMemory(**args)
        add_router_experts(names)
    return fn
run('retr_long_16_24_32',setup_retr({'long_orders':(16,24,32),'long_alpha':0.05},['corpus_memory_long']))
run('retr_word_bigram',setup_retr({'word_bigram_betas':(0.001,)},['corpus_memory_word_bigram']))
run('retr_long_and_wordbigram',setup_retr({'long_orders':(16,24,32),'long_alpha':0.05,'word_bigram_betas':(0.001,)},['corpus_memory_long','corpus_memory_word_bigram']))
# --- extension reasoning with restored nonzero gate
run('ext_gate0.065_r1',lambda: sys.self_extension.self_gate.data.fill_(0.065),need_graph=True)
run('ext_gate0.065_r2',lambda: (sys.self_extension.self_gate.data.fill_(0.065), setattr(sys.self_extension,'reasoning_steps',2), sys.self_extension.cfg.__setitem__('reasoning_steps',2)),need_graph=True)
run('ext_gate0.065_r4',lambda: (sys.self_extension.self_gate.data.fill_(0.065), setattr(sys.self_extension,'reasoning_steps',4), sys.self_extension.cfg.__setitem__('reasoning_steps',4)),need_graph=True)
run('ext_gate0.065_r2_fast',lambda: (sys.self_extension.self_gate.data.fill_(0.065), setattr(sys.self_extension,'reasoning_steps',2), sys.self_extension.cfg.__setitem__('reasoning_steps',2), setattr(sys.self_extension.plasticity,'lr',0.08), setattr(sys.self_extension.plasticity,'max_norm',12.0)),need_graph=True)
print('PHASE1_DONE',len(results),flush=True)
