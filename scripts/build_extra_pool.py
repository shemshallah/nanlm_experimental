#!/usr/bin/env python3
"""Build fresh train-only v7d feature rows from raw wiki train (Kaggle paths)."""
from __future__ import annotations
import argparse, ctypes, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CAL_LO, CAL_HI, HOLDOUT = 17_500_000, 17_508_192, 2_000_000
SEQ = 1025
LEGACY_ORDERS = (2, 4, 6, 8, 10, 12, 16)
CHAR_ORDERS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)
CHAR_ALPHAS = (-8.0, -16.0, 4.0)
WORD4_PARAMS = (-4.0, -4.0, -2.0, -4.0)
ADAPT_CONFIGS = [
    ((1,2,3,4,5,6,8,10,12,16,24,32), (-4.0, -8.0, -16.0)),
    ((1,2,3,4,5,6,8,10,12,16,24,32), (-2.0, -3.0, -6.0, -12.0)),
    ((1,2,3,4,6,8,12,16), (-2.0, -4.0, -8.0)),
]
CHANNEL_NAMES = [
    "char_context_alpha1.0", "char_context_alpha2.0", "word_bigram_beta0.02",
    "char_wb_dyn8", "char_wb_dyn16", "char_alpha4",
    "word_hier_prefix", "word_hier_bigram", "word_hier_trigram", "word_hier_fourgram",
    "adaptive_stream_alpha-4", "adaptive_stream_alpha-8", "adaptive_stream_alpha-16",
    "adaptive_stream_alpha-2", "adaptive_stream_alpha-3", "adaptive_stream_alpha-6",
    "adaptive_stream_alpha-12", "adaptive_short_alpha-2", "adaptive_short_alpha-4",
    "adaptive_short_alpha-8",
]
LOCAL_ALPHAS = [-4.0, -6.0, -8.0] * 4
LOCAL_WLOCALS = [0.0] * 3 + [1.0] * 3 + [2.0] * 3 + [4.0] * 3
LOCAL_NAMES = [f"corpus_local_w{w:g}_a{a:g}" for w in (0.0,1.0,2.0,4.0) for a in (-4.0,-6.0,-8.0)]
MIX_CONFIGS = [
    dict(buckets=5, bucket_kind=1, lr=0.04),
    dict(buckets=2, bucket_kind=3, lr=0.05),
    dict(buckets=5, bucket_kind=1, lr=0.07),
    dict(buckets=4, bucket_kind=2, lr=0.04),
    dict(raw_expert=32+10), dict(raw_expert=32+5), dict(raw_expert=32+12), dict(raw_expert=32+13),
]
MIX_NAMES = ["online_mix_k1b5_lr04","online_mix_k3b2_lr05","online_mix_k1b5_lr07","online_mix_matchb4_lr04",
             "online_match","online_lowerbyte","online_order1","online_order2"]
BASE_N = 32; BASE_MASK = [1]*BASE_N; BASE_MASK[5]=0

def compute_static10(rows, raw_path, mask_path):
    from binarylm.sscf_unified import CausalCorpusMemory, _get_corpus_memory_lib
    import binarylm.sscf_unified as _su
    if '#include <array>' not in _su._CORPUS_MEMORY_CXX:
        _su._CORPUS_MEMORY_CXX = _su._CORPUS_MEMORY_CXX.replace(
            '#include <vector>', '#include <vector>\n#include <array>', 1)
    q = np.ascontiguousarray(rows, dtype=np.uint8); N, T = q.shape
    cm_old = CausalCorpusMemory(mask_path, orders=LEGACY_ORDERS, alphas=(1.0,2.0), word_K=16,
        word_betas=(), word_bigram_betas=(0.02,), exclude_span=(CAL_LO,CAL_HI),
        holdout_bytes=HOLDOUT, cache_dir=None)
    old_ctx,_ = cm_old.scan_ctx_matrix(q, LEGACY_ORDERS, np.ascontiguousarray(np.array([[1.0]*7,[2.0]*7])), use_cache=False)
    old_wb,_ = cm_old.scan_word_bigram(q, use_cache=False)
    cm_char = CausalCorpusMemory(mask_path, orders=CHAR_ORDERS, alphas=tuple(), word_K=16, word_betas=(),
        exclude_span=(CAL_LO,CAL_HI), holdout_bytes=HOLDOUT, cache_dir=None)
    amat=np.ascontiguousarray(np.array([CHAR_ALPHAS]*len(CHAR_ORDERS),dtype=np.float64).T)
    new_ctx,_=cm_char.scan_ctx_matrix(q, CHAR_ORDERS, amat, use_cache=False)
    kind,lib=_get_corpus_memory_lib();
    if kind!='c': raise RuntimeError('compiled corpus scanner unavailable')
    wbits=np.zeros((4,N,T,8),dtype=np.float32); wmeta=np.zeros((N,T),dtype=np.int32)
    pars=np.array(WORD4_PARAMS,dtype=np.float64)
    rc=lib.sscf_corpus_wordngram_scan(mask_path.encode(),ctypes.c_longlong(CAL_LO),ctypes.c_longlong(CAL_HI),
        ctypes.c_longlong(HOLDOUT),int(N),int(T),ctypes.c_void_p(q.ctypes.data),16,4,
        ctypes.c_void_p(pars.ctypes.data),ctypes.c_void_p(wbits.ctypes.data),ctypes.c_void_p(wmeta.ctypes.data))
    if rc!=0: raise RuntimeError(f'word ngram scan failed rc={rc}')
    return np.ascontiguousarray(np.concatenate([old_ctx,old_wb,new_ctx,wbits],axis=0),dtype=np.float32)

def compute_adaptive10(rows, raw_path):
    from binarylm.sscf_unified import CausalCorpusMemory
    q=np.ascontiguousarray(rows,dtype=np.uint8); parts=[]
    for orders,alphas in ADAPT_CONFIGS:
        cm=CausalCorpusMemory(raw_path, adaptive_orders=orders, adaptive_alphas=alphas,
            exclude_span=(CAL_LO,CAL_HI), holdout_bytes=HOLDOUT, cache_dir=None)
        b,_=cm.scan_adaptive(q,use_cache=False); parts.append(np.ascontiguousarray(b,dtype=np.float32))
    return np.ascontiguousarray(np.concatenate(parts,axis=0),dtype=np.float32)

def row_scores(feats, rows, ch=3):
    import torch, torch.nn.functional as F
    bits=torch.from_numpy(np.unpackbits(rows[:,1:].reshape(-1)).reshape(-1,8).astype(np.float32))
    logits=torch.from_numpy(np.ascontiguousarray(feats[:,1:,ch,:]).astype(np.float32)).reshape(-1,8)
    nll=F.binary_cross_entropy_with_logits(logits,bits,reduction='none').sum(-1)/np.log(2.0)
    return nll.reshape(rows.shape[0],-1).mean(dim=1).numpy()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',required=True); ap.add_argument('--mask',required=True)
    ap.add_argument('--out-dir',required=True); ap.add_argument('--rows',type=int,default=2048)
    ap.add_argument('--seed',type=int,default=20261226); ap.add_argument('--hard-frac',type=float,default=1.0)
    ap.add_argument('--exclude-pool-bytes',default='')
    a=ap.parse_args()
    raw=np.memmap(a.raw,mode='r',dtype=np.uint8); mask=np.memmap(a.mask,mode='r',dtype=np.uint8)
    # Sample rows ONLY from spans already zeroed in maskedpool.raw (original
    # train-only pool query spans), so the corpus scanner cannot self-match the
    # query row itself.  Exclude rows already present in an existing pool.
    existing=set()
    if a.exclude_pool_bytes:
        eb=np.load(a.exclude_pool_bytes)
        for i in range(eb.shape[0]):
            existing.add(bytes(np.asarray(eb[i]).tobytes()))
        print('EXCLUDE_EXISTING',len(existing),flush=True)
    z=(np.asarray(mask)==0).astype(np.int8)
    d=np.diff(np.concatenate(([0],z,[0])))
    starts=np.where(d==1)[0]; ends=np.where(d==-1)[0]
    lens=ends-starts
    candidates=[(int(s),int(e)) for s,e,l in zip(starts,ends,lens) if l>=SEQ]
    rng=np.random.default_rng(a.seed); rng.shuffle(candidates)
    rows=[]; tried=0; t0=time.time()
    for s0,e0 in candidates:
        tried+=1
        maxoff=e0-s0-SEQ
        s=s0 if maxoff<=0 else s0+int(rng.integers(0,maxoff+1))
        if s < CAL_HI and s+SEQ > CAL_LO: continue
        if e0 > len(raw)-HOLDOUT+SEQ: continue
        seg_raw=np.asarray(raw[s:s+SEQ]).copy()
        if seg_raw.min()==0: continue
        key=bytes(seg_raw.tobytes())
        if key in existing: continue
        existing.add(key); rows.append(seg_raw)
        if len(rows)%256==0: print('SAMPLE',len(rows),'tried',tried,'sec',round(time.time()-t0,1),flush=True)
        if len(rows)>=a.rows: break
    if len(rows)<a.rows: raise RuntimeError(f'only {len(rows)} zero-run rows found')
    rows=np.ascontiguousarray(np.stack(rows))
    print('ROWS_READY',rows.shape,'tried',tried,'sec',round(time.time()-t0,1),flush=True)
    t1=time.time(); static=compute_static10(rows,a.raw,a.mask); print('STATIC_DONE',static.shape,'sec',round(time.time()-t1,1),flush=True)
    t1=time.time(); adaptive=compute_adaptive10(rows,a.raw); print('ADAPT_DONE',adaptive.shape,'sec',round(time.time()-t1,1),flush=True)
    f20=np.ascontiguousarray(np.concatenate([static,adaptive],axis=0).transpose(1,2,0,3),dtype=np.float32)
    from binarylm.bitfirst_unified import scan_corpus_local_mix, scan_online_mixer
    t1=time.time(); lm,_=scan_corpus_local_mix(a.mask,rows,alphas=LOCAL_ALPHAS,wlocals=LOCAL_WLOCALS,
        exclude_span=(CAL_LO,CAL_HI),holdout_bytes=HOLDOUT)
    lm12=np.ascontiguousarray(lm.transpose(1,2,0,3),dtype=np.float32)
    print('LOCALMIX_DONE',lm12.shape,'sec',round(time.time()-t1,1),flush=True)
    base=np.ascontiguousarray(np.concatenate([f20,lm12],axis=2),dtype=np.float32)
    t1=time.time(); om,_=scan_online_mixer(rows,base,MIX_CONFIGS,base_mask=BASE_MASK,uniform_base_init=True)
    om8=np.ascontiguousarray(om.transpose(1,2,0,3),dtype=np.float32)
    print('ONLINEMIX_DONE',om8.shape,'sec',round(time.time()-t1,1),flush=True)
    feats=np.ascontiguousarray(np.concatenate([f20,lm12,om8],axis=2),dtype=np.float32)
    sc=row_scores(feats,rows,3)
    if a.hard_frac<1.0:
        thr=float(np.quantile(sc,1.0-a.hard_frac)); m=sc>=thr; rows=np.ascontiguousarray(rows[m]); feats=np.ascontiguousarray(feats[m])
    print('SELECTED',rows.shape,feats.shape,'score_mean',float(sc.mean()),flush=True)
    od=Path(a.out_dir); od.mkdir(parents=True,exist_ok=True)
    np.save(od/'pool_bytes.npy',rows)
    np.save(od/'pool_feats_f16.npy',feats.astype(np.float16))
    names=CHANNEL_NAMES+LOCAL_NAMES+MIX_NAMES
    np.save(od/'channel_names.npy',np.array(names))
    print('EXTRA_POOL_DONE',rows.shape,feats.shape,'bytes',int(rows.nbytes),'feats_bytes',int(feats.astype(np.float16).nbytes),flush=True)

if __name__=='__main__': main()
