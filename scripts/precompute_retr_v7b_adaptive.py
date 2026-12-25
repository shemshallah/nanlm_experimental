#!/usr/bin/env python3
"""Expand v7 adaptive PPM features with additional smoothing scales and a short-order adaptive model."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

V7 = "/home/ubuntu/data/retr_pool_v7_clean_shards"
OUT = "/home/ubuntu/data/retr_pool_v7b_clean_shards"
CAL7 = "/home/ubuntu/work/retr_calib_v7.npz"
CAL7B = "/home/ubuntu/work/retr_calib_v7b.npz"
CONFIGS = [
    ((1,2,3,4,5,6,8,10,12,16,24,32), (-2.0,-3.0,-6.0,-12.0),
     ["adaptive_stream_alpha-2","adaptive_stream_alpha-3","adaptive_stream_alpha-6","adaptive_stream_alpha-12"]),
    ((1,2,3,4,6,8,12,16), (-2.0,-4.0,-8.0),
     ["adaptive_short_alpha-2","adaptive_short_alpha-4","adaptive_short_alpha-8"]),
]

def scanners():
    from binarylm.sscf_unified import CausalCorpusMemory
    out=[]
    for orders,alphas,_ in CONFIGS:
        out.append(CausalCorpusMemory("/home/ubuntu/data/v3data/wiki.train.raw",
            adaptive_orders=orders, adaptive_alphas=alphas,
            exclude_span=(17_500_000,17_508_192), holdout_bytes=2_000_000, cache_dir=None))
    return out

def build_calib(out_path: Path):
    z=np.load(CAL7); segs=np.asarray(z["bytes"],dtype=np.uint8).reshape(4,2048)
    old=np.asarray(z["feats"],dtype=np.float32)
    names=[str(x) for x in z["channel_names"].tolist()]
    flat=np.ascontiguousarray(segs.reshape(1,-1)); t0=time.time()
    new=[]; new_names=[]
    for cm,(orders,alphas,nm) in zip(scanners(),CONFIGS):
        b,_=cm.scan_adaptive(flat,use_cache=False)  # [C,1,8192,8]
        new.append(b.reshape(len(alphas),4,2048,8).transpose(1,2,0,3)); new_names+=nm
    feats=np.ascontiguousarray(np.concatenate([old]+new,axis=2),dtype=np.float32)
    np.savez(out_path,bytes=segs,feats=feats,channel_names=np.array(names+new_names))
    print("CALIB_V7B_SAVED",json.dumps({"path":str(out_path),"shape":list(feats.shape),"sec":round(time.time()-t0,1)}),flush=True)

def build_shard(index:int,out_dir:Path,v7_dir:Path):
    out_path=out_dir/f"shard_{index:02d}.npz"
    if out_path.exists():
        z=np.load(out_path)
        if z["feats"].shape[2]==20:
            print("SKIP",index,flush=True); return
    z=np.load(v7_dir/f"shard_{index:02d}.npz")
    rows=np.ascontiguousarray(np.asarray(z["bytes"],dtype=np.uint8))
    old=np.asarray(z["feats"],dtype=np.float32)
    names=[str(x) for x in z["channel_names"].tolist()]
    t0=time.time(); new=[]; new_names=[]
    for cm,(orders,alphas,nm) in zip(scanners(),CONFIGS):
        b,_=cm.scan_adaptive(rows,use_cache=False)
        new.append(np.ascontiguousarray(b.transpose(1,2,0,3),dtype=np.float32)); new_names+=nm
    feats=np.ascontiguousarray(np.concatenate([old]+new,axis=2),dtype=np.float32)
    tmp=out_path.with_name(out_path.name+".tmp.npz")
    np.savez(tmp,bytes=rows,feats=feats,channel_names=np.array(names+new_names))
    tmp.replace(out_path)
    print("SHARD_V7B_SAVED",index,"shape",feats.shape,"sec",round(time.time()-t0,1),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--v7-dir",default=V7); ap.add_argument("--out-dir",default=OUT)
    ap.add_argument("--calib",action="store_true"); ap.add_argument("--calib-out",default=CAL7B)
    ap.add_argument("--shard",type=int,default=-1); a=ap.parse_args()
    od=Path(a.out_dir); od.mkdir(parents=True,exist_ok=True)
    if a.calib: build_calib(Path(a.calib_out))
    if a.shard>=0: build_shard(int(a.shard),od,Path(a.v7_dir))

if __name__=="__main__":
    main()
