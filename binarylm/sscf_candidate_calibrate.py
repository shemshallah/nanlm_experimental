"""Train-only hyperparameter calibration for disposable SSCF sidecars.

Searches only the four train_calib segments. It never reads Wiki-valid or Dev labels.
The resulting JSON can be supplied as constructor kwargs to the selected candidate.
"""
from __future__ import annotations
import argparse, importlib, itertools, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from sscf_unified import CAL_OFFSET,bpb

SPECS={
 "pema":("sscf_unified_pema","SSCFUnifiedPEMA",{
   "capacity":[96,192],"write_surprise":[0.55,0.9],"temperature":[0.12,0.24],"gain":[0.05,0.15,0.3]}),
 "ets":("sscr_unified_ets","SSCFUnifiedETS",{
   "min_duration":[8,32],"hazard_gain":[0.8,1.5],"surprise_gain":[0.5,1.0],"drift_gain":[0.3,0.8],"adapt_lr":[0.003,0.008]}),
 "geometry":("sscf_unified_geometry","SSCFUnifiedGeometry",{
   "lr":[0.001,0.004,0.01],"max_delta":[0.2,0.4,0.6]}),
 "recursive":("sscf_unified_recursive","SSCFUnifiedRecursive",{
   "iterations":[1,2,4],"feedback":[0.15,0.35,0.55],"clip":[0.2,0.35],"adaptive_stop":[False,True],"stop_tol":[0.001,0.01]}),
 "conditional":("sscf_unified_conditional","SSCFUnifiedConditional",{
   "lr":[0.005,0.015,0.03],"prior_temp":[0.2,0.35,0.6],"max_logit_shift":[0.5,1.0,1.5]}),
 "symbiotic":("sscf_unified_symbiotic","SSCFUnifiedSymbiotic",{
   "memory_capacity":[128,192],"memory_temperature":[0.16,0.24],
   "memory_gain":[0.05,0.10],"linear_gain":[0.04,0.08],
   "hazard_gain":[0.7,1.2],"learning_rate":[0.001,0.003]}),
}
def reset(obj):
 for n in ("reset_pema","reset_ets","reset_geometry","reset_recursive","reset_conditional","reset_symbiotic"):
  fn=getattr(obj,n,None)
  if fn: fn(); return
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--candidate",choices=tuple(SPECS),required=True)
 ap.add_argument("--checkpoint",required=True); ap.add_argument("--base-ckpt",required=True)
 ap.add_argument("--m2-data",required=True); ap.add_argument("--wiki-train",required=True)
 ap.add_argument("--device",default="auto"); ap.add_argument("--out",required=True)
 a=ap.parse_args()
 mod,cls,grid=SPECS[a.candidate]; Candidate=getattr(importlib.import_module(mod),cls)
 sysm=Candidate(a.checkpoint,base_checkpoint=a.base_ckpt,device=a.device,verbose=True)
 # Read only exact train-calibration slices. Validation/dev files are not opened.
 mm=np.memmap(a.wiki_train,mode="r",dtype=np.uint8)
 b0=CAL_OFFSET//8
 train_calib=[np.asarray(mm[b0+j*2048:b0+(j+1)*2048]).copy() for j in range(4)]
 Z=np.load(a.m2_data)
 keys=list(grid); configs=[dict(zip(keys,v)) for v in itertools.product(*(grid[k] for k in keys))]
 # Preload train-only feature segments and causal wiki logits once.
 data=[]
 for j in range(4):
  pref=f"train_calib__{j}"
  seg=train_calib[j]
  data.append((np.asarray(Z[pref+"__X"],np.float32),np.asarray(Z[pref+"__rawn"],np.float32),
    np.asarray(Z[pref+"__y"],np.float32),np.asarray(Z[pref+"__zbase"],np.float32),
    np.asarray(Z[pref+"__ex"],np.float32) if pref+"__ex" in Z else None,
    np.asarray(Z[pref+"__rss"],np.float32) if pref+"__rss" in Z else None,
    sysm.wiki_bit_logits_from_segment(seg)))
 results=[]
 for cfg in configs:
  for k,v in cfg.items(): setattr(sysm,k,v)
  scores=[]
  for X,rawn,y,zb,ex,rss,wb in data:
   reset(sysm)
   pred=sysm.predict_bits(X,y,zb,rawn=rawn,ex=ex,rss=rss,wiki_bits=wb,use_wiki_expert=True)
   scores.append(bpb(pred,y))
  results.append({"config":cfg,"train_calib_mean_bpb":float(np.mean(scores)),
                  "train_calib_segments_bpb":[float(x) for x in scores]})
 results.sort(key=lambda x:x["train_calib_mean_bpb"])
 report={"candidate":a.candidate,"selection_data":"train_calib__0..3 only",
         "validation_or_dev_files_opened":False,"tested_configs":len(results),
         "best":results[0],"top5":results[:5]}
 Path(a.out).write_text(json.dumps(report,indent=2)+"\n")
 print(json.dumps(report,indent=2))
if __name__=="__main__": main()
