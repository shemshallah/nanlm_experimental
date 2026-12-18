"""Matched, segment-isolated evaluation for SSCF research sidecars.

Example:
  python binarylm/sscf_candidate_eval.py --candidate pema --checkpoint binarylm/sscf_unified.pt \
    --base-ckpt /path/bytectx50m_v3c.pt --m2-data /path/m2_data.npz \
    --wiki-train /path/wiki.train.raw --wiki-valid /path/wiki.valid.raw --dev-file /path/dev.txt

Each segment gets a fresh sidecar state. The canonical baseline is recomputed on the
same arrays and same model weights. No candidate trains on another panel.
"""
from __future__ import annotations
import argparse, importlib, json, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from sscf_unified import SSCFUnifiedSystem, build_standard_segments, bpb

CANDIDATES={
 "pema":("sscf_unified_pema","SSCFUnifiedPEMA"),
 "ets":("sscr_unified_ets","SSCFUnifiedETS"),
 "geometry":("sscf_unified_geometry","SSCFUnifiedGeometry"),
 "recursive":("sscf_unified_recursive","SSCFUnifiedRecursive"),
 "conditional":("sscf_unified_conditional","SSCFUnifiedConditional"),
 "symbiotic":("sscf_unified_symbiotic","SSCFUnifiedSymbiotic"),
}
PANELS=("wiki_valid_clean","wiki_valid_noise","dev_clean","dev_noise")

def reset_candidate(obj):
    for name in ("reset_pema","reset_ets","reset_geometry","reset_recursive","reset_conditional","reset_symbiotic"):
        fn=getattr(obj,name,None)
        if fn: fn(); return

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--candidate",choices=tuple(CANDIDATES),required=True)
    ap.add_argument("--checkpoint",required=True); ap.add_argument("--base-ckpt",required=True)
    ap.add_argument("--m2-data",required=True); ap.add_argument("--wiki-train",required=True)
    ap.add_argument("--wiki-valid",required=True); ap.add_argument("--dev-file",required=True)
    ap.add_argument("--device",default="auto"); ap.add_argument("--out",default=None)
    ap.add_argument("--no-wiki-expert",action="store_true")
    args=ap.parse_args()
    mod,cls=CANDIDATES[args.candidate]
    Candidate=getattr(importlib.import_module(mod),cls)
    system=Candidate(args.checkpoint,base_checkpoint=args.base_ckpt,device=args.device,verbose=True)
    raw=build_standard_segments(args.wiki_train,args.wiki_valid,args.dev_file)
    bundle=np.load(args.m2_data)
    prefixes=[f"{p}__{j}" for p in PANELS for j in (0,1)]
    report={"candidate":args.candidate,"version":system.VERSION,"panels":{},"segments":{}}
    for pref in prefixes:
        if pref+"__y" not in bundle: raise KeyError("Missing feature bundle key "+pref+"__y")
        X=np.asarray(bundle[pref+"__X"],np.float32)
        rawn=np.asarray(bundle[pref+"__rawn"],np.float32)
        y=np.asarray(bundle[pref+"__y"],np.float32)
        zb=np.asarray(bundle[pref+"__zbase"],np.float32)
        ex=np.asarray(bundle[pref+"__ex"],np.float32) if pref+"__ex" in bundle else None
        rss=np.asarray(bundle[pref+"__rss"],np.float32) if pref+"__rss" in bundle else None
        seg=raw[pref]
        wiki_bits=None if args.no_wiki_expert else system.wiki_bit_logits_from_segment(seg)
        kwargs=dict(rawn=rawn,ex=ex,rss=rss,wiki_bits=wiki_bits,use_wiki_expert=not args.no_wiki_expert)
        # Canonical baseline and candidate see identical data; candidate state is reset per segment.
        base_logits=SSCFUnifiedSystem.predict_bits(system,X,y,zb,**kwargs)
        reset_candidate(system)
        cand_logits=system.predict_bits(X,y,zb,**kwargs)
        b0=bpb(base_logits,y); b1=bpb(cand_logits,y)
        report["segments"][pref]={"baseline_bpb":b0,"candidate_bpb":b1,"delta_bpb":b1-b0}
        if args.candidate == "symbiotic":
            report["segments"][pref]["controller_diagnostics"] = getattr(system,"last_diagnostics",{})
        deltas=report["panels"].setdefault(pref.rsplit("__",1)[0],{"baseline":[],"candidate":[]})
        deltas["baseline"].append(b0); deltas["candidate"].append(b1)
    for name,v in report["panels"].items():
        v["baseline_mean"]=float(np.mean(v["baseline"]))
        v["candidate_mean"]=float(np.mean(v["candidate"]))
        v["delta_mean"]=v["candidate_mean"]-v["baseline_mean"]
        del v["baseline"]; del v["candidate"]
    report["wiki_clean_below_1_10"]=report["panels"]["wiki_valid_clean"]["candidate_mean"]<1.10
    report["all_panel_non_regression"]=all(
      report["panels"][p]["delta_mean"]<=0.0 for p in PANELS
    )
    report["gate"]="PROMOTION_CANDIDATE" if (
      report["wiki_clean_below_1_10"] and report["all_panel_non_regression"]
    ) else "REVIEW"
    payload=json.dumps(report,indent=2)
    print(payload)
    if args.out: Path(args.out).write_text(payload+"\n")

if __name__=="__main__": main()
