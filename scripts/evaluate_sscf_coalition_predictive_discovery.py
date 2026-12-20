"""Run the saved-logit coalition predictive-discovery campaign."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
from scripts.evaluate_sscf_online_residual_arbitration import (
    CAL_PREFIXES, PANELS, evaluate_exact_stage, load_logits_and_segments)
from binarylm.online_residual_expert_arbitration import build_expert_predictions
from binarylm.coalition_predictive_discovery import coalition_discovery

WIDTHS=(4,2,1)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for flag in ("m2-data","wiki-train","wiki-valid","dev-file","base-checkpoint","sscf-checkpoint","out"):
        ap.add_argument("--"+flag,type=Path,required=True)
    ap.add_argument("--logits-npz",type=Path,required=True)
    ap.add_argument("--window-events",type=int,default=4096)
    args=ap.parse_args(); started=time.time()
    required=CAL_PREFIXES+[f"{p}__{j}" for p in PANELS for j in (0,1)]
    segments,masks,logits,source,device,gpu,load_s=load_logits_and_segments(args,required)
    _,exact_means,exact_error,exact_controls=evaluate_exact_stage(segments,logits,masks,[11,23,37,53])
    if exact_error>1e-4 or not exact_controls:
        report={"status":"EXACT_REFERENCE_GATE_FAILED","max_abs_error":exact_error,"controls_pass":exact_controls}
        args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(report,indent=2)+"\\n")
        print(json.dumps(report,indent=2),flush=True); return 1
    results={}
    names=CAL_PREFIXES+[f"{p}__{j}" for p in PANELS for j in (0,1)]
    for name in names:
        built=build_expert_predictions(np.asarray(segments[name],dtype=np.uint8).reshape(-1),
            logits[name],masks[name],widths=WIDTHS,strength=.2,count_scale=64.,max_correction=.15)
        results[name]=coalition_discovery(built,window_events=args.window_events)
    report={"status":"COALITION_PREDICTIVE_DISCOVERY_COMPLETE",
      "format":"nan-coalition-predictive-discovery-campaign-v2",
      "exact_reference_gate":True,"exact_recovery_max_abs_error":exact_error,
      "exact_controls_pass":exact_controls,"logits_source":source,"device":device,
      "gpu_name":gpu,"load_seconds":load_s,"calibration_prefixes":CAL_PREFIXES,
      "panels":list(PANELS),"widths":list(WIDTHS),"results":results,
      "elapsed_seconds":time.time()-started,
      "warning":"Coalition outcomes are descriptive hindsight diagnostics, not predictive evidence. Any learned predictor requires train-only fitting and untouched temporal evaluation."}
    args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(report,indent=2)+"\\n")
    compact={"status":report["status"],"exact_reference_gate":True,"max_abs_error":exact_error,
             "elapsed_seconds":report["elapsed_seconds"],"out":str(args.out),"summary":{}}
    for name,r in results.items():
        compact["summary"][name]={"full_gain":r["full_coalition_gain_bpb_on_masked"],
          "singleton_sum":r["full_coalition_additive_singleton_gain_bpb"],
          "interaction":r["full_coalition_nonadditive_interaction_bpb"],
          "pair_interactions":r["pair_interaction_gain_bpb_on_masked"],
          "synergy_ac1":r["full_synergy_lag1_autocorrelation"],\n          "shuffle_null":r["full_synergy_shuffle_null"],\n          "window_summary":r["window_summary"],\n          "mobius":r["mobius_interaction_gain_bpb_on_masked"]}
    print(json.dumps(compact,indent=2),flush=True); return 0

if __name__=="__main__": raise SystemExit(main())
