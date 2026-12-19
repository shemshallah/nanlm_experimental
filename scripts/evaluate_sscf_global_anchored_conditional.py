"""Canonical saved-logit evaluator for global-anchored conditional regret."""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from scripts.evaluate_sscf_online_residual_arbitration import (
    CAL_PREFIXES, PANELS, CLEAN_PANELS, NOISE_PANELS, EXACT_EXPECTED,
    load_logits_and_segments, evaluate_exact_stage,
)
from binarylm.online_residual_expert_arbitration import (
    build_expert_predictions, arbitrate_online_experts,
)
from binarylm.online_global_anchored_conditional import (
    arbitrate_global_anchored_conditional,
)

WIDTHS = (4,  2, 1)
PRIOR = [0.04, 0.005, 0.95, 0.005]
GLOBAL_ETA = 16.0
FLOOR = 0.01


def build(segments, logits, masks, name, control="none", seed=0):
    return build_expert_predictions(
        np.asarray(segments[name], dtype=np.uint8).reshape(-1),
        logits[name], masks[name], widths=WIDTHS, strength=0.2,
        count_scale=64.0, max_correction=0.15, control=control, seed=seed,
    )


def run(built, cfg):
    return arbitrate_global_anchored_conditional(
        built, eta_global=GLOBAL_ETA, eta_conditional=cfg["eta_conditional"],
        incumbent_floor=FLOOR, loss_clip=1.0, shrinkage=cfg["shrinkage"],
        max_l1=cfg["max_l1"], max_logit=cfg["max_logit"],
        bandwidth=cfg["bandwidth"], initial_weights=PRIOR,
        conditional_enabled=cfg.get("conditional_enabled", True),
    )


def panel_mean(rows, key="candidate_bpb"):
    return {p: float(np.mean([rows[f"{p}__{j}"][key] for j in (0, 1)]))
            for p in PANELS}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m2-data", type=Path, required=True)
    ap.add_argument("--wiki-train", type=Path, required=True)
    ap.add_argument("--wiki-valid", type=Path, required=True)
    ap.add_argument("--dev-file", type=Path, required=True)
    ap.add_argument("--base-checkpoint", type=Path, required=True)
    ap.add_argument("--sscf-checkpoint", type=Path, required=True)
    ap.add_argument("--logits-npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--control-seeds", default="11,23,37,53")
    args = ap.parse_args()
    started = time.time()
    seeds = [int(x) for x in args.control_seeds.split(",")]
    required = CAL_PREFIXES + [f"{p}__{j}" for p in PANELS for j in (0, 1)]
    segments, masks, logits, source, device, gpu, load_s = load_logits_and_segments(args, required)
    _, exact_means, exact_error, exact_controls = evaluate_exact_stage(
        segments, logits, masks, seeds)
    max_error = max(abs(a-b) for p in PANELS for a,b in zip(
        (exact_means[p]["incumbent_bpb"], exact_means[p]["exact_online_bpb"],
         exact_means[p]["exact_delta_bpb"], exact_means[p]["sign_control_bpb"],
         exact_means[p]["mismatch_control_bpb"]), EXACT_EXPECTED[p]))
    exact_gate = bool(max_error <= 1e-4 and exact_controls)
    if not exact_gate:
        report = {"status":"EXACT_REFERENCE_GATE_FAILED","max_abs_error":max_error,
                  "controls_pass":exact_controls,"arbitration_evaluated":False}
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report,indent=2),flush=True)
        return 1

    # Prebuild each stream once; the calibration grid changes only arbitration.
    cal = {n: build(segments,logits,masks,n) for n in CAL_PREFIXES}
    eval_built = {f"{p}__{j}": build(segments,logits,masks,f"{p}__{j}")
                  for p in PANELS for j in (0,1)}
    grid = []
    for eta, shrink, radius, logit_cap in itertools.product(
            (0.0, 0.5, 2.0, 8.0, 32.0),
            (32.0, 128.0, 512.0, 2048.0),
            (0.01, 0.025, 0.05, 0.10),
            (0.25, 0.5, 1.0)):
        cfg = {"eta_conditional":eta,"shrinkage":shrink,"max_l1":radius,
               "max_logit":logit_cap,"bandwidth":(0.25,0.03)}
        score = float(np.mean([run(cal[n],cfg)["candidate_bpb"] for n in CAL_PREFIXES]))
        grid.append((score,cfg))
    _, selected = min(grid,key=lambda x:(x[0],x[1]["eta_conditional"],
                                          x[1]["shrinkage"],x[1]["max_l1"],x[1]["max_logit"]))

    frozen, candidate, controls = {}, {}, {"sign":{},"mismatch":{}}
    for name,b in eval_built.items():
        frozen[name] = arbitrate_online_experts(
            b,eta=GLOBAL_ETA,incumbent_floor=FLOOR,initial_weights=PRIOR,
            loss_clip=1.0,record_trajectory=False,detailed=False)
        candidate[name] = run(b,selected)
        for kind in ("sign","mismatch"):
            vals=[]
            for seed in seeds:
                cb=build(segments,logits,masks,name,control=kind,seed=seed)
                vals.append(run(cb,selected)["candidate_bpb"])
            controls[kind][name]=float(np.mean(vals))

    frozen_means=panel_mean(frozen)
    cand_means=panel_mean(candidate)
    inc_means=panel_mean(candidate,"incumbent_bpb")
    control_means={kind:panel_mean(rows) for kind,rows in controls.items()}
    panel={}
    for p in PANELS:
        panel[p]={"candidate_bpb":cand_means[p],"frozen_global_bpb":frozen_means[p],
                  "incumbent_bpb":inc_means[p],"delta_bpb":cand_means[p]-inc_means[p],
                  "vs_frozen_bpb":cand_means[p]-frozen_means[p],
                  "sign_control_bpb":control_means["sign"][p],
                  "mismatch_control_bpb":control_means["mismatch"][p],
                  "beats_both_controls":cand_means[p]<control_means["sign"][p]
                                      and cand_means[p]<control_means["mismatch"][p]}
    clean_frozen=all(panel[p]["candidate_bpb"]<panel[p]["frozen_global_bpb"] for p in CLEAN_PANELS)
    clean_exact=all(panel[p]["candidate_bpb"]<exact_means[p]["exact_online_bpb"] for p in CLEAN_PANELS)
    noise=all(panel[p]["delta_bpb"]<=0 for p in NOISE_PANELS)
    control_pass=all(panel[p]["beats_both_controls"] for p in PANELS)
    report={"status":"GLOBAL_ANCHORED_CONDITIONAL_REGRET_EVALUATION",
            "exact_recovery_gate":exact_gate,"exact_recovery_max_abs_error":max_error,
            "exact_controls_pass":exact_controls,"logits_source":source,"device":device,
            "gpu_name":gpu,"load_seconds":load_s,"calibration_segments":CAL_PREFIXES,
            "frozen_global_config":{"eta":GLOBAL_ETA,"floor":FLOOR,"prior":PRIOR,"clip":1.0},
            "selected":selected,"calibration_grid_size":len(grid),
            "panel_means":panel,"beats_frozen_both_clean":clean_frozen,
            "beats_exact_both_clean":clean_exact,"noise_non_regression":noise,
            "controls_pass":control_pass,
            "research_gate":bool(clean_frozen and clean_exact and noise and control_pass),
            "segment_results":candidate,"frozen_segments":frozen,
            "control_segments":controls,"elapsed_seconds":time.time()-started,
            "warning":"Research only; require independent replication before promotion."}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"status":report["status"],"selected":selected,
                      "research_gate":report["research_gate"],"panel_means":panel,
                      "out":str(args.out)},indent=2),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
