"""Canonical four-panel evaluation of context-conditioned residual arbitration.

Reuses the existing evaluator's data/logit loader and unchanged exact recovery
gate. All selection occurs only on train_calib__0..3. Evaluation and controls
are segment-local; all bits are scored uncapped.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from scripts.evaluate_sscf_online_residual_arbitration import (
    CAL_PREFIXES, PANELS, CLEAN_PANELS, NOISE_PANELS,
    load_logits_and_segments, evaluate_exact_stage,
)
from binarylm.online_residual_expert_arbitration import (
    build_expert_predictions, arbitrate_online_experts,
)
from binarylm.online_context_conditioned_arbitration import arbitrate_context_conditioned

WIDTHS = (4, 2, 1)
NAMES = ["incumbent", "w4", "w2", "w1"]
PRIOR = [0.04, 0.005, 0.95, 0.005]


def run_built(built, cfg, *, trajectory=False):
    return arbitrate_context_conditioned(
        built, eta_global=cfg["eta_global"], eta_local=cfg["eta_local"],
        incumbent_floor=cfg["incumbent_floor"], loss_clip=1.0,
        shrinkage=cfg["shrinkage"],
        disagreement_scale=cfg["disagreement_scale"],
        disagreement_rate=cfg["disagreement_rate"],
        local_enabled=cfg["local_enabled"], initial_weights=PRIOR,
        record_trajectory=trajectory, trajectory_stride=256,
    )


def run_one(raw, logits, mask, *, control, seed, cfg, trajectory=False):
    built = build_expert_predictions(
        raw, logits, mask, widths=WIDTHS, strength=0.2,
        count_scale=64.0, max_correction=0.15,
        control=control, seed=seed,
    )
    return run_built(built, cfg, trajectory=trajectory)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m2-data", type=Path, required=True)
    ap.add_argument("--wiki-train", type=Path, required=True)
    ap.add_argument("--wiki-valid", type=Path, required=True)
    ap.add_argument("--dev-file", type=Path, required=True)
    ap.add_argument("--base-checkpoint", type=Path, required=True)
    ap.add_argument("--sscf-checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--logits-npz", type=Path, default=None)
    ap.add_argument("--control-seeds", default="11,23,37,53")
    ap.add_argument("--eta-global-grid", default="1,4,16")
    ap.add_argument("--eta-local-grid", default="1,4,16")
    ap.add_argument("--shrinkage-grid", default="16,64,256")
    ap.add_argument("--disagreement-scale-grid", default="0.0025,0.01,0.04")
    ap.add_argument("--incumbent-floor", type=float, default=0.01)
    args = ap.parse_args()

    started = time.time()
    seeds = [int(x) for x in args.control_seeds.split(",")]
    required = CAL_PREFIXES + [f"{p}__{j}" for p in PANELS for j in (0, 1)]
    segments, masks, logits, source, device, gpu, load_s = load_logits_and_segments(args, required)
    exact_segments, exact_means, exact_error, exact_controls = evaluate_exact_stage(
        segments, logits, masks, seeds
    )
    # Use the same hard exact-recovery gate as the parent evaluator.
    from scripts.evaluate_sscf_online_residual_arbitration import EXACT_EXPECTED
    max_error = max(
        abs(actual-expected)
        for p in PANELS
        for actual, expected in zip(
            (exact_means[p]["incumbent_bpb"], exact_means[p]["exact_online_bpb"],
             exact_means[p]["exact_delta_bpb"], exact_means[p]["sign_control_bpb"],
             exact_means[p]["mismatch_control_bpb"]), EXACT_EXPECTED[p]
        )
    )
    exact_gate = bool(max_error <= 1e-4 and exact_controls)
    if not exact_gate:
        report = {"status":"EXACT_REFERENCE_GATE_FAILED", "max_abs_error":max_error,
                  "controls_pass":exact_controls, "arbitration_evaluated":False}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps(report, indent=2), flush=True)
        return 1

    eg = [float(x) for x in args.eta_global_grid.split(",")]
    el = [float(x) for x in args.eta_local_grid.split(",")]
    sg = [float(x) for x in args.shrinkage_grid.split(",")]
    dg = [float(x) for x in args.disagreement_scale_grid.split(",")]
    # E: full; B: global-only; C: local without shrinkage; D: shrinkage
    # without disagreement rate modulation. The full grid is selected only
    # using the four train-only calibration segments.
    variants = {
        "B_global_only": dict(local_enabled=False, disagreement_rate=False),
        "C_local_no_shrinkage": dict(local_enabled=True, disagreement_rate=True),
        "D_shrinkage_no_disagreement_rate": dict(local_enabled=True, disagreement_rate=False),
        "E_full": dict(local_enabled=True, disagreement_rate=True),
    }
    # Frozen passing global Hedge baseline, evaluated on the same segments.
    frozen_cfg = {"eta": 16.0, "incumbent_floor": 0.01}
    frozen_baseline = {}
    for p in PANELS:
        for j in (0, 1):
            name = f"{p}__{j}"
            built = build_expert_predictions(
                np.asarray(segments[name], dtype=np.uint8).reshape(-1),
                logits[name], masks[name], widths=WIDTHS, strength=0.2,
                count_scale=64.0, max_correction=0.15,
            )
            frozen_baseline[name] = arbitrate_online_experts(
                built, eta=frozen_cfg["eta"],
                incumbent_floor=frozen_cfg["incumbent_floor"],
                initial_weights=PRIOR, loss_clip=1.0,
                record_trajectory=False, detailed=False,
            )
    frozen_panel_means = {
        p: float(np.mean([frozen_baseline[f"{p}__{j}"]["candidate_bpb"] for j in (0, 1)]))
        for p in PANELS
    }
    # Specialist predictions are fixed per segment; reuse them across the
    # train-only arbitration grid so only configuration selection is varied.
    cal_built = {}
    for n in CAL_PREFIXES:
        raw = np.asarray(segments[n], dtype=np.uint8).reshape(-1)
        cal_built[n] = build_expert_predictions(
            raw, logits[n], masks[n], widths=WIDTHS, strength=0.2,
            count_scale=64.0, max_correction=0.15,
        )
    true_built = {}
    for panel in PANELS:
        for j in (0, 1):
            n = f"{panel}__{j}"
            raw = np.asarray(segments[n], dtype=np.uint8).reshape(-1)
            true_built[n] = build_expert_predictions(
                raw, logits[n], masks[n], widths=WIDTHS, strength=0.2,
                count_scale=64.0, max_correction=0.15,
            )

    output = {}
    for vname, switches in variants.items():
        grid = []
        score_cache = {}
        for e0, e1, shrink, dscale in itertools.product(eg, el, sg, dg):
            cfg = dict(eta_global=e0, eta_local=e1, shrinkage=shrink,
                       disagreement_scale=dscale,
                       incumbent_floor=args.incumbent_floor, **switches)
            if vname == "B_global_only":
                cfg["eta_local"] = 0.0
                cache_key = (e0,)
            elif vname == "C_local_no_shrinkage":
                cfg["shrinkage"] = 0.0
                cache_key = (e0, e1, dscale)
            else:
                cache_key = (e0, e1, shrink, dscale)
            if cache_key not in score_cache:
                score_cache[cache_key] = [
                    run_built(cal_built[n], cfg)["candidate_bpb"]
                    for n in CAL_PREFIXES
                ]
            scores = score_cache[cache_key]
            grid.append((float(np.mean(scores)), cfg, scores))
        _, selected, selected_scores = min(grid, key=lambda x:(x[0],x[1]["eta_global"],
                                                                  x[1]["eta_local"],x[1]["shrinkage"],
                                                                  x[1]["disagreement_scale"]))
        true, sign, mismatch = {}, {}, {}
        for panel in PANELS:
            for j in (0,1):
                name=f"{panel}__{j}"
                raw=np.asarray(segments[name],dtype=np.uint8).reshape(-1)
                true[name]=run_built(true_built[name], selected, trajectory=True)
                sign_vals=[]; mismatch_vals=[]
                for seed in seeds:
                    sign_vals.append(run_one(raw,logits[name],masks[name],control="sign",
                                             seed=seed,cfg=selected)["candidate_bpb"])
                    mismatch_vals.append(run_one(raw,logits[name],masks[name],control="mismatch",
                                                 seed=seed,cfg=selected)["candidate_bpb"])
                sign[name]=float(np.mean(sign_vals)); mismatch[name]=float(np.mean(mismatch_vals))
        means={}
        for p in PANELS:
            rows=[true[f"{p}__{j}"] for j in (0,1)]
            cand=float(np.mean([r["candidate_bpb"] for r in rows]))
            inc=float(np.mean([r["incumbent_bpb"] for r in rows]))
            exact=float(exact_means[p]["exact_online_bpb"])
            s=float(np.mean([sign[f"{p}__{j}"] for j in (0,1)]))
            m=float(np.mean([mismatch[f"{p}__{j}"] for j in (0,1)]))
            means[p]={"candidate_bpb":cand,"incumbent_bpb":inc,"delta_bpb":cand-inc,
                      "vs_exact_bpb":cand-exact,"sign_control_bpb":s,
                      "mismatch_control_bpb":m,"beats_both_controls":cand<s and cand<m}
        controls=all(x["beats_both_controls"] for x in means.values())
        clean_exact=all(means[p]["candidate_bpb"]<exact_means[p]["exact_online_bpb"] for p in CLEAN_PANELS)
        clean_frozen=all(means[p]["candidate_bpb"]<frozen_panel_means[p] for p in CLEAN_PANELS)
        noise=all(means[p]["delta_bpb"]<=0 for p in NOISE_PANELS)
        output[vname]={"selected":selected,"calibration_mean_bpb":float(np.mean(selected_scores)),
                       "calibration_grid_rows":len(grid),"panel_means":means,
                       "controls_pass":controls,"beats_exact_both_clean":clean_exact,
                       "beats_frozen_hedge_both_clean":clean_frozen,
                       "noise_non_regression":noise,
                       "research_gate":bool(controls and clean_exact and clean_frozen and noise),
                       "segments":true,"sign_controls":sign,"mismatch_controls":mismatch}

    report={"status":"CONTEXT_CONDITIONED_ARBITRATION_EVALUATION",
            "device":device,"gpu_name":gpu,"logits_source":source,"load_seconds":load_s,
            "exact_recovery_gate":exact_gate,"exact_recovery_max_abs_error":max_error,
            "exact_controls_pass":exact_controls,"exact_panel_means":exact_means,
            "calibration_segments":CAL_PREFIXES,"widths":list(WIDTHS),
            "prior":dict(zip(NAMES,PRIOR)),"loss_clip_update_only":1.0,
            "frozen_global_hedge_config":frozen_cfg,"frozen_global_hedge_panel_means":frozen_panel_means,
            "variants":output,"elapsed_seconds":time.time()-started,
            "warning":"This is research evaluation; no promotion without independent replication."}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"status":report["status"],"exact_gate":exact_gate,
                      "variants":{k:{"selected":v["selected"],"research_gate":v["research_gate"],
                                     "panel_means":v["panel_means"]} for k,v in output.items()},
                      "out":str(args.out)},indent=2),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
