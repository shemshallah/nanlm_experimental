"""Canonical saved-logit evaluator for global-anchored conditional regret."""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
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

WIDTHS = (4, 2, 1)
PRIOR = [0.04, 0.005, 0.95, 0.005]
GLOBAL_ETA = 16.0
FLOOR = 0.01
BANDWIDTH = (0.25, 0.03)

# Fork-shared work context (read-only in workers after parent warms caches).
_WORK_CAL = None
_WORK_EVAL = None
_WORK_SEGMENTS = None
_WORK_LOGITS = None
_WORK_MASKS = None
_WORK_SELECTED_CFG = None


def build(segments, logits, masks, name, control="none", seed=0):
    return build_expert_predictions(
        np.asarray(segments[name], dtype=np.uint8).reshape(-1),
        logits[name], masks[name], widths=WIDTHS, strength=0.2,
        count_scale=64.0, max_correction=0.15, control=control, seed=seed,
    )


def run_built(built, cfg, trajectory=False):
    return arbitrate_global_anchored_conditional(
        built, eta_global=GLOBAL_ETA, eta_conditional=cfg["eta_conditional"],
        incumbent_floor=FLOOR, loss_clip=1.0, shrinkage=cfg["shrinkage"],
        max_l1=cfg["max_l1"], max_logit=cfg["max_logit"],
        bandwidth=cfg["bandwidth"], initial_weights=PRIOR,
        conditional_enabled=cfg.get("conditional_enabled", True),
        record_trajectory=trajectory, trajectory_stride=256,
    )


def _make_cfg(item):
    eta, shrink, radius, logit_cap = item
    return {"eta_conditional": float(eta), "shrinkage": float(shrink),
            "max_l1": float(radius), "max_logit": float(logit_cap),
            "bandwidth": BANDWIDTH}


def _cal_worker(item):
    cfg = _make_cfg(item)
    return float(np.mean([
        run_built(_WORK_CAL[n], cfg)["candidate_bpb"] for n in CAL_PREFIXES
    ]))


def _selected_worker(name):
    return name, run_built(_WORK_EVAL[name], _WORK_SELECTED_CFG, trajectory=True)


def _control_worker(item):
    name, kind, seed = item
    cb = build(_WORK_SEGMENTS, _WORK_LOGITS, _WORK_MASKS, name,
               control=kind, seed=seed)
    val = run_built(cb, _WORK_SELECTED_CFG)["candidate_bpb"]
    return name, kind, seed, float(val)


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
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    started = time.time()
    seeds = [int(x) for x in args.control_seeds.split(",")]
    required = CAL_PREFIXES + [f"{p}__{j}" for p in PANELS for j in (0, 1)]
    segments, masks, logits, source, device, gpu, load_s = load_logits_and_segments(args, required)
    _, exact_means, exact_error, exact_controls = evaluate_exact_stage(
        segments, logits, masks, seeds)
    max_error = max(abs(a - b) for p in PANELS for a, b in zip(
        (exact_means[p]["incumbent_bpb"], exact_means[p]["exact_online_bpb"],
         exact_means[p]["exact_delta_bpb"], exact_means[p]["sign_control_bpb"],
         exact_means[p]["mismatch_control_bpb"]), EXACT_EXPECTED[p]))
    exact_gate = bool(max_error <= 1e-4 and exact_controls)
    if not exact_gate:
        report = {"status": "EXACT_REFERENCE_GATE_FAILED", "max_abs_error": max_error,
                  "controls_pass": exact_controls, "arbitration_evaluated": False}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        return 1

    print(f"[eval] logits loaded in {load_s:.2f}s; exact gate={exact_gate}", flush=True)
    # Prebuild each stream once; the calibration grid changes only arbitration.
    cal = {n: build(segments, logits, masks, n) for n in CAL_PREFIXES}
    eval_built = {f"{p}__{j}": build(segments, logits, masks, f"{p}__{j}")
                  for p in PANELS for j in (0, 1)}

    # Warm the read-only policy caches in the parent so fork workers share them.
    warm_cfg = {"eta_conditional": 0.0, "shrinkage": 32.0,
                "max_l1": 0.01, "max_logit": 0.25, "bandwidth": BANDWIDTH}
    for b in list(cal.values()) + list(eval_built.values()):
        run_built(b, warm_cfg)
    print(f"[eval] warmed {len(cal)+len(eval_built)} policy caches in {time.time()-started:.2f}s", flush=True)

    tasks = list(itertools.product(
        (0.0, 0.5, 2.0, 8.0, 32.0),
        (32.0, 128.0, 512.0, 2048.0),
        (0.01, 0.025, 0.05, 0.10),
        (0.25, 0.5, 1.0),
    ))

    global _WORK_CAL, _WORK_EVAL, _WORK_SEGMENTS, _WORK_LOGITS, _WORK_MASKS
    global _WORK_SELECTED_CFG
    _WORK_CAL, _WORK_EVAL = cal, eval_built
    _WORK_SEGMENTS, _WORK_LOGITS, _WORK_MASKS = segments, logits, masks

    workers = args.workers if args.workers > 0 else min(4, os.cpu_count() or 1)
    if workers > 1 and "fork" not in mp.get_all_start_methods():
        workers = 1

    if workers > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers) as pool:
            scores = pool.map(_cal_worker, tasks, chunksize=max(1, len(tasks) // (workers * 4)))
    else:
        scores = [_cal_worker(item) for item in tasks]
    grid = [(float(score), _make_cfg(item)) for item, score in zip(tasks, scores)]
    print(f"[eval] calibration grid {len(grid)} rows completed at {time.time()-started:.2f}s", flush=True)
    best_score, selected = min(
        grid, key=lambda x: (x[0], x[1]["eta_conditional"], x[1]["shrinkage"],
                             x[1]["max_l1"], x[1]["max_logit"]))
    _WORK_SELECTED_CFG = selected

    frozen = {}
    for name, b in eval_built.items():
        frozen[name] = arbitrate_online_experts(
            b, eta=GLOBAL_ETA, incumbent_floor=FLOOR, initial_weights=PRIOR,
            loss_clip=1.0, record_trajectory=False, detailed=False)

    if workers > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers) as pool:
            candidate_items = pool.map(_selected_worker, list(eval_built), chunksize=1)
            control_tasks = [(name, kind, seed)
                             for name in eval_built
                             for kind in ("sign", "mismatch")
                             for seed in seeds]
            control_items = pool.map(_control_worker, control_tasks, chunksize=1)
    else:
        candidate_items = [_selected_worker(name) for name in eval_built]
        control_tasks = [(name, kind, seed)
                         for name in eval_built
                         for kind in ("sign", "mismatch")
                         for seed in seeds]
        control_items = [_control_worker(item) for item in control_tasks]

    print(f"[eval] panel candidates and controls completed at {time.time()-started:.2f}s", flush=True)
    candidate = dict(candidate_items)
    control_by_seed = {"sign": {}, "mismatch": {}}
    controls = {"sign": {}, "mismatch": {}}
    for name, kind, seed, val in control_items:
        control_by_seed[kind].setdefault(name, {})[str(seed)] = val
    for kind in ("sign", "mismatch"):
        for name in eval_built:
            controls[kind][name] = float(np.mean(
                list(control_by_seed[kind][name].values())))

    frozen_means = panel_mean(frozen)
    cand_means = panel_mean(candidate)
    inc_means = panel_mean(candidate, "incumbent_bpb")
    control_means = {
        kind: {
            p: float(np.mean([controls[kind][f"{p}__{j}"] for j in (0, 1)]))
            for p in PANELS
        }
        for kind in controls
    }
    panel = {}
    for p in PANELS:
        rows = [candidate[f"{p}__{j}"] for j in (0, 1)]
        shares = []
        for r in rows:
            mass = r["state_kernel_mass"]
            total = sum(mass)
            shares.append([x / total if total else 0.25 for x in mass])
        mean_weights = {name: float(np.mean([r["mean_weights"][name] for r in rows]))
                        for name in rows[0]["mean_weights"]}
        mean_global = {name: float(np.mean([r["mean_global_weights"][name] for r in rows]))
                       for name in rows[0]["mean_global_weights"]}
        weight_l1 = float(np.mean([
            sum(abs(r["mean_weights"][name] - r["mean_global_weights"][name])
                for name in r["mean_weights"]) for r in rows
        ]))
        panel[p] = {
            "candidate_bpb": cand_means[p],
            "frozen_global_bpb": frozen_means[p],
            "incumbent_bpb": inc_means[p],
            "exact_online_bpb": exact_means[p]["exact_online_bpb"],
            "delta_bpb": cand_means[p] - inc_means[p],
            "vs_frozen_bpb": cand_means[p] - frozen_means[p],
            "vs_exact_bpb": cand_means[p] - exact_means[p]["exact_online_bpb"],
            "sign_control_bpb": control_means["sign"][p],
            "mismatch_control_bpb": control_means["mismatch"][p],
            "beats_both_controls": cand_means[p] < control_means["sign"][p]
                                    and cand_means[p] < control_means["mismatch"][p],
            "mean_correction_l1": float(np.mean([r["mean_correction_l1"] for r in rows])),
            "mean_trust_scale": float(np.mean([r["mean_trust_scale"] for r in rows])),
            "state_kernel_share": [float(np.mean([s[i] for s in shares])) for i in range(4)],
            "mean_weights": mean_weights,
            "mean_global_weights": mean_global,
            "mean_weight_l1_vs_global": weight_l1,
        }
    clean_frozen = all(panel[p]["candidate_bpb"] < panel[p]["frozen_global_bpb"]
                       for p in CLEAN_PANELS)
    clean_exact = all(panel[p]["candidate_bpb"] < exact_means[p]["exact_online_bpb"]
                      for p in CLEAN_PANELS)
    noise = all(panel[p]["delta_bpb"] <= 0 for p in NOISE_PANELS)
    control_pass = all(panel[p]["beats_both_controls"] for p in PANELS)
    report = {
        "status": "GLOBAL_ANCHORED_CONDITIONAL_REGRET_EVALUATION",
        "exact_recovery_gate": exact_gate,
        "exact_recovery_max_abs_error": max_error,
        "exact_controls_pass": exact_controls,
        "exact_panel_means": exact_means,
        "logits_source": source, "device": device, "gpu_name": gpu,
        "load_seconds": load_s, "workers": workers,
        "calibration_segments": CAL_PREFIXES,
        "frozen_global_config": {"eta": GLOBAL_ETA, "floor": FLOOR,
                                 "prior": PRIOR, "clip": 1.0},
        "selected": selected,
        "calibration_grid_size": len(grid),
        "calibration_selected_mean_bpb": float(best_score),
        "panel_means": panel,
        "beats_frozen_both_clean": clean_frozen,
        "beats_exact_both_clean": clean_exact,
        "noise_non_regression": noise,
        "controls_pass": control_pass,
        "research_gate": bool(clean_frozen and clean_exact and noise and control_pass),
        "segment_results": candidate,
        "frozen_segments": frozen,
        "control_segments": controls,
        "control_segments_by_seed": control_by_seed,
        "elapsed_seconds": time.time() - started,
        "warning": "Research only; require independent replication before promotion.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "status": report["status"], "selected": selected,
        "research_gate": report["research_gate"], "panel_means": panel,
        "out": str(args.out), "elapsed_seconds": report["elapsed_seconds"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
