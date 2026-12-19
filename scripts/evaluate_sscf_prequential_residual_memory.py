"""Build and evaluate a held-out residual memory using the real SSCF routed logits.

The memory source is Wiki-valid clean segment 0. It is never scored as an
evaluation panel. All other evaluation segments are disjoint byte windows.
This script does not train or modify any model checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from binarylm.sscf_unified import SSCFUnifiedSystem, build_standard_segments
from binarylm.prequential_residual_memory import (
    build_residual_memory, evaluate_residual_memory, exclude_source_segments,
)
from binarylm.temporal_residual_field import (
    build_temporal_residual_memory, evaluate_temporal_residual_memory,
)
from binarylm.online_residual_memory import (
    evaluate_online_stream, evidence_mask_from_bundle,
)
from binarylm.online_hierarchical_residual_memory import (
    context_free_dominance_from_level_stats,
    evaluate_online_hierarchical_stream,
)

CAL_PREFIXES = [f"train_calib__{j}" for j in range(4)]
PANELS = ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def contexts_for_bytes(raw: np.ndarray, width: int = 4):
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1)
    if len(raw) <= width:
        raise ValueError("segment is too short for causal contexts")
    contexts = np.stack([raw[i-width:i] for i in range(width, len(raw))])
    return contexts, raw[width:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m2-data", type=Path, required=True)
    ap.add_argument("--wiki-train", type=Path, required=True)
    ap.add_argument("--wiki-valid", type=Path, required=True)
    ap.add_argument("--dev-file", type=Path, required=True)
    ap.add_argument("--base-checkpoint", type=Path, required=True)
    ap.add_argument("--sscf-checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--strength-grid", default="0,0.05,0.1,0.2,0.4,0.8,1.0")
    ap.add_argument("--count-scale-grid", default="1,2,4,8,16,32")
    ap.add_argument("--temporal-decay-grid", default="0,0.1,0.35,0.7,1.5")
    ap.add_argument("--temporal-coherence-grid", default="0.15,0.3,0.5,0.75")
    ap.add_argument("--online-strength-grid", default="0.1,0.2,0.4")
    ap.add_argument("--online-count-scale-grid", default="32,64,128")
    ap.add_argument("--online-control-seeds", default="11,23,37,53")
    ap.add_argument("--online-recovery-tolerance", type=float, default=1e-4)
    args = ap.parse_args()

    for p in (args.m2_data, args.wiki_train, args.wiki_valid, args.dev_file,
              args.base_checkpoint, args.sscf_checkpoint):
        if not p.is_file():
            raise SystemExit(f"missing input: {p}")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")

    started = time.time()
    system = SSCFUnifiedSystem(args.sscf_checkpoint, base_checkpoint=args.base_checkpoint,
                               device=args.device, verbose=True)
    segments = build_standard_segments(args.wiki_train, args.wiki_valid, args.dev_file)
    bundle = np.load(args.m2_data, allow_pickle=False)
    required = CAL_PREFIXES + [f"{p}__{j}" for p in PANELS for j in (0, 1)]
    logits = {}
    evidence_masks = {}
    for name in required:
        raw = np.asarray(segments[name], dtype=np.uint8)
        y = np.asarray(bundle[name + "__y"], dtype=np.float32)
        X = np.asarray(bundle[name + "__X"], dtype=np.float32)
        rawn = np.asarray(bundle[name + "__rawn"], dtype=np.float32)
        zbase = np.asarray(bundle[name + "__zbase"], dtype=np.float32)
        ex = np.asarray(bundle[name + "__ex"], dtype=np.float32) if name + "__ex" in bundle else None
        rss = np.asarray(bundle[name + "__rss"], dtype=np.float32) if name + "__rss" in bundle else None
        if len(y) != 8 * len(raw) or X.shape[0] != len(y):
            raise SystemExit(f"m2/byte alignment failure: {name}")
        mask = system.mask_from_evidence(ex, rss) if ex is not None and rss is not None else np.ones(len(y), np.float32)
        evidence_masks[name] = evidence_mask_from_bundle(ex, rss, len(raw))
        with torch.inference_mode():
            wb = system.wiki_bit_logits_from_segment(raw)
        logits[name] = np.asarray(system.predict_bits(
            X, y, zbase, rawn=rawn, mask=mask, wiki_bits=wb,
            use_wiki_expert=True,
        ), dtype=np.float32).reshape(-1, 8)

    # The source is a held-out validation window, never one of the scored windows.
    source_name = "wiki_valid_clean__0"
    source_raw = segments[source_name]
    source_contexts, source_targets = contexts_for_bytes(source_raw, 4)
    source_logits = logits[source_name].reshape(-1, 8)[4:]
    memory = build_residual_memory(
        source_contexts, source_targets, source_logits, protocol="disjoint",
        source_sha256=sha256(args.wiki_valid),
        model_sha256=sha256(args.sscf_checkpoint),
    )
    temporal_memory = build_temporal_residual_memory(
        source_contexts, source_targets, source_logits, block_size=256,
        protocol="disjoint", source_sha256=sha256(args.wiki_valid),
        model_sha256=sha256(args.sscf_checkpoint),
    )

    strengths = [float(v) for v in args.strength_grid.split(",")]
    scales = [float(v) for v in args.count_scale_grid.split(",")]
    if not strengths or not scales or any(v < 0 for v in strengths) or any(v <= 0 for v in scales):
        raise SystemExit("invalid fusion grid")

    # Train-only calibration rows tune the correction; memory source is excluded.
    calibration = []
    for strength in strengths:
        for scale in scales:
            scores = []
            for name in CAL_PREFIXES:
                raw = segments[name]
                c, yb = contexts_for_bytes(raw, 4)
                z = logits[name][4:].reshape(-1, 8)
                scores.append(evaluate_residual_memory(
                    memory, c, yb, z, strength=strength, count_scale=scale,
                )["residual_memory_bpb"])
            calibration.append({"strength": strength, "count_scale": scale,
                                "mean_bpb": float(np.mean(scores))})
    best = min(calibration, key=lambda r: (r["mean_bpb"], r["strength"], r["count_scale"]))

    decay_grid = [float(v) for v in args.temporal_decay_grid.split(",")]
    coherence_grid = [float(v) for v in args.temporal_coherence_grid.split(",")]
    if not decay_grid or not coherence_grid or any(v < 0 for v in decay_grid) or any(not 0 <= v <= 1 for v in coherence_grid):
        raise SystemExit("invalid temporal grid")
    temporal_calibration = []
    for decay in decay_grid:
        for coherence in coherence_grid:
            for strength in strengths:
                for scale in scales:
                    scores = []
                    for name in CAL_PREFIXES:
                        raw = segments[name]
                        c, yb = contexts_for_bytes(raw, 4)
                        z = logits[name][4:].reshape(-1, 8)
                        score = evaluate_temporal_residual_memory(
                            temporal_memory, c, yb, z, strength=strength,
                            count_scale=scale, decay_rate=decay,
                            min_coherence=coherence, include_controls=False,
                        )["temporal_bpb"]
                        scores.append(score)
                    temporal_calibration.append({
                        "decay_rate": decay, "min_coherence": coherence,
                        "strength": strength, "count_scale": scale,
                        "mean_bpb": float(np.mean(scores)),
                    })
    best_temporal = min(
        temporal_calibration,
        key=lambda r: (r["mean_bpb"], r["decay_rate"], r["min_coherence"],
                       r["strength"], r["count_scale"]),
    )

    candidate_names = [f"{panel}__{j}" for panel in PANELS for j in (0, 1)]
    evaluation_names = exclude_source_segments(
        candidate_names, source_name, "wiki_valid_noise__0")
    results, temporal_results = {}, {}
    for name in evaluation_names:
        c, yb = contexts_for_bytes(segments[name], 4)
        z = logits[name][4:].reshape(-1, 8)
        results[name] = evaluate_residual_memory(
            memory, c, yb, z, strength=best["strength"],
            count_scale=best["count_scale"],
        )
        temporal_result = evaluate_temporal_residual_memory(
            temporal_memory, c, yb, z,
            strength=best_temporal["strength"],
            count_scale=best_temporal["count_scale"],
            decay_rate=best_temporal["decay_rate"],
            min_coherence=best_temporal["min_coherence"],
        )
        temporal_result.pop("corrected_logits", None)
        temporal_results[name] = temporal_result

    # Stage A: pinned reference exact online protocol from
    # binarylm.online_residual_memory. Context 2, strength 0.2, scale 64,
    # evidence mask gates both correction and updates; all bits are scored.
    exact_strength, exact_scale, exact_context = 0.2, 64.0, 2
    control_seeds = [int(v) for v in args.online_control_seeds.split(",")]
    if not control_seeds or args.online_recovery_tolerance <= 0:
        raise SystemExit("invalid online control/recovery settings")
    exact_expected = {
        "wiki_valid_clean": (1.2109339702459583, 1.2106942381084242, -0.00023973213753403222,
                             1.2112205315576265, 1.2118661368360248),
        "wiki_valid_noise": (2.4936000402704046, 2.493597384351052, -2.6559193524455793e-06,
                             2.493602754934484, 2.4936001445252876),
        "dev_clean": (2.343426153079079, 2.338883910156312, -0.004542242922767059,
                      2.3511976844583877, 2.346542385815213),
        "dev_noise": (3.063744742971158, 3.0637208747503584, -2.386822079980533e-05,
                      3.06373677781996, 3.0637452463270645),
    }
    exact_segments = {"true": {}, "sign_control": {}, "mismatch_control": {}}
    for panel in PANELS:
        for j in (0, 1):
            name = f"{panel}__{j}"
            raw = np.asarray(segments[name], dtype=np.uint8).reshape(-1)
            z = logits[name].astype(np.float64)
            mask = evidence_masks[name]
            exact_segments["true"][name] = evaluate_online_stream(
                raw, z, mask, context_bytes=exact_context,
                strength=exact_strength, count_scale=exact_scale,
                max_correction=0.15, control="none",
            )
            sign_vals, mismatch_vals = [], []
            for seed in control_seeds:
                sign_vals.append(evaluate_online_stream(
                    raw, z, mask, context_bytes=exact_context,
                    strength=exact_strength, count_scale=exact_scale,
                    max_correction=0.15, control="sign", seed=seed,
                )["candidate_bpb"])
                mismatch_vals.append(evaluate_online_stream(
                    raw, z, mask, context_bytes=exact_context,
                    strength=exact_strength, count_scale=exact_scale,
                    max_correction=0.15, control="mismatch", seed=seed,
                )["candidate_bpb"])
            exact_segments["sign_control"][name] = float(np.mean(sign_vals))
            exact_segments["mismatch_control"][name] = float(np.mean(mismatch_vals))

    online_exact_panel_means = {}
    exact_max_abs_error = 0.0
    for panel in PANELS:
        rows = [exact_segments["true"][f"{panel}__{j}"] for j in (0, 1)]
        inc = float(np.mean([r["incumbent_bpb"] for r in rows]))
        cand = float(np.mean([r["candidate_bpb"] for r in rows]))
        delta = float(np.mean([r["delta_bpb"] for r in rows]))
        sign = float(np.mean([exact_segments["sign_control"][f"{panel}__{j}"] for j in (0, 1)]))
        mism = float(np.mean([exact_segments["mismatch_control"][f"{panel}__{j}"] for j in (0, 1)]))
        online_exact_panel_means[panel] = {
            "incumbent_bpb": inc, "exact_online_bpb": cand, "exact_delta_bpb": delta,
            "sign_control_bpb": sign, "mismatch_control_bpb": mism,
            "delta_vs_sign_control": cand - sign,
            "delta_vs_mismatch_control": cand - mism,
            "beats_both_controls": bool(cand < sign and cand < mism),
        }
        exp_inc, exp_cand, exp_delta, exp_sign, exp_mism = exact_expected[panel]
        for actual, expected in ((inc, exp_inc), (cand, exp_cand), (delta, exp_delta),
                                 (sign, exp_sign), (mism, exp_mism)):
            exact_max_abs_error = max(exact_max_abs_error, abs(actual - expected))
    exact_controls_pass = all(v["beats_both_controls"] for v in online_exact_panel_means.values())
    online_exact_recovery_gate = bool(
        exact_max_abs_error <= args.online_recovery_tolerance and exact_controls_pass
    )

    # Stage B: hierarchy runs only when the exact Stage A parity gate passes.
    # It keeps the identical masked events, residuals, incumbent probabilities,
    # causal update order, and full-stream key semantics.
    hierarchy_widths = (4, 2, 1, 0)
    hierarchy_calibration = []
    hierarchy_selected = None
    hierarchy_segments = None
    online_hierarchical_panel_means = {}
    hierarchy_controls_pass = False
    hierarchy_beats_exact_clean = False
    hierarchy_noise_non_regression = False
    hierarchy_dominance_gate = False
    hierarchy_dominated_panels = []
    hierarchy_rejection_reasons = []

    if not online_exact_recovery_gate:
        hierarchy_rejection_reasons.append(
            "exact_recovery_gate_failed_hierarchy_not_evaluated"
        )
    else:
        online_strengths = [float(v) for v in args.online_strength_grid.split(",")]
        online_scales = [float(v) for v in args.online_count_scale_grid.split(",")]
        if (not online_strengths or not online_scales or
                any(v < 0 for v in online_strengths) or
                any(v <= 0 for v in online_scales)):
            raise SystemExit("invalid hierarchical online grid")
        for strength in online_strengths:
            for scale in online_scales:
                scores = []
                for name in CAL_PREFIXES:
                    raw = np.asarray(segments[name], dtype=np.uint8).reshape(-1)
                    z = logits[name].astype(np.float64)
                    mask = evidence_masks[name]
                    scores.append(evaluate_online_hierarchical_stream(
                        raw, z, mask, hierarchy_widths=hierarchy_widths,
                        strength=strength, count_scale=scale, max_correction=0.15,
                    )["online_bpb"])
                hierarchy_calibration.append({
                    "strength": strength, "count_scale": scale,
                    "mean_bpb": float(np.mean(scores)),
                })
        hierarchy_selected = min(
            hierarchy_calibration,
            key=lambda r: (r["mean_bpb"], r["strength"], r["count_scale"]),
        )

        hierarchy_segments = {
            "true": {}, "sign_control": {}, "mismatch_control": {}
        }
        for panel in PANELS:
            for j in (0, 1):
                name = f"{panel}__{j}"
                raw = np.asarray(segments[name], dtype=np.uint8).reshape(-1)
                z = logits[name].astype(np.float64)
                mask = evidence_masks[name]
                kwargs = dict(
                    hierarchy_widths=hierarchy_widths,
                    strength=hierarchy_selected["strength"],
                    count_scale=hierarchy_selected["count_scale"],
                    max_correction=0.15,
                )
                hierarchy_segments["true"][name] = evaluate_online_hierarchical_stream(
                    raw, z, mask, control="none", **kwargs
                )
                sign_vals, mismatch_vals = [], []
                for seed in control_seeds:
                    sign_vals.append(evaluate_online_hierarchical_stream(
                        raw, z, mask, control="sign", seed=seed, **kwargs
                    )["online_bpb"])
                    mismatch_vals.append(evaluate_online_hierarchical_stream(
                        raw, z, mask, control="mismatch", seed=seed, **kwargs
                    )["online_bpb"])
                hierarchy_segments["sign_control"][name] = float(np.mean(sign_vals))
                hierarchy_segments["mismatch_control"][name] = float(np.mean(mismatch_vals))

        for panel in PANELS:
            rows = [hierarchy_segments["true"][f"{panel}__{j}"] for j in (0, 1)]
            inc = float(np.mean([r["incumbent_bpb"] for r in rows]))
            cand = float(np.mean([r["online_bpb"] for r in rows]))
            delta = float(np.mean([r["delta_bpb"] for r in rows]))
            sign = float(np.mean([
                hierarchy_segments["sign_control"][f"{panel}__{j}"] for j in (0, 1)
            ]))
            mism = float(np.mean([
                hierarchy_segments["mismatch_control"][f"{panel}__{j}"] for j in (0, 1)
            ]))
            exact_cand = online_exact_panel_means[panel]["exact_online_bpb"]
            widths = [str(w) for w in hierarchy_widths]
            level_stats = {}
            for w in widths:
                level_stats[w] = {
                    "selected_events": int(sum(r["level_stats"][w]["selected_events"] for r in rows)),
                    "coverage": float(np.mean([r["level_stats"][w]["coverage"] for r in rows])),
                    "mean_support_when_selected": float(np.mean([
                        r["level_stats"][w]["mean_support_when_selected"] for r in rows
                    ])),
                    "bpb_contribution": float(np.mean([
                        r["level_stats"][w]["bpb_contribution"] for r in rows
                    ])),
                    "stored_states": int(sum(r["level_stats"][w]["stored_states"] for r in rows)),
                }
            online_hierarchical_panel_means[panel] = {
                "incumbent_bpb": inc, "hierarchical_online_bpb": cand,
                "hierarchical_delta_bpb": delta,
                "hierarchy_vs_exact_bpb": cand - exact_cand,
                "sign_control_bpb": sign, "mismatch_control_bpb": mism,
                "delta_vs_sign_control": cand - sign,
                "delta_vs_mismatch_control": cand - mism,
                "beats_both_controls": bool(cand < sign and cand < mism),
                "level_stats": level_stats,
                "context_free_dominance": context_free_dominance_from_level_stats(level_stats),
            }
        hierarchy_controls_pass = all(
            v["beats_both_controls"] for v in online_hierarchical_panel_means.values()
        )
        hierarchy_beats_exact_clean = all(
            online_hierarchical_panel_means[p]["hierarchical_online_bpb"]
            < online_exact_panel_means[p]["exact_online_bpb"]
            for p in ("wiki_valid_clean", "dev_clean")
        )
        hierarchy_noise_non_regression = all(
            online_hierarchical_panel_means[p]["hierarchical_delta_bpb"] <= 0.0
            for p in ("wiki_valid_noise", "dev_noise")
        )
        hierarchy_dominated_panels = [
            p for p in PANELS
            if online_hierarchical_panel_means[p]["context_free_dominance"]["context_free_dominated"]
        ]
        hierarchy_dominance_gate = not hierarchy_dominated_panels
        if not hierarchy_controls_pass:
            hierarchy_rejection_reasons.append("failed_to_beat_both_controls")
        if not hierarchy_beats_exact_clean:
            hierarchy_rejection_reasons.append("did_not_beat_exact_on_clean_panels")
        if not hierarchy_noise_non_regression:
            hierarchy_rejection_reasons.append("noise_panel_regression_vs_incumbent")
        if not hierarchy_dominance_gate:
            hierarchy_rejection_reasons.append(
                "context_free_level_dominated:" + ",".join(hierarchy_dominated_panels)
            )
    hierarchy_evaluation_gate = bool(
        online_exact_recovery_gate
        and hierarchy_controls_pass
        and hierarchy_beats_exact_clean
        and hierarchy_noise_non_regression
        and hierarchy_dominance_gate
    )

    panel_means = {}
    for panel in PANELS:
        rows = [results[f"{panel}__{j}"] for j in (0, 1)
                if f"{panel}__{j}" in results]
        if not rows:
            continue
        temporal_rows = [temporal_results[f"{panel}__{j}"] for j in (0, 1)
                         if f"{panel}__{j}" in temporal_results]
        panel_means[panel] = {
            "incumbent_bpb": float(np.mean([r["incumbent_bpb"] for r in rows])),
            "static_residual_bpb": float(np.mean([r["residual_memory_bpb"] for r in rows])),
            "temporal_residual_bpb": float(np.mean([r["temporal_bpb"] for r in temporal_rows])),
            "temporal_sign_destroyed_control_bpb": float(np.mean([r["sign_destroyed_control_bpb"] for r in temporal_rows])),
            "temporal_mismatched_context_control_bpb": float(np.mean([r["mismatched_context_control_bpb"] for r in temporal_rows])),
            "static_delta_bpb": float(np.mean([r["residual_memory_bpb"] - r["incumbent_bpb"] for r in rows])),
            "temporal_delta_bpb": float(np.mean([r["temporal_bpb"] - r["incumbent_bpb"] for r in temporal_rows])),
            "temporal_vs_static_delta_bpb": float(np.mean([
                temporal_results[f"{panel}__{j}"]["temporal_bpb"] -
                results[f"{panel}__{j}"]["residual_memory_bpb"]
                for j in (0, 1) if f"{panel}__{j}" in results
            ])),
        }
    promotion_gate = bool(
        "wiki_valid_clean" in panel_means
        and panel_means["wiki_valid_clean"]["temporal_residual_bpb"] < 1.10
        and all(v["temporal_delta_bpb"] <= 0.0 for v in panel_means.values())
        and all(v["temporal_vs_static_delta_bpb"] < 0.0 for v in panel_means.values())
        and all(v["temporal_residual_bpb"] < min(
            v["temporal_sign_destroyed_control_bpb"],
            v["temporal_mismatched_context_control_bpb"],
        ) for v in panel_means.values())
    )

    report = {
        "status": "MATCHED_STATIC_TEMPORAL_AND_SEGMENT_LOCAL_ONLINE_RESIDUAL_EVALUATION",
        "promotion_gate": promotion_gate,
        "panel_means": panel_means,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if str(args.device).startswith("cuda") else None,
        "elapsed_seconds": time.time() - started,
        "memory_source": source_name,
        "excluded_overlapping_segments": [source_name, "wiki_valid_noise__0"],
        "memory_source_sha256": sha256(args.wiki_valid),
        "checkpoint_sha256": sha256(args.sscf_checkpoint),
        "base_checkpoint_sha256": sha256(args.base_checkpoint),
        "m2_sha256": sha256(args.m2_data),
        "memory_records": memory["records"],
        "memory_unique_states": int(len(memory["keys"])),
        "selected_static_fusion": best,
        "selected_temporal_fusion": best_temporal,
        "static_calibration_grid": calibration,
        "temporal_calibration_grid": temporal_calibration,
        "static_segments": results,
        "temporal_segments": temporal_results,
        "temporal_memory_unique_states": int(len(temporal_memory["keys"])),
        "temporal_memory_records": temporal_memory["records"],
        "online_residual_protocol": "original-reference-exact; masked-segment-local-online",
        "online_exact_reference": {
            "context_bytes": exact_context, "strength": exact_strength,
            "count_scale": exact_scale, "max_correction": 0.15,
            "evidence_mask_rule": "(ex>=12)|(rss>0.05)",
            "mask_gates_updates_and_corrections": True,
            "loss_masked": False,
        },
        "online_exact_control_seeds": control_seeds,
        "online_exact_panel_means": online_exact_panel_means,
        "online_exact_segments": exact_segments,
        "online_exact_expected_reference": exact_expected,
        "online_exact_recovery_max_abs_error": exact_max_abs_error,
        "online_exact_recovery_tolerance": args.online_recovery_tolerance,
        "online_exact_controls_pass": exact_controls_pass,
        "online_exact_recovery_gate": online_exact_recovery_gate,
        "online_hierarchical_evaluated": online_exact_recovery_gate,
        "online_hierarchical_widths": list(hierarchy_widths),
        "online_hierarchical_selected": hierarchy_selected,
        "online_hierarchical_calibration": hierarchy_calibration,
        "online_hierarchical_segments": hierarchy_segments,
        "online_hierarchical_panel_means": online_hierarchical_panel_means,
        "online_hierarchical_controls_pass": hierarchy_controls_pass,
        "online_hierarchical_beats_exact_on_clean": hierarchy_beats_exact_clean,
        "online_hierarchical_noise_non_regression": hierarchy_noise_non_regression,
        "online_hierarchical_context_free_dominated_panels": hierarchy_dominated_panels,
        "online_hierarchical_context_free_dominance_gate": hierarchy_dominance_gate,
        "online_hierarchical_evaluation_gate": hierarchy_evaluation_gate,
        "online_hierarchical_rejection_reasons": hierarchy_rejection_reasons,
        "hierarchy_interpretation_valid": online_exact_recovery_gate,
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                   text=True, check=False).stdout.strip() or None,
        "provenance_warning": (
            "Disjointness assumes wiki_valid.raw was excluded from SSCF checkpoint "
            "training. Verify the checkpoint's training manifest before interpreting results."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected_static_fusion": best,
                      "selected_temporal_fusion": best_temporal,
                      "promotion_gate": promotion_gate,
                      "panel_means": panel_means,
                      "online_exact_panel_means": online_exact_panel_means,
                      "online_exact_recovery_max_abs_error": exact_max_abs_error,
                      "online_exact_recovery_gate": online_exact_recovery_gate,
                      "online_hierarchical_selected": hierarchy_selected,
                      "online_hierarchical_panel_means": online_hierarchical_panel_means,
                      "online_hierarchical_controls_pass": hierarchy_controls_pass,
                      "online_hierarchical_beats_exact_on_clean": hierarchy_beats_exact_clean,
                      "online_hierarchical_noise_non_regression": hierarchy_noise_non_regression,
                      "online_hierarchical_context_free_dominated_panels": hierarchy_dominated_panels,
                      "online_hierarchical_context_free_dominance_gate": hierarchy_dominance_gate,
                      "online_hierarchical_evaluation_gate": hierarchy_evaluation_gate,
                      "online_hierarchical_rejection_reasons": hierarchy_rejection_reasons,
                      "hierarchy_interpretation_valid": online_exact_recovery_gate,
                      "out": str(args.out)}, indent=2), flush=True)
    return 0 if online_exact_recovery_gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
