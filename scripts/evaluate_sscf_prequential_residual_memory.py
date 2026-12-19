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
from binarylm.residual_transition_memory import (
    build_transition_memory, evaluate_transition_memory,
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
    # Second-order transition memory uses a two-byte causal context to match
    # the best static residual configuration observed in the first T4 run.
    transition_contexts, transition_targets = contexts_for_bytes(source_raw, 2)
    transition_logits = logits[source_name].reshape(-1, 8)[2:]
    transition_memory = build_transition_memory(
        transition_contexts, transition_targets, transition_logits,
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

    # Calibrate the second-order predictor on exactly the same train-only
    # calibration windows. The previous-byte surprise state is causal.
    transition_calibration = []
    for strength in strengths:
        for scale in scales:
            scores = []
            for name in CAL_PREFIXES:
                raw = segments[name]
                c2, y2 = contexts_for_bytes(raw, 2)
                z2 = logits[name][2:].reshape(-1, 8)
                scores.append(evaluate_transition_memory(
                    transition_memory, c2, y2, z2, strength=strength,
                    count_scale=scale, seed=17,
                )["transition_bpb"])
            transition_calibration.append({
                "strength": strength, "count_scale": scale,
                "mean_bpb": float(np.mean(scores)),
            })
    best_transition = min(
        transition_calibration,
        key=lambda r: (r["mean_bpb"], r["strength"], r["count_scale"]),
    )

    candidate_names = [f"{panel}__{j}" for panel in PANELS for j in (0, 1)]
    evaluation_names = exclude_source_segments(
        candidate_names, source_name, "wiki_valid_noise__0")
    results, temporal_results, transition_results = {}, {}, {}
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
        c2, y2 = contexts_for_bytes(segments[name], 2)
        z2 = logits[name][2:].reshape(-1, 8)
        transition_result = evaluate_transition_memory(
            transition_memory, c2, y2, z2,
            strength=best_transition["strength"],
            count_scale=best_transition["count_scale"], seed=17,
        )
        transition_result.pop("corrected_logits", None)
        transition_results[name] = transition_result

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
            "transition_bpb": float(np.mean([
                transition_results[f"{panel}__{j}"]["transition_bpb"]
                for j in (0, 1) if f"{panel}__{j}" in transition_results
            ])),
            "transition_sign_control_bpb": float(np.mean([
                transition_results[f"{panel}__{j}"]["sign_destroyed_control_bpb"]
                for j in (0, 1) if f"{panel}__{j}" in transition_results
            ])),
            "transition_mismatch_control_bpb": float(np.mean([
                transition_results[f"{panel}__{j}"]["mismatched_context_control_bpb"]
                for j in (0, 1) if f"{panel}__{j}" in transition_results
            ])),
            "transition_delta_bpb": float(np.mean([
                transition_results[f"{panel}__{j}"]["transition_bpb"] -
                transition_results[f"{panel}__{j}"]["incumbent_bpb"]
                for j in (0, 1) if f"{panel}__{j}" in transition_results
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
        "status": "MATCHED_STATIC_VS_TEMPORAL_RESIDUAL_EVALUATION",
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
        "transition_memory_records": transition_memory["records"],
        "transition_memory_unique_states": int(len(transition_memory["keys"])),
        "selected_transition_fusion": best_transition,
        "transition_calibration_grid": transition_calibration,
        "transition_segments": transition_results,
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
                      "out": str(args.out)}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
