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
    build_residual_memory, evaluate_residual_memory,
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

    results = {}
    for panel in PANELS:
        for j in (0, 1):
            name = f"{panel}__{j}"
            # The paired noisy segment is synthesized from the same underlying
            # clean source window, so exclude it as well to prevent source leakage.
            if name in {source_name, "wiki_valid_noise__0"}:
                continue
            c, yb = contexts_for_bytes(segments[name], 4)
            results[name] = evaluate_residual_memory(
                memory, c, yb, logits[name][4:].reshape(-1, 8),
                strength=best["strength"], count_scale=best["count_scale"],
            )

    if source_name in results or "wiki_valid_noise__0" in results:
        raise RuntimeError("source window or paired noisy derivative leaked into evaluation")

    panel_means = {}
    for panel in PANELS:
        rows = [results[f"{panel}__{j}"] for j in (0, 1)
                if f"{panel}__{j}" in results]
        if not rows:
            continue
        panel_means[panel] = {
            "incumbent_bpb": float(np.mean([r["incumbent_bpb"] for r in rows])),
            "residual_memory_bpb": float(np.mean([r["residual_memory_bpb"] for r in rows])),
            "sign_destroyed_control_bpb": float(np.mean([r["sign_destroyed_control_bpb"] for r in rows])),
            "mismatched_context_control_bpb": float(np.mean([r["mismatched_context_control_bpb"] for r in rows])),
            "delta_bpb": float(np.mean([r["residual_memory_bpb"] - r["incumbent_bpb"] for r in rows])),
        }
    promotion_gate = bool(
        "wiki_valid_clean" in panel_means
        and panel_means["wiki_valid_clean"]["residual_memory_bpb"] < 1.10
        and all(v["delta_bpb"] <= 0.0 for v in panel_means.values())
        and all(v["residual_memory_bpb"] < min(
            v["sign_destroyed_control_bpb"], v["mismatched_context_control_bpb"]
        ) for v in panel_means.values())
    )

    report = {
        "status": "HELD_OUT_RESIDUAL_MEMORY_EVALUATION",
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
        "selected_fusion": best,
        "calibration_grid": calibration,
        "segments": results,
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                   text=True, check=False).stdout.strip() or None,
        "provenance_warning": (
            "Disjointness assumes wiki_valid.raw was excluded from SSCF checkpoint "
            "training. Verify the checkpoint's training manifest before interpreting results."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected_fusion": best, "promotion_gate": promotion_gate,
                      "panel_means": panel_means, "segments": results,
                      "out": str(args.out)}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
