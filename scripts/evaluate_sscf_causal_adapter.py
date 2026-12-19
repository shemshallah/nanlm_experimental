"""Run the first end-to-end SSCF + causal-sharded-retrieval GPU evaluation.

No training occurs and no checkpoint is modified. Fusion is calibrated only on
the four train-only calibration windows, which must be excluded from the index.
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

from binarylm.sscf_unified import SSCFUnifiedSystem, build_standard_segments, bpb
from binarylm.adapters.sharded_byte_index import ShardedCausalByteIndex
from binarylm.causal_residual_retrieval import evaluate_segment_bits, sha256_file

CAL_START = 17_500_000
CAL_END = 17_508_192
CAL_PREFIXES = [f"train_calib__{j}" for j in range(4)]
PANEL_PREFIXES = [
    f"{name}__{j}"
    for name in ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")
    for j in range(2)
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m2-data", type=Path, required=True)
    ap.add_argument("--wiki-train", type=Path, required=True)
    ap.add_argument("--wiki-valid", type=Path, required=True)
    ap.add_argument("--dev-file", type=Path, required=True)
    ap.add_argument("--base-checkpoint", type=Path, required=True)
    ap.add_argument("--sscf-checkpoint", type=Path, required=True)
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--strength-grid", default="0,0.05,0.1,0.2,0.4,0.8,1.0")
    ap.add_argument("--count-scale-grid", default="1,2,4,8,16,32")
    args = ap.parse_args()

    for label, path in (
        ("m2 bundle", args.m2_data), ("Wiki train", args.wiki_train),
        ("Wiki valid", args.wiki_valid), ("dev file", args.dev_file),
        ("base checkpoint", args.base_checkpoint), ("SSCF checkpoint", args.sscf_checkpoint),
    ):
        if not path.is_file():
            raise SystemExit(f"missing {label}: {path}")
    if not args.index.is_dir():
        raise SystemExit("--index must point to a built sharded index directory")

    index = ShardedCausalByteIndex(args.index, verify_hashes=True)
    train_sha = sha256_file(args.wiki_train)
    if index.manifest["source_sha256"] != train_sha:
        raise SystemExit("sharded index was not built from the supplied Wiki train file")
    exclusions = tuple(tuple(map(int, x)) for x in index.manifest["exclude_ranges"])
    if (CAL_START, CAL_END) not in exclusions:
        raise SystemExit("index does not exclude the complete train-only calibration interval")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but CUDA is unavailable")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()

    system = SSCFUnifiedSystem(
        args.sscf_checkpoint, base_checkpoint=args.base_checkpoint,
        device=str(device), verbose=True,
    )
    system.base.eval()
    system.wiki_shared.eval()
    system.wiki_delta.eval()

    segments = build_standard_segments(args.wiki_train, args.wiki_valid, args.dev_file)
    bundle = np.load(args.m2_data, allow_pickle=False)
    required = CAL_PREFIXES + PANEL_PREFIXES
    missing = [p for p in required if p + "__y" not in bundle]
    if missing:
        raise SystemExit(f"m2 bundle is missing required segments: {missing}")

    final_logits = {}
    baseline_bpb = {}
    for prefix in required:
        raw_bytes = np.asarray(segments[prefix], dtype=np.uint8)
        y = np.asarray(bundle[prefix + "__y"], dtype=np.float32)
        X = np.asarray(bundle[prefix + "__X"], dtype=np.float32)
        rawn = np.asarray(bundle[prefix + "__rawn"], dtype=np.float32)
        zbase = np.asarray(bundle[prefix + "__zbase"], dtype=np.float32)
        ex = np.asarray(bundle[prefix + "__ex"], dtype=np.float32) if prefix + "__ex" in bundle else None
        rss = np.asarray(bundle[prefix + "__rss"], dtype=np.float32) if prefix + "__rss" in bundle else None
        if len(y) != len(raw_bytes) * 8 or X.shape[0] != len(y):
            raise SystemExit(f"m2/byte alignment failure for {prefix}")
        mask = system.mask_from_evidence(ex, rss) if ex is not None and rss is not None else np.ones(len(y), np.float32)
        with torch.inference_mode():
            wiki_bits = system.wiki_bit_logits_from_segment(raw_bytes)
        # This is the final routed SSCF output, not a single expert's logits.
        pred = system.predict_bits(
            X, y, zbase, rawn=rawn, mask=mask,
            wiki_bits=wiki_bits, use_wiki_expert=True,
        )
        final_logits[prefix] = np.asarray(pred, dtype=np.float32).reshape(-1, 8)
        baseline_bpb[prefix] = float(bpb(pred, y))

    strengths = [float(x) for x in args.strength_grid.split(",")]
    scales = [float(x) for x in args.count_scale_grid.split(",")]
    if not strengths or not scales or any(x < 0 for x in strengths) or any(x <= 0 for x in scales):
        raise SystemExit("invalid fusion grid")

    calibration = []
    for strength in strengths:
        for scale in scales:
            rows = [
                evaluate_segment_bits(
                    index, segments[p], final_logits[p],
                    strength=strength, count_scale=scale,
                )
                for p in CAL_PREFIXES
            ]
            calibration.append({
                "strength": strength, "count_scale": scale,
                "mean_mixed_bpb": float(np.mean([r["mixed_bpb"] for r in rows])),
                "mean_incumbent_bpb": float(np.mean([r["incumbent_bpb"] for r in rows])),
            })
    best = min(calibration, key=lambda r: (r["mean_mixed_bpb"], r["strength"], r["count_scale"]))

    results = {}
    for prefix in CAL_PREFIXES + PANEL_PREFIXES:
        results[prefix] = evaluate_segment_bits(
            index, segments[prefix], final_logits[prefix],
            strength=best["strength"], count_scale=best["count_scale"],
        )
        results[prefix]["sscf_incumbent_bpb"] = baseline_bpb[prefix]

    panel_means = {}
    for panel in ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise"):
        entries = [results[f"{panel}__{j}"] for j in range(2)]
        panel_means[panel] = {
            "incumbent_bpb": float(np.mean([x["incumbent_bpb"] for x in entries])),
            "mixed_bpb": float(np.mean([x["mixed_bpb"] for x in entries])),
            "delta_bpb": float(np.mean([x["mixed_bpb"] - x["incumbent_bpb"] for x in entries])),
            "randomized_control_bpb": float(np.mean([x["randomized_retrieval_mixed_bpb"] for x in entries])),
            "mismatched_control_bpb": float(np.mean([x["mismatched_context_mixed_bpb"] for x in entries])),
        }

    promotion_gate = bool(
        panel_means["wiki_valid_clean"]["mixed_bpb"] < 1.10
        and all(panel_means[p]["delta_bpb"] <= 0.0 for p in panel_means)
    )
    report = {
        "status": "EVALUATION_COMPLETE",
        "promotion_gate": promotion_gate,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__, "numpy": np.__version__,
        "elapsed_seconds": time.time() - started,
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0,
        "source_sha256": train_sha,
        "index_manifest": index.manifest,
        "m2_sha256": sha256_file(args.m2_data),
        "base_checkpoint_sha256": sha256_file(args.base_checkpoint),
        "sscf_checkpoint_sha256": sha256_file(args.sscf_checkpoint),
        "calibration_exclusion": [CAL_START, CAL_END],
        "calibration_grid": calibration,
        "selected_fusion": best,
        "segments": results,
        "panel_means": panel_means,
        "git_head": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip() or None,
        "promotion_note": "Evaluation only; no checkpoint or optimizer state was changed.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selected_fusion": best, "panel_means": panel_means,
                      "out": str(args.out)}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
