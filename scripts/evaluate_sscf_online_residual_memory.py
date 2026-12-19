"""Evaluate segment-local online residual memory on the full canonical panels.

No external residual source is consumed: memory starts empty for every
segment and updates only after that stream's targets are observed. Evidence
masking follows the incumbent's canonical mask; fusion strength/context/scale
are chosen only on the four train-only calibration segments. All 2,048 bytes
of every canonical panel segment are scored.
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
from binarylm.online_residual_memory import (
    bernoulli_bpb, build_online_keys, evaluate_online_stream,
    evidence_mask_from_bundle,
)

CAL_PREFIXES = [f"train_calib__{j}" for j in range(4)]
PANELS = ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")
PANEL_PREFIXES = [f"{p}__{j}" for p in PANELS for j in (0, 1)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_segment(system, bundle, segments, name):
    raw = np.asarray(segments[name], dtype=np.uint8).reshape(-1)
    y = np.asarray(bundle[name + "__y"], dtype=np.float32)
    X = np.asarray(bundle[name + "__X"], dtype=np.float32)
    rawn = np.asarray(bundle[name + "__rawn"], dtype=np.float32)
    zbase = np.asarray(bundle[name + "__zbase"], dtype=np.float32)
    ex = np.asarray(bundle[name + "__ex"], dtype=np.float32) if name + "__ex" in bundle else None
    rss = np.asarray(bundle[name + "__rss"], dtype=np.float32) if name + "__rss" in bundle else None
    if len(y) != 8 * len(raw) or X.shape[0] != len(y):
        raise ValueError(f"m2/byte alignment failure: {name}")
    mask_flat = system.mask_from_evidence(ex, rss) if ex is not None and rss is not None else np.ones(len(y), np.float32)
    mask = np.asarray(mask_flat, dtype=bool).reshape(-1, 8)
    with torch.inference_mode():
        wiki_bits = system.wiki_bit_logits_from_segment(raw)
    pred = system.predict_bits(
        X, y, zbase, rawn=rawn, mask=np.asarray(mask_flat, np.float32),
        wiki_bits=wiki_bits, use_wiki_expert=True,
    )
    z = np.asarray(pred, dtype=np.float32).reshape(-1, 8)
    return raw, z.astype(np.float64), evidence_mask_from_bundle(ex, rss, len(raw))


def evaluate_with_cache(raw, z, mask, config, key_cache, control="none", seed=0):
    C = int(config["context_bytes"])
    if control == "mismatch":
        keys = build_online_keys(raw, C, mismatch=True, seed=int(seed))
    else:
        cache_key = (C, id(raw))
        if cache_key not in key_cache:
            key_cache[cache_key] = build_online_keys(raw, C)
        keys = key_cache[cache_key]
    return evaluate_online_stream(
        raw, z, mask, context_bytes=C,
        strength=config["strength"], count_scale=config["count_scale"],
        max_correction=config["max_correction"], control=control,
        seed=int(seed), keys_override=keys,
    )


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
    ap.add_argument("--context-grid", default="1,2,3,4")
    ap.add_argument("--strength-grid", default="0.02,0.05,0.1,0.2,0.4")
    ap.add_argument("--count-scale-grid", default="4,16,64")
    ap.add_argument("--max-correction", type=float, default=0.15)
    ap.add_argument("--control-seeds", default="11,23,37,53")
    a = ap.parse_args()

    for path in (a.m2_data, a.wiki_train, a.wiki_valid, a.dev_file,
                 a.base_checkpoint, a.sscf_checkpoint):
        if not path.is_file():
            raise SystemExit(f"missing input: {path}")
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if a.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    started = time.time()
    system = SSCFUnifiedSystem(str(a.sscf_checkpoint), base_checkpoint=str(a.base_checkpoint),
                               device=a.device, verbose=True)
    segments = build_standard_segments(a.wiki_train, a.wiki_valid, a.dev_file)
    bundle = np.load(a.m2_data, allow_pickle=False)
    cache = {}
    data = {}
    for name in CAL_PREFIXES + PANEL_PREFIXES:
        raw, z, mask = load_segment(system, bundle, segments, name)
        data[name] = (raw, z, mask)
        cache[(name, 0)] = raw

    context_grid = [int(v) for v in a.context_grid.split(",")]
    strength_grid = [float(v) for v in a.strength_grid.split(",")]
    scale_grid = [float(v) for v in a.count_scale_grid.split(",")]
    control_seeds = [int(v) for v in a.control_seeds.split(",")]
    if (not context_grid or any(not 1 <= c <= 6 for c in context_grid)
            or not strength_grid or any(s < 0 for s in strength_grid)
            or not scale_grid or any(s <= 0 for s in scale_grid)
            or not control_seeds):
        raise SystemExit("invalid calibration/control grid")

    calibration = []
    for C in context_grid:
        for strength in strength_grid:
            for scale in scale_grid:
                cfg = {"context_bytes": C, "strength": strength,
                       "count_scale": scale, "max_correction": float(a.max_correction)}
                scores = []
                for name in CAL_PREFIXES:
                    raw, z, mask = data[name]
                    r = evaluate_with_cache(raw, z, mask, cfg, cache)
                    scores.append(r["candidate_bpb"])
                calibration.append({**cfg, "train_calib_mean_bpb": float(np.mean(scores))})
    selected = min(calibration, key=lambda r: (
        r["train_calib_mean_bpb"], r["context_bytes"], r["strength"], r["count_scale"]))
    base_cal = float(np.mean([
        bernoulli_bpb(1.0 / (1.0 + np.exp(-np.clip(data[n][1], -30, 30))),
                      np.unpackbits(data[n][0][:, None], axis=1))
        for n in CAL_PREFIXES
    ]))

    segment_results = {}
    for name in PANEL_PREFIXES:
        raw, z, mask = data[name]
        true = evaluate_with_cache(raw, z, mask, selected, cache)
        sign_vals = [evaluate_with_cache(raw, z, mask, selected, cache, "sign", s)["candidate_bpb"]
                     for s in control_seeds]
        mism_vals = [evaluate_with_cache(raw, z, mask, selected, cache, "mismatch", s)["candidate_bpb"]
                     for s in control_seeds]
        segment_results[name] = {
            **true,
            "sign_destroyed_control_bpb": float(np.mean(sign_vals)),
            "mismatched_context_control_bpb": float(np.mean(mism_vals)),
            "control_seeds": control_seeds,
        }

    panel_means = {}
    for panel in PANELS:
        rows = [segment_results[f"{panel}__{j}"] for j in (0, 1)]
        inc = float(np.mean([r["incumbent_bpb"] for r in rows]))
        cand = float(np.mean([r["candidate_bpb"] for r in rows]))
        sign = float(np.mean([r["sign_destroyed_control_bpb"] for r in rows]))
        mism = float(np.mean([r["mismatched_context_control_bpb"] for r in rows]))
        panel_means[panel] = {
            "incumbent_bpb": inc,
            "candidate_bpb": cand,
            "delta_bpb": cand - inc,
            "sign_destroyed_control_bpb": sign,
            "mismatched_context_control_bpb": mism,
            "delta_vs_sign_control": cand - sign,
            "delta_vs_mismatch_control": cand - mism,
            "beats_both_controls": bool(cand < sign and cand < mism),
            "coverage": float(np.mean([r["coverage"] for r in rows])),
            "mean_support_when_covered": float(np.mean([r["mean_support_when_covered"] for r in rows])),
            "useful_correction_fraction": float(np.mean([r["useful_correction_fraction"] for r in rows])),
        }
    promotion_gate = bool(
        panel_means["wiki_valid_clean"]["candidate_bpb"] < 1.10
        and all(v["delta_bpb"] <= 0.0 for v in panel_means.values())
        and all(v["beats_both_controls"] for v in panel_means.values())
    )
    report = {
        "status": "ONLINE_PREQUENTIAL_RESIDUAL_MEMORY_EVALUATION",
        "promotion_gate": promotion_gate,
        "protocol": {
            "memory_scope": "segment_local_online_within_stream",
            "external_source": None,
            "all_canonical_bytes_scored": True,
            "mask_rule": "(ex>=12)|(rss>0.05)",
            "calibration_segments": CAL_PREFIXES,
            "evaluation_panels": list(PANELS),
            "update_order": "score then observe target bit then update",
            "no_validation_source_consumed": True,
        },
        "device": a.device,
        "gpu_name": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None,
        "elapsed_seconds": time.time() - started,
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()) if a.device.startswith("cuda") else 0,
        "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved()) if a.device.startswith("cuda") else 0,
        "sscf_checkpoint_sha256": sha256(a.sscf_checkpoint),
        "base_checkpoint_sha256": sha256(a.base_checkpoint),
        "m2_sha256": sha256(a.m2_data),
        "train_sha256": sha256(a.wiki_train),
        "valid_sha256": sha256(a.wiki_valid),
        "dev_sha256": sha256(a.dev_file),
        "selected_config": selected,
        "train_calib_baseline_bpb": base_cal,
        "train_calib_gain_bpb": selected["train_calib_mean_bpb"] - base_cal,
        "calibration_grid": calibration,
        "panel_means": panel_means,
        "segments": segment_results,
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                   text=True, check=False).stdout.strip() or None,
        "promotion_note": "Evaluation only; no checkpoint or optimizer state was changed.",
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "selected_config": selected,
        "train_calib_baseline_bpb": base_cal,
        "train_calib_gain_bpb": report["train_calib_gain_bpb"],
        "promotion_gate": promotion_gate,
        "panel_means": panel_means,
        "out": str(a.out),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
