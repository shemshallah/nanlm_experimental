"""Audit and benchmark compute multipliers for the frozen SSCF unified model.

Runs the unchanged canonical implementation and the representation-reuse
engine on the twelve canonical 2KB segments, measures exactness, throughput,
tensor traffic models, and hidden-state/context redundancy, and reports cold
vs warm execution.  No model weights are modified or trained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch

from binarylm.compute_multiplier_reuse import (
    ComputeMultiplierEngine,
    CONTEXT_UNIQUE_OFFSETS,
    context_ids_from_shared_windows,
    estimate_dominant_gemm_flops,
    estimate_stage_bytes,
)
from binarylm.sscf_unified import (
    SSCFUnifiedSystem, build_standard_segments, SIGS,
)

PANELS = ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")
ALL_NAMES = ([f"train_calib__{j}" for j in range(4)]
             + [f"{p}__{j}" for p in PANELS for j in (0, 1)])


def _rss_kb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def _hwm_kb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def _score_segment(system, name, raw, bits, bundle):
    X = np.asarray(bundle[name + "__X"], dtype=np.float32)
    y = np.asarray(bundle[name + "__y"], dtype=np.float32)
    rawn = np.asarray(bundle[name + "__rawn"], dtype=np.float32)
    zb = np.asarray(bundle[name + "__zbase"], dtype=np.float32)
    ex = np.asarray(bundle[name + "__ex"], dtype=np.float32) if name + "__ex" in bundle else None
    rss = np.asarray(bundle[name + "__rss"], dtype=np.float32) if name + "__rss" in bundle else None
    mask = system.mask_from_evidence(ex, rss) if ex is not None and rss is not None else np.ones(len(y), dtype=np.float32)
    t0 = time.time()
    z = system.predict_bits(X, y, zb, rawn=rawn, mask=mask, wiki_bits=bits, use_wiki_expert=True)
    dt = time.time() - t0
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    bpb = float(-np.mean(np.log2(np.maximum(p, 1e-9)) * y
                         + np.log2(np.maximum(1 - p, 1e-9)) * (1 - y)) * 8)
    return z, bpb, dt


def _hidden_segment_stats(hf: np.ndarray):
    """Exact/quantized duplicate and adjacent-similarity stats for one hf."""
    hf = np.ascontiguousarray(hf, dtype=np.float32)
    L, D = hf.shape
    raw_bytes = hf.tobytes()
    row_nbytes = D * 4
    exact_hashes = []
    for i in range(L):
        exact_hashes.append(hashlib.blake2b(
            raw_bytes[i * row_nbytes:(i + 1) * row_nbytes], digest_size=8
        ).digest())
    q = np.clip(np.round(hf * 8.0), -127, 127).astype(np.int8).tobytes()
    quant_hashes = []
    for i in range(L):
        quant_hashes.append(hashlib.blake2b(
            q[i * D:(i + 1) * D], digest_size=8
        ).digest())
    norm = np.linalg.norm(hf, axis=1).astype(np.float64) + 1e-12
    cos = np.sum(hf[1:] * hf[:-1], axis=1) / (norm[1:] * norm[:-1])
    exact_adj = int(np.count_nonzero(np.all(hf[1:] == hf[:-1], axis=1)))
    return {
        "rows": int(L),
        "exact_unique_within": int(len(set(exact_hashes))),
        "quant_unique_within": int(len(set(quant_hashes))),
        "exact_adjacent_equal": exact_adj,
        "adjacent_cosine_mean": float(np.mean(cos)) if len(cos) else 0.0,
        "adjacent_cosine_median": float(np.median(cos)) if len(cos) else 0.0,
        "adjacent_cosine_p95": float(np.quantile(cos, 0.95)) if len(cos) else 0.0,
        "adjacent_cosine_min": float(np.min(cos)) if len(cos) else 0.0,
        "adjacent_frac_gt_099": float(np.mean(cos > 0.99)) if len(cos) else 0.0,
        "adjacent_frac_gt_0999": float(np.mean(cos > 0.999)) if len(cos) else 0.0,
        "exact_hashes": exact_hashes,
        "quant_hashes": quant_hashes,
    }


def _audit_contexts(raws):
    x = torch.from_numpy(np.stack(raws, 0).astype(np.int64))
    t0 = time.time()
    ids_reuse = context_ids_from_shared_windows(x[:, :-1])
    t_reuse = time.time() - t0
    t0 = time.time()
    from binarylm.sscf_unified import HashContextStream50M_v3
    ids_ref = HashContextStream50M_v3.context_ids(None, x[:, :-1])
    t_ref = time.time() - t0
    exact_equal = all(torch.equal(a, b) for a, b in zip(ids_reuse, ids_ref))
    sig_stats = {}
    total_ids = 0
    total_unique_global = 0
    total_unique_within = 0
    for si, (name, _, offs) in enumerate(SIGS):
        idx = ids_ref[si].reshape(len(raws), -1)
        flat = idx.reshape(-1)
        total = flat.numel()
        unique_global = int(torch.unique(flat).numel())
        per_seg_unique = [int(torch.unique(row).numel()) for row in idx]
        total_ids += total
        total_unique_global += unique_global
        total_unique_within += sum(per_seg_unique)
        sig_stats[name] = {
            "offsets": list(offs),
            "rows": int(total),
            "unique_global": unique_global,
            "within_segment_unique_mean": float(np.mean(per_seg_unique)),
            "global_repeat_fraction": float(1.0 - unique_global / max(1, total)),
            "within_repeat_fraction": float(1.0 - np.mean(per_seg_unique) / max(1, idx.shape[1])),
        }
    emb_row_bytes = 34 * 4
    return {
        "continuous_offsets_per_signature_total": int(sum(len(o) for _, _, o in SIGS)),
        "unique_offsets": [int(d) for d in CONTEXT_UNIQUE_OFFSETS],
        "offset_reuse_fraction": float(1.0 - len(CONTEXT_UNIQUE_OFFSETS) / sum(len(o) for _, _, o in SIGS)),
        "canonical_context_ids_seconds": float(t_ref),
        "reuse_context_ids_seconds": float(t_reuse),
        "context_ids_speedup": float(t_ref / max(t_reuse, 1e-12)),
        "context_ids_exact_equal": bool(exact_equal),
        "signature_stats": sig_stats,
        "context_table_gather_rows_total": int(total_ids),
        "context_table_gather_unique_global": int(total_unique_global),
        "context_table_gather_unique_within_sum": int(total_unique_within),
        "context_table_gather_repeat_fraction_global": float(1.0 - total_unique_global / max(1, total_ids)),
        "context_table_gather_bytes_baseline": int(total_ids * emb_row_bytes),
        "context_table_gather_bytes_unique_global": int(total_unique_global * emb_row_bytes),
        "byte_table_gather_rows_total": int(len(raws) * (len(raws[0]) - 1)),
        "byte_table_unique_global": int(torch.unique(torch.from_numpy(np.stack(raws)[:, :-1].reshape(-1))).numel()),
    }


_WORK_SYSTEM = None
_WORK_ENGINE = None
_WORK_RAWS = None


def _proc_init():
    global _WORK_ENGINE
    torch.set_num_threads(1)
    _WORK_ENGINE = ComputeMultiplierEngine(_WORK_SYSTEM)


def _proc_run(i):
    return _WORK_ENGINE.wiki_bit_logits_single(_WORK_RAWS[i])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m2-data", type=Path, required=True)
    ap.add_argument("--wiki-train", type=Path, required=True)
    ap.add_argument("--wiki-valid", type=Path, required=True)
    ap.add_argument("--dev-file", type=Path, required=True)
    ap.add_argument("--base-checkpoint", type=Path, required=True)
    ap.add_argument("--sscf-checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bounded-fusion-sample", type=int, default=2)
    args = ap.parse_args()

    for p in (args.m2_data, args.wiki_train, args.wiki_valid, args.dev_file,
              args.base_checkpoint, args.sscf_checkpoint):
        if not p.is_file():
            raise SystemExit(f"missing input: {p}")

    started = time.time()
    default_threads = torch.get_num_threads()
    load_t0 = time.time()
    system = SSCFUnifiedSystem(
        args.sscf_checkpoint, base_checkpoint=args.base_checkpoint,
        device="cpu", verbose=False,
    )
    load_seconds = time.time() - load_t0
    segments = build_standard_segments(args.wiki_train, args.wiki_valid, args.dev_file)
    raws = [np.asarray(segments[n], dtype=np.uint8).reshape(-1) for n in ALL_NAMES]
    bundle = np.load(args.m2_data, allow_pickle=False)
    T = len(raws[0])
    total_bits = len(raws) * T * 8
    assert all(len(r) == T for r in raws)

    torch.set_num_threads(default_threads)
    baseline_bits = {}
    baseline_bpb = {}
    baseline_forward_times = {}
    baseline_score_times = {}
    baseline_preds = {}
    for name, raw in zip(ALL_NAMES, raws):
        t0 = time.time()
        bits = system.wiki_bit_logits_from_segment(raw)
        dt = time.time() - t0
        baseline_bits[name] = np.asarray(bits, dtype=np.float32)
        baseline_forward_times[name] = dt
        z, bpb, sd = _score_segment(system, name, raw, baseline_bits[name], bundle)
        baseline_preds[name] = z
        baseline_bpb[name] = bpb
        baseline_score_times[name] = sd
    baseline_forward_total = float(sum(baseline_forward_times.values()))
    baseline_score_total = float(sum(baseline_score_times.values()))
    baseline_e2e = baseline_forward_total + baseline_score_total
    rss_baseline = _rss_kb()

    context_audit = _audit_contexts(raws)

    # Short alternating paired microbenchmark to reduce thermal/order bias.
    paired_raws = raws[:2]
    paired_times = {"baseline_default_threads": [], "baseline_thread1": [],
                    "reuse_engine_thread1": []}
    paired_outputs = {"baseline_default_threads": [], "baseline_thread1": [],
                      "reuse_engine_thread1": []}
    torch.set_num_threads(1)
    paired_engine = ComputeMultiplierEngine(system, parallel_wiki_experts=True)
    try:
        for _round in range(2):
            for mode in ("baseline_default_threads", "baseline_thread1", "reuse_engine_thread1"):
                t0 = time.time()
                if mode == "baseline_default_threads":
                    torch.set_num_threads(default_threads)
                    outs = [system.wiki_bit_logits_from_segment(r) for r in paired_raws]
                elif mode == "baseline_thread1":
                    torch.set_num_threads(1)
                    outs = [system.wiki_bit_logits_from_segment(r) for r in paired_raws]
                else:
                    torch.set_num_threads(1)
                    outs = [paired_engine.wiki_bit_logits_single(r) for r in paired_raws]
                paired_times[mode].append(float((time.time() - t0) / len(paired_raws)))
                if not paired_outputs[mode]:
                    paired_outputs[mode] = [np.asarray(o, np.float32) for o in outs]
    finally:
        paired_engine.close()
    paired = {}
    for mode, vals in paired_times.items():
        paired[mode] = {
            "per_segment_seconds_runs": vals,
            "per_segment_seconds_min": float(min(vals)),
            "per_segment_seconds_median": float(np.median(vals)),
        }
    paired["engine_vs_baseline_default_min_speedup"] = (
        paired["baseline_default_threads"]["per_segment_seconds_min"]
        / paired["reuse_engine_thread1"]["per_segment_seconds_min"]
    )
    paired["engine_vs_baseline_thread1_min_speedup"] = (
        paired["baseline_thread1"]["per_segment_seconds_min"]
        / paired["reuse_engine_thread1"]["per_segment_seconds_min"]
    )
    paired["baseline_thread1_vs_default_min_speedup"] = (
        paired["baseline_default_threads"]["per_segment_seconds_min"]
        / paired["baseline_thread1"]["per_segment_seconds_min"]
    )
    paired["engine_exact_equal_vs_baseline_default"] = bool(all(
        np.array_equal(a, b)
        for a, b in zip(paired_outputs["reuse_engine_thread1"], paired_outputs["baseline_default_threads"])
    ))
    paired["engine_exact_equal_vs_baseline_thread1"] = bool(all(
        np.array_equal(a, b)
        for a, b in zip(paired_outputs["reuse_engine_thread1"], paired_outputs["baseline_thread1"])
    ))
    paired["engine_max_abs_diff_vs_baseline_default"] = float(max(
        np.max(np.abs(a - b))
        for a, b in zip(paired_outputs["reuse_engine_thread1"], paired_outputs["baseline_default_threads"])
    ))
    paired["engine_max_abs_diff_vs_baseline_thread1"] = float(max(
        np.max(np.abs(a - b))
        for a, b in zip(paired_outputs["reuse_engine_thread1"], paired_outputs["baseline_thread1"])
    ))

    engine = ComputeMultiplierEngine(system, parallel_wiki_experts=True)
    reuse_bits = {}
    reuse_forward_times = {}
    hidden_stats = []
    hf_t0 = time.time()
    try:
        for name, raw in zip(ALL_NAMES, raws):
            t0 = time.time()
            bits, hf = engine.wiki_bit_logits_single(raw, return_hidden=True)
            dt = time.time() - t0
            reuse_forward_times[name] = dt
            reuse_bits[name] = np.asarray(bits, dtype=np.float32)
            hidden_stats.append(_hidden_segment_stats(hf))
    finally:
        engine.close()
    hidden_audit_seconds = time.time() - hf_t0
    reuse_forward_total = float(sum(reuse_forward_times.values()))
    hidden_stats_seconds = max(0.0, hidden_audit_seconds - reuse_forward_total)
    reuse_bpb = {}
    reuse_preds = {}
    reuse_score_times = {}
    for name, raw in zip(ALL_NAMES, raws):
        z, bpb, sd = _score_segment(system, name, raw, reuse_bits[name], bundle)
        reuse_preds[name] = z
        reuse_bpb[name] = bpb
        reuse_score_times[name] = sd
    reuse_score_total = float(sum(reuse_score_times.values()))
    reuse_e2e = reuse_forward_total + reuse_score_total

    parallel_report = {"available": False}
    if args.workers > 1 and "fork" in mp.get_all_start_methods():
        global _WORK_SYSTEM, _WORK_RAWS
        _WORK_SYSTEM = system
        _WORK_RAWS = raws
        ctx = mp.get_context("fork")
        pool_t0 = time.time()
        pool = ctx.Pool(args.workers, initializer=_proc_init)
        cold_t0 = time.time()
        p_cold = pool.map(_proc_run, list(range(len(raws))), chunksize=1)
        cold_seconds = time.time() - cold_t0
        cold_total_seconds = time.time() - pool_t0
        warm_t0 = time.time()
        p_warm = pool.map(_proc_run, list(range(len(raws))), chunksize=1)
        warm_seconds = time.time() - warm_t0
        pool.close()
        pool.join()
        maxdiff_cold = max(float(np.max(np.abs(np.asarray(a, np.float32) - baseline_bits[n])))
                           for a, n in zip(p_cold, ALL_NAMES))
        maxdiff_warm = max(float(np.max(np.abs(np.asarray(a, np.float32) - baseline_bits[n])))
                           for a, n in zip(p_warm, ALL_NAMES))
        exact_cold = all(np.array_equal(np.asarray(a, np.float32), baseline_bits[n])
                         for a, n in zip(p_cold, ALL_NAMES))
        exact_warm = all(np.array_equal(np.asarray(a, np.float32), baseline_bits[n])
                         for a, n in zip(p_warm, ALL_NAMES))
        p_bpb = {}
        p_score = 0.0
        for n, a in zip(ALL_NAMES, p_warm):
            _, bpb_p, sd = _score_segment(system, n, segments[n], np.asarray(a, np.float32), bundle)
            p_bpb[n] = bpb_p
            p_score += sd
        parallel_report = {
            "available": True,
            "workers": int(args.workers),
            "cold_pool_startup_plus_pass_seconds": float(cold_total_seconds),
            "cold_pass_seconds": float(cold_seconds),
            "warm_pass_seconds": float(warm_seconds),
            "max_abs_bit_logit_diff_cold_vs_default": maxdiff_cold,
            "max_abs_bit_logit_diff_warm_vs_default": maxdiff_warm,
            "exact_equal_cold_vs_default": bool(exact_cold),
            "exact_equal_warm_vs_default": bool(exact_warm),
            "score_seconds_total": float(p_score),
            "max_abs_segment_bpb_diff_vs_default": float(max(abs(p_bpb[n] - baseline_bpb[n]) for n in ALL_NAMES)),
            "panel_bpb": {
                p: float(np.mean([p_bpb[f"{p}__{j}"] for j in (0, 1)])) for p in PANELS
            },
        }

    bounded_report = {"sample_segments": 0}
    sample_n = max(0, min(args.bounded_fusion_sample, len(raws)))
    if sample_n:
        torch.set_num_threads(1)
        b_engine = ComputeMultiplierEngine(
            system, fuse_wiki_conv=True, fuse_base_head=True
        )
        max_bit_diff = 0.0
        max_bpb_diff = 0.0
        sample_times = []
        sample_names = ALL_NAMES[:sample_n]
        try:
            for name in sample_names:
                i = ALL_NAMES.index(name)
                raw = raws[i]
                t0 = time.time()
                bits = np.asarray(b_engine.wiki_bit_logits_single(raw), dtype=np.float32)
                sample_times.append(time.time() - t0)
                max_bit_diff = max(max_bit_diff, float(np.max(np.abs(bits - baseline_bits[name]))))
                _, bpb_f, _ = _score_segment(system, name, raw, bits, bundle)
                max_bpb_diff = max(max_bpb_diff, abs(bpb_f - baseline_bpb[name]))
        finally:
            b_engine.close()
        bounded_report = {
            "sample_segments": int(sample_n),
            "sample_names": sample_names,
            "mode": "fused_wiki_conv + fused_base_head",
            "max_abs_wiki_bit_logit_diff": max_bit_diff,
            "max_abs_segment_bpb_diff": max_bpb_diff,
            "sample_forward_seconds": [float(x) for x in sample_times],
        }

    all_exact = set(); all_quant = set()
    total_rows = 0; exact_dup_within = 0; quant_dup_within = 0; adj_exact = 0
    for s in hidden_stats:
        total_rows += s["rows"]
        exact_dup_within += s["rows"] - s["exact_unique_within"]
        quant_dup_within += s["rows"] - s["quant_unique_within"]
        adj_exact += s["exact_adjacent_equal"]
        all_exact.update(s["exact_hashes"]); all_quant.update(s["quant_hashes"])
    hidden_audit = {
        "segments": len(hidden_stats),
        "rows_total": int(total_rows),
        "exact_unique_global": int(len(all_exact)),
        "exact_duplicate_fraction_global": float(1.0 - len(all_exact) / max(1, total_rows)),
        "exact_duplicate_rows_within_segments": int(exact_dup_within),
        "quantized_round_hf_times_8_unique_global": int(len(all_quant)),
        "quantized_duplicate_fraction_global": float(1.0 - len(all_quant) / max(1, total_rows)),
        "quantized_duplicate_rows_within_segments": int(quant_dup_within),
        "exact_adjacent_equal_pairs": int(adj_exact),
        "adjacent_cosine_mean": float(np.mean([s["adjacent_cosine_mean"] for s in hidden_stats])),
        "adjacent_cosine_median": float(np.median([s["adjacent_cosine_median"] for s in hidden_stats])),
        "adjacent_cosine_p95_mean": float(np.mean([s["adjacent_cosine_p95"] for s in hidden_stats])),
        "adjacent_frac_gt_099_mean": float(np.mean([s["adjacent_frac_gt_099"] for s in hidden_stats])),
        "adjacent_frac_gt_0999_mean": float(np.mean([s["adjacent_frac_gt_0999"] for s in hidden_stats])),
        "hidden_stats_seconds": hidden_stats_seconds,
    }

    max_wiki_diff = max(float(np.max(np.abs(reuse_bits[n] - baseline_bits[n])))
                        for n in ALL_NAMES)
    exact_equal_bits = all(np.array_equal(reuse_bits[n], baseline_bits[n]) for n in ALL_NAMES)
    max_pred_diff = max(float(np.max(np.abs(reuse_preds[n] - baseline_preds[n])))
                        for n in ALL_NAMES)
    max_bpb_diff = max(abs(reuse_bpb[n] - baseline_bpb[n]) for n in ALL_NAMES)
    panel_means = {}
    for p in PANELS:
        ns = [f"{p}__0", f"{p}__1"]
        panel_means[p] = {
            "baseline_bpb": float(np.mean([baseline_bpb[n] for n in ns])),
            "reuse_bpb": float(np.mean([reuse_bpb[n] for n in ns])),
            "delta_bpb": float(np.mean([reuse_bpb[n] - baseline_bpb[n] for n in ns])),
        }

    flops = estimate_dominant_gemm_flops(T)
    total_flops = flops["total"] * len(raws)
    stage_bytes = estimate_stage_bytes(T, len(raws))
    baseline_bits_s = total_bits / baseline_e2e
    reuse_bits_s = total_bits / reuse_e2e
    parallel_cold_e2e = (parallel_report.get("cold_pool_startup_plus_pass_seconds", 0.0)
                         + baseline_score_total)
    parallel_warm_e2e = (parallel_report.get("warm_pass_seconds", 0.0)
                         + baseline_score_total)
    report = {
        "status": "COMPUTE_MULTIPLIER_REUSE_AUDIT_COMPLETE",
        "device": "cpu",
        "torch_version": torch.__version__,
        "torch_default_threads": int(default_threads),
        "model_load_seconds": float(load_seconds),
        "segments": len(raws),
        "bits_per_segment": int(T * 8),
        "total_predicted_bits": int(total_bits),
        "baseline_unchanged": {
            "forward_seconds_total": baseline_forward_total,
            "forward_seconds_mean": baseline_forward_total / len(raws),
            "score_seconds_total": baseline_score_total,
            "end_to_end_seconds_warm_model": baseline_e2e,
            "end_to_end_seconds_cold_model_load": load_seconds + baseline_e2e,
            "bits_per_second_warm_model": baseline_bits_s,
            "bits_per_second_cold_model_load": total_bits / (load_seconds + baseline_e2e),
            "estimated_gflops_per_second": total_flops / baseline_e2e / 1e9,
            "rss_after_pass_kb": rss_baseline,
        },
        "paired_microbenchmark": paired,
        "reuse_engine_exact_sequential_thread1": {
            "forward_seconds_total": reuse_forward_total,
            "forward_seconds_mean": reuse_forward_total / len(raws),
            "score_seconds_total": reuse_score_total,
            "end_to_end_seconds_warm_model": reuse_e2e,
            "end_to_end_seconds_cold_model_load": load_seconds + reuse_e2e,
            "bits_per_second_warm_model": reuse_bits_s,
            "bits_per_second_cold_model_load": total_bits / (load_seconds + reuse_e2e),
            "estimated_gflops_per_second": total_flops / reuse_e2e / 1e9,
            "speedup_vs_baseline_default_threads_warm": baseline_e2e / reuse_e2e,
            "speedup_vs_baseline_default_threads_cold": (load_seconds + baseline_e2e) / (load_seconds + reuse_e2e),
            "paired_speedup_vs_baseline_default_min": paired["engine_vs_baseline_default_min_speedup"],
            "paired_speedup_vs_baseline_thread1_min": paired["engine_vs_baseline_thread1_min_speedup"],
            "rss_after_pass_kb": _rss_kb(),
        },
        "reuse_engine_exact_parallel": {
            **parallel_report,
            "end_to_end_seconds_cold_pool": parallel_cold_e2e,
            "end_to_end_seconds_warm_pool": parallel_warm_e2e,
            "bits_per_second_cold_pool": (
                total_bits / parallel_cold_e2e if parallel_report.get("available") else None
            ),
            "bits_per_second_warm_pool": (
                total_bits / parallel_warm_e2e if parallel_report.get("available") else None
            ),
            "speedup_vs_baseline_default_threads_warm": (
                baseline_e2e / parallel_warm_e2e if parallel_report.get("available") else None
            ),
            "speedup_vs_baseline_default_threads_cold_model": (
                (load_seconds + baseline_e2e) / (load_seconds + parallel_cold_e2e)
                if parallel_report.get("available") else None
            ),
            "estimated_gflops_per_second_warm_pool": (
                total_flops / parallel_warm_e2e / 1e9 if parallel_report.get("available") else None
            ),
            "paired_baseline_default_12seg_projected_seconds": paired["baseline_default_threads"]["per_segment_seconds_min"] * len(raws),
            "parallel_warm_vs_paired_baseline_default_projected_speedup": (
                (paired["baseline_default_threads"]["per_segment_seconds_min"] * len(raws) + baseline_score_total)
                / parallel_warm_e2e if parallel_report.get("available") else None
            ),
            "rss_after_pool_kb": _rss_kb(),
        },
        "exactness": {
            "sequential_exact_equal_bit_logits_vs_default": bool(exact_equal_bits),
            "sequential_max_abs_wiki_bit_logit_diff_vs_default": max_wiki_diff,
            "sequential_max_abs_final_logit_diff_vs_default": max_pred_diff,
            "sequential_max_abs_segment_bpb_diff_vs_default": max_bpb_diff,
            "panel_means": panel_means,
            "bounded_fusion_sample": bounded_report,
        },
        "context_hash_and_window_audit": context_audit,
        "hidden_state_and_activation_audit": hidden_audit,
        "work_and_traffic_model": {
            "dominant_gemm_flops_per_segment": flops,
            "dominant_gemm_flops_total": int(total_flops),
            "tensor_stage_bytes": stage_bytes,
            "note": ("Analytic tensor-read/write model for reusable stages; "
                     "not a hardware performance-counter measurement. "
                     "Process workers share frozen model pages via fork/COW."),
        },
        "definitions": {
            "cold_model_load": "includes SSCFUnifiedSystem checkpoint load time",
            "warm_model": "model weights already loaded; excludes load time",
            "cold_pool": "fresh fork pool startup included; stream caches empty",
            "warm_pool": "second pass on the same live worker pool (no result memoization)",
        },
        "elapsed_seconds_reported_tools": time.time() - started,
        "peak_rss_kb": _hwm_kb(),
        "warning": "Research audit only; canonical model/checkpoint unmodified.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "status": report["status"],
        "model_load_seconds": report["model_load_seconds"],
        "baseline": report["baseline_unchanged"],
        "paired_microbenchmark": report["paired_microbenchmark"],
        "reuse_sequential": report["reuse_engine_exact_sequential_thread1"],
        "reuse_parallel": report["reuse_engine_exact_parallel"],
        "exactness": report["exactness"],
        "context_audit": {
            k: v for k, v in context_audit.items() if k != "signature_stats"
        },
        "hidden_audit": hidden_audit,
        "out": str(args.out),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
