"""Canonical-checkpoint validation of concurrent full-engine inference.

Fails closed on any bitwise mismatch between serial and concurrent outputs.
Tests both thread-pool concurrency (the original synthetic gate transport) and
fork-process concurrency (copy-on-write shared frozen pages), verifies exact
canonical bit logits, all four BPB panels, and before/after checkpoint
fingerprints.  Read-only: no weights or source files are modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from binarylm.sscf_unified import SSCFUnifiedSystem, build_standard_segments
from binarylm.compute_multiplier_reuse import ComputeMultiplierEngine
from binarylm.nan_mx_scheduler import SegmentWorkScheduler

PANELS = ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")
NAMES = ([f"train_calib__{i}" for i in range(4)]
         + [f"{p}__{j}" for p in PANELS for j in (0, 1)])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(path: Path):
    p = Path(path)
    return {"path": str(p), "size": int(p.stat().st_size),
            "mtime_ns": int(p.stat().st_mtime_ns), "sha256": sha256_file(p)}


def robust_max_abs(a: np.ndarray, b: np.ndarray):
    d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))
    finite = d[np.isfinite(d)]
    return {
        "equal": bool(np.array_equal(a, b)),
        "nan_or_inf_count": int(np.size(d) - finite.size),
        "max_abs_finite_difference": float(finite.max()) if finite.size else None,
    }


def score_segment(system, name, raw, bits, bundle):
    X = np.asarray(bundle[name + "__X"], dtype=np.float32)
    y = np.asarray(bundle[name + "__y"], dtype=np.float32)
    rawn = np.asarray(bundle[name + "__rawn"], dtype=np.float32)
    zb = np.asarray(bundle[name + "__zbase"], dtype=np.float32)
    ex = np.asarray(bundle[name + "__ex"], dtype=np.float32) if name + "__ex" in bundle else None
    rss = np.asarray(bundle[name + "__rss"], dtype=np.float32) if name + "__rss" in bundle else None
    mask = (system.mask_from_evidence(ex, rss) if ex is not None and rss is not None
            else np.ones(len(y), dtype=np.float32))
    z = system.predict_bits(X, y, zb, rawn=rawn, mask=mask,
                            wiki_bits=bits, use_wiki_expert=True)
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    bpb = float(-np.mean(np.log2(np.maximum(p, 1e-9)) * y
                         + np.log2(np.maximum(1.0 - p, 1e-9)) * (1.0 - y)) * 8.0)
    return np.asarray(z, dtype=np.float32), bpb


def panel_means(bpbs):
    return {
        p: float(np.mean([bpbs[f"{p}__{j}"] for j in (0, 1)]))
        for p in PANELS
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
    ap.add_argument("--sscf-source", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", default="4")
    ap.add_argument("--thread-repeats", type=int, default=5)
    args = ap.parse_args()
    sscf_source = (args.sscf_source or
                   Path(__file__).resolve().parents[1] / "binarylm" / "sscf_unified.py")
    for p in (args.m2_data, args.wiki_train, args.wiki_valid, args.dev_file,
              args.base_checkpoint, args.sscf_checkpoint, sscf_source):
        if not Path(p).is_file():
            raise SystemExit(f"missing input: {p}")
    workers = [int(x) for x in args.workers.split(",")]
    if not workers or any(w < 1 for w in workers) or args.thread_repeats < 1:
        raise SystemExit("workers and thread-repeats must be positive integers")

    started = time.time()
    fingerprint_paths = {
        "sscf_checkpoint": args.sscf_checkpoint,
        "sscf_source": sscf_source,
        "base_checkpoint": args.base_checkpoint,
    }
    before = {k: fingerprint(v) for k, v in fingerprint_paths.items()}

    load_t0 = time.time()
    system = SSCFUnifiedSystem(
        args.sscf_checkpoint, base_checkpoint=args.base_checkpoint,
        device="cpu", verbose=False,
    )
    load_seconds = time.time() - load_t0
    segments = build_standard_segments(args.wiki_train, args.wiki_valid, args.dev_file)
    raws = [np.asarray(segments[n], dtype=np.uint8).reshape(-1) for n in NAMES]
    bundle = np.load(args.m2_data, allow_pickle=False)
    total_bits = sum(len(r) * 8 for r in raws)
    torch.set_num_threads(1)

    # Authoritative unchanged canonical implementation.
    base_t0 = time.time()
    baseline_bits = {}
    for n, raw in zip(NAMES, raws):
        baseline_bits[n] = np.asarray(system.wiki_bit_logits_from_segment(raw), dtype=np.float32)
    baseline_seconds = time.time() - base_t0
    baseline_bpbs = {}
    baseline_preds = {}
    for n, raw in zip(NAMES, raws):
        z, bpb = score_segment(system, n, raw, baseline_bits[n], bundle)
        baseline_preds[n] = z
        baseline_bpbs[n] = bpb
    baseline_panels = panel_means(baseline_bpbs)

    # Serial reuse-engine oracle.
    engine = ComputeMultiplierEngine(system)
    serial_t0 = time.time()
    serial_bits = {}
    for n, raw in zip(NAMES, raws):
        serial_bits[n] = np.asarray(engine.wiki_bit_logits_single(raw), dtype=np.float32)
    serial_seconds = time.time() - serial_t0
    serial_bpbs = {}
    serial_preds = {}
    for n, raw in zip(NAMES, raws):
        z, bpb = score_segment(system, n, raw, serial_bits[n], bundle)
        serial_preds[n] = z
        serial_bpbs[n] = bpb
    serial_panels = panel_means(serial_bpbs)
    serial_vs_baseline = {
        n: robust_max_abs(serial_bits[n], baseline_bits[n]) for n in NAMES
    }
    serial_pred_vs_baseline = {
        n: robust_max_abs(serial_preds[n], baseline_preds[n]) for n in NAMES
    }

    # Thread-pool transport (original synthetic gate transport).  Repeated
    # passes are used because canonical weights expose an intermittent race;
    # one pass is not sufficient to establish thread safety.
    thread_report = {}
    def run_thread(i):
        return engine.wiki_bit_logits_single(raws[i])
    for w in workers:
        attempts = []
        overall_exact = True
        for attempt in range(args.thread_repeats):
            t0 = time.time()
            with ThreadPoolExecutor(max_workers=w) as pool:
                outs = list(pool.map(run_thread, range(len(raws))))
            dt = time.time() - t0
            checks = [robust_max_abs(outs[i], serial_bits[NAMES[i]])
                      for i in range(len(raws))]
            exact = all(c["equal"] for c in checks)
            attempts.append({
                "attempt": attempt,
                "exact_equal_to_serial": bool(exact),
                "mismatch_segments": [NAMES[i] for i, c in enumerate(checks) if not c["equal"]],
                "max_abs_finite_difference": max(
                    (c["max_abs_finite_difference"] for c in checks
                     if c["max_abs_finite_difference"] is not None), default=0.0
                ),
                "nan_or_inf_count": int(sum(c["nan_or_inf_count"] for c in checks)),
                "batch_seconds": float(dt),
            })
            if not exact:
                overall_exact = False
                break
        durations = [x["batch_seconds"] for x in attempts]
        thread_report[str(w)] = {
            "attempts": attempts,
            "attempts_run": len(attempts),
            "exact_equal_to_serial_all_attempts": bool(overall_exact),
            "fail_closed": bool(overall_exact),
            "median_batch_seconds": float(np.median(durations)),
            "segments_per_second": float(len(raws) / np.median(durations)),
            "max_abs_finite_difference": max(
                x["max_abs_finite_difference"] for x in attempts
            ),
            "nan_or_inf_count": int(sum(x["nan_or_inf_count"] for x in attempts)),
        }
    engine.close()

    # Fork-process transport: read-only model pages shared COW.
    process_report = {}
    if "fork" in mp.get_all_start_methods():
        global _WORK_SYSTEM, _WORK_RAWS
        _WORK_SYSTEM = system
        _WORK_RAWS = raws
        ctx = mp.get_context("fork")
        for w in workers:
            pool_t0 = time.time()
            pool = ctx.Pool(w, initializer=_proc_init)
            startup_seconds = time.time() - pool_t0
            cold_t0 = time.time()
            p_cold = pool.map(_proc_run, list(range(len(raws))), chunksize=1)
            cold_map_seconds = time.time() - cold_t0
            warm_t0 = time.time()
            p_warm = pool.map(_proc_run, list(range(len(raws))), chunksize=1)
            warm_map_seconds = time.time() - warm_t0
            close_t0 = time.time()
            pool.close(); pool.join()
            close_seconds = time.time() - close_t0
            cold_total_seconds = startup_seconds + cold_map_seconds + close_seconds
            checks_cold = [robust_max_abs(p_cold[i], serial_bits[NAMES[i]])
                           for i in range(len(raws))]
            checks_warm = [robust_max_abs(p_warm[i], serial_bits[NAMES[i]])
                           for i in range(len(raws))]
            cold_bpbs = {}
            cold_preds = {}
            for n, raw, bits in zip(NAMES, raws, p_cold):
                z, bpb = score_segment(system, n, raw, np.asarray(bits, np.float32), bundle)
                cold_preds[n] = z
                cold_bpbs[n] = bpb
            panels = panel_means(cold_bpbs)
            panel_deltas = {p: float(panels[p] - baseline_panels[p]) for p in PANELS}
            serial_panel_deltas = {p: float(panels[p] - serial_panels[p]) for p in PANELS}
            exact_cold = all(c["equal"] for c in checks_cold)
            exact_warm = all(c["equal"] for c in checks_warm)
            same_cold_warm = all(np.array_equal(np.asarray(a), np.asarray(b))
                                 for a, b in zip(p_cold, p_warm))
            panel_pred_diff = max(
                robust_max_abs(cold_preds[n], serial_preds[n])["max_abs_finite_difference"] or 0.0
                for n in NAMES
            )
            process_report[str(w)] = {
                "startup_seconds": float(startup_seconds),
                "cold_map_seconds": float(cold_map_seconds),
                "close_seconds": float(close_seconds),
                "cold_total_seconds": float(cold_total_seconds),
                "warm_map_seconds": float(warm_map_seconds),
                "segments_per_second_cold": float(len(raws) / cold_total_seconds),
                "segments_per_second_warm": float(len(raws) / warm_map_seconds),
                "bits_per_second_cold": float(total_bits / cold_total_seconds),
                "bits_per_second_warm": float(total_bits / warm_map_seconds),
                "speedup_vs_serial_engine_cold": float(serial_seconds / cold_total_seconds),
                "speedup_vs_serial_engine_warm": float(serial_seconds / warm_map_seconds),
                "exact_equal_cold": bool(exact_cold),
                "exact_equal_warm": bool(exact_warm),
                "cold_warm_exact_equal": bool(same_cold_warm),
                "max_abs_finite_difference_cold": max(
                    (c["max_abs_finite_difference"] for c in checks_cold
                     if c["max_abs_finite_difference"] is not None), default=0.0
                ),
                "max_abs_finite_difference_warm": max(
                    (c["max_abs_finite_difference"] for c in checks_warm
                     if c["max_abs_finite_difference"] is not None), default=0.0
                ),
                "nan_or_inf_count": int(sum(c["nan_or_inf_count"] for c in checks_cold)
                                        + sum(c["nan_or_inf_count"] for c in checks_warm)),
                "panel_bpb": panels,
                "panel_bpb_delta_vs_canonical_baseline": panel_deltas,
                "panel_bpb_delta_vs_serial_engine": serial_panel_deltas,
                "max_abs_final_logit_difference_vs_serial_engine": float(panel_pred_diff),
                "fail_closed": bool(exact_cold and exact_warm and same_cold_warm),
            }
    else:
        process_report = {"available": False}

    # Safe scheduler API (fork-process COW transport) on the same canonical
    # segments, including scheduler construction/teardown overhead.
    scheduler_report = {}
    if "fork" in mp.get_all_start_methods():
        sched_engine = ComputeMultiplierEngine(system)
        for w in workers:
            scheduler = SegmentWorkScheduler(sched_engine, workers=w)
            cold_t0 = time.time()
            s_cold = scheduler.run_many(raws)
            cold_seconds = time.time() - cold_t0
            warm_t0 = time.time()
            s_warm = scheduler.run_many(raws)
            warm_seconds = time.time() - warm_t0
            close_t0 = time.time()
            scheduler.close()
            close_seconds = time.time() - close_t0
            checks_cold = [robust_max_abs(s_cold[i], serial_bits[NAMES[i]])
                           for i in range(len(raws))]
            checks_warm = [robust_max_abs(s_warm[i], serial_bits[NAMES[i]])
                           for i in range(len(raws))]
            exact_cold = all(c["equal"] for c in checks_cold)
            exact_warm = all(c["equal"] for c in checks_warm)
            same_cold_warm = all(np.array_equal(np.asarray(a), np.asarray(b))
                                 for a, b in zip(s_cold, s_warm))
            sched_bpbs = {}
            sched_preds = {}
            for n, raw, bits in zip(NAMES, raws, s_cold):
                z, bpb = score_segment(system, n, raw, np.asarray(bits, np.float32), bundle)
                sched_preds[n] = z
                sched_bpbs[n] = bpb
            panels = panel_means(sched_bpbs)
            scheduler_report[str(w)] = {
                "cold_total_seconds_including_scheduler_construction": float(cold_seconds),
                "warm_run_many_seconds": float(warm_seconds),
                "close_seconds": float(close_seconds),
                "segments_per_second_cold": float(len(raws) / cold_seconds),
                "segments_per_second_warm": float(len(raws) / warm_seconds),
                "bits_per_second_warm": float(total_bits / warm_seconds),
                "speedup_vs_serial_engine_cold": float(serial_seconds / cold_seconds),
                "speedup_vs_serial_engine_warm": float(serial_seconds / warm_seconds),
                "exact_equal_cold": bool(exact_cold),
                "exact_equal_warm": bool(exact_warm),
                "cold_warm_exact_equal": bool(same_cold_warm),
                "max_abs_finite_difference_cold": max(
                    (c["max_abs_finite_difference"] for c in checks_cold
                     if c["max_abs_finite_difference"] is not None), default=0.0
                ),
                "max_abs_finite_difference_warm": max(
                    (c["max_abs_finite_difference"] for c in checks_warm
                     if c["max_abs_finite_difference"] is not None), default=0.0
                ),
                "nan_or_inf_count": int(sum(c["nan_or_inf_count"] for c in checks_cold)
                                        + sum(c["nan_or_inf_count"] for c in checks_warm)),
                "panel_bpb": panels,
                "panel_bpb_delta_vs_canonical_baseline": {
                    p: float(panels[p] - baseline_panels[p]) for p in PANELS
                },
                "max_abs_final_logit_difference_vs_serial_engine": float(max(
                    robust_max_abs(sched_preds[n], serial_preds[n])["max_abs_finite_difference"] or 0.0
                    for n in NAMES
                )),
                "fail_closed": bool(exact_cold and exact_warm and same_cold_warm),
            }
        sched_engine.close()
    else:
        scheduler_report = {"available": False}

    # Exact repeated-segment cache layer (opt-in, explicit model token).
    cache_report = {}
    if "fork" in mp.get_all_start_methods():
        cache_engine = ComputeMultiplierEngine(system)
        cache_token = "|".join(f"{k}:{before[k]['sha256']}"
                               for k in sorted(before))
        cached_scheduler = SegmentWorkScheduler(
            cache_engine, workers=workers[-1], cache_enabled=True,
            cache_token=cache_token,
        )
        cache_cold_t0 = time.time()
        cache_cold = cached_scheduler.run_many(raws)
        cache_cold_seconds = time.time() - cache_cold_t0
        cache_stats_after_cold = cached_scheduler.cache_stats()
        cache_warm_t0 = time.time()
        cache_warm = cached_scheduler.run_many(raws)
        cache_warm_seconds = time.time() - cache_warm_t0
        cache_stats_after_warm = cached_scheduler.cache_stats()
        cache_close_t0 = time.time()
        cached_scheduler.close()
        cache_close_seconds = time.time() - cache_close_t0
        # Fresh scheduler instance in the same process reuses the process-wide
        # exact cache for the same token; worker processes stay unstarted.
        fresh_t0 = time.time()
        fresh_scheduler = SegmentWorkScheduler(
            cache_engine, workers=workers[-1], cache_enabled=True,
            cache_token=cache_token,
        )
        cache_fresh = fresh_scheduler.run_many(raws)
        fresh_seconds = time.time() - fresh_t0
        cache_stats_fresh = fresh_scheduler.cache_stats()
        fresh_pool_created = fresh_scheduler._pool is not None
        fresh_scheduler.close()
        checks_cached_fresh = [robust_max_abs(cache_fresh[i], serial_bits[NAMES[i]])
                               for i in range(len(raws))]
        checks_cached = [robust_max_abs(cache_cold[i], serial_bits[NAMES[i]])
                         for i in range(len(raws))]
        checks_cached_warm = [robust_max_abs(cache_warm[i], serial_bits[NAMES[i]])
                              for i in range(len(raws))]
        cached_bpbs = {}
        cached_preds = {}
        for n, raw, bits in zip(NAMES, raws, cache_cold):
            z, bpb = score_segment(system, n, raw, np.asarray(bits, np.float32), bundle)
            cached_preds[n] = z
            cached_bpbs[n] = bpb
        cached_panels = panel_means(cached_bpbs)
        cache_report = {
            "cache_token_sha256_digest_basis": "sorted checkpoint/source fingerprints",
            "cold_total_seconds_including_scheduler_construction": float(cache_cold_seconds),
            "warm_repeat_seconds": float(cache_warm_seconds),
            "close_seconds": float(cache_close_seconds),
            "cold_segments_per_second": float(len(raws) / cache_cold_seconds),
            "warm_repeat_segments_per_second": float(len(raws) / cache_warm_seconds),
            "warm_repeat_bits_per_second": float(total_bits / cache_warm_seconds),
            "speedup_warm_repeat_vs_serial_engine": float(serial_seconds / cache_warm_seconds),
            "speedup_warm_repeat_vs_cold_cache_scheduler": float(cache_cold_seconds / cache_warm_seconds),
            "fresh_scheduler_cached_pass_seconds": float(fresh_seconds),
            "speedup_fresh_scheduler_cached_pass_vs_serial_engine": float(
                serial_seconds / fresh_seconds
            ),
            "fresh_scheduler_worker_pool_created": bool(fresh_pool_created),
            "cache_stats_after_cold": cache_stats_after_cold,
            "cache_stats_after_warm": cache_stats_after_warm,
            "cache_stats_fresh_scheduler": cache_stats_fresh,
            "exact_equal_cold": all(c["equal"] for c in checks_cached),
            "exact_equal_warm": all(c["equal"] for c in checks_cached_warm),
            "fresh_scheduler_exact_equal": all(c["equal"] for c in checks_cached_fresh),
            "warm_cold_equal": all(np.array_equal(np.asarray(a), np.asarray(b))
                                   for a, b in zip(cache_cold, cache_warm)),
            "max_abs_finite_difference": max(
                (c["max_abs_finite_difference"] for c in checks_cached
                 if c["max_abs_finite_difference"] is not None), default=0.0
            ),
            "nan_or_inf_count": int(sum(c["nan_or_inf_count"] for c in checks_cached)
                                    + sum(c["nan_or_inf_count"] for c in checks_cached_warm)),
            "panel_bpb": cached_panels,
            "panel_bpb_delta_vs_canonical_baseline": {
                p: float(cached_panels[p] - baseline_panels[p]) for p in PANELS
            },
            "max_abs_final_logit_difference_vs_serial_engine": float(max(
                robust_max_abs(cached_preds[n], serial_preds[n])["max_abs_finite_difference"] or 0.0
                for n in NAMES
            )),
            "cache_entries": len(cached_scheduler._cache),
            "fail_closed": bool(
                all(c["equal"] for c in checks_cached)
                and all(c["equal"] for c in checks_cached_warm)
                and all(c["equal"] for c in checks_cached_fresh)
            ),
        }
        cache_engine.close()
    else:
        cache_report = {"available": False}

    after = {k: fingerprint(v) for k, v in fingerprint_paths.items()}
    fingerprints_unchanged = all(before[k]["sha256"] == after[k]["sha256"]
                                 and before[k]["size"] == after[k]["size"]
                                 for k in before)
    thread_all_exact = all(v["exact_equal_to_serial_all_attempts"] for v in thread_report.values())
    process_all_exact = (bool(process_report) and "available" not in process_report
                         and all(v["exact_equal_cold"] and v["exact_equal_warm"]
                                 and v["cold_warm_exact_equal"]
                                 and v["max_abs_final_logit_difference_vs_serial_engine"] == 0.0
                                 for v in process_report.values()))
    panel_bpb_baseline_equal = all(
        abs(serial_panels[p] - baseline_panels[p]) == 0.0 for p in PANELS
    )
    canonical_process_gate = bool(
        process_all_exact and panel_bpb_baseline_equal and fingerprints_unchanged
    )
    scheduler_all_exact = (bool(scheduler_report) and "available" not in scheduler_report
                           and all(v["exact_equal_cold"] and v["exact_equal_warm"]
                                   and v["cold_warm_exact_equal"]
                                   and v["max_abs_final_logit_difference_vs_serial_engine"] == 0.0
                                   for v in scheduler_report.values()))
    canonical_scheduler_gate = bool(
        scheduler_all_exact and panel_bpb_baseline_equal and fingerprints_unchanged
    )
    cache_all_exact = (bool(cache_report) and "available" not in cache_report
                       and cache_report["exact_equal_cold"]
                       and cache_report["exact_equal_warm"]
                       and cache_report["warm_cold_equal"]
                       and cache_report["cache_stats_after_cold"]["hits"] == 0
                       and cache_report["cache_stats_after_cold"]["misses"] == len(raws)
                       and cache_report["cache_stats_after_warm"]["hits"] == len(raws)
                       and cache_report["cache_stats_after_warm"]["misses"] == len(raws)
                       and cache_report["fresh_scheduler_exact_equal"]
                       and not cache_report["fresh_scheduler_worker_pool_created"]
                       and cache_report["cache_stats_after_warm"]["dedup_joins"] == 0
                       and cache_report["cache_stats_fresh_scheduler"]["hits"] == len(raws)
                       and cache_report["cache_stats_fresh_scheduler"]["misses"] == 0
                       and cache_report["cache_stats_fresh_scheduler"]["entries"] == len(raws))
    canonical_cache_gate = bool(
        cache_all_exact and panel_bpb_baseline_equal and fingerprints_unchanged
    )
    report = {
        "status": "CANONICAL_ENGINE_CONCURRENCY_VALIDATION_COMPLETE",
        "device": "cpu",
        "workers": workers,
        "segments": len(raws),
        "predicted_bits": int(total_bits),
        "model_load_seconds": float(load_seconds),
        "checkpoint_fingerprint_before": before,
        "checkpoint_fingerprint_after": after,
        "checkpoint_fingerprints_unchanged": bool(fingerprints_unchanged),
        "canonical_baseline": {
            "forward_seconds_total": float(baseline_seconds),
            "panel_bpb": baseline_panels,
            "panel_bpb_segments": baseline_bpbs,
        },
        "serial_reuse_engine": {
            "forward_seconds_total": float(serial_seconds),
            "panel_bpb": serial_panels,
            "panel_bpb_segments": serial_bpbs,
            "max_abs_bit_logit_diff_vs_canonical_baseline": max(
                v["max_abs_finite_difference"] or 0.0 for v in serial_vs_baseline.values()
            ),
            "max_abs_bit_logit_diff_segments": serial_vs_baseline,
            "max_abs_final_logit_diff_vs_canonical_baseline": max(
                v["max_abs_finite_difference"] or 0.0
                for v in serial_pred_vs_baseline.values()
            ),
            "fail_closed_vs_canonical": bool(
                all(v["equal"] for v in serial_vs_baseline.values())
            ),
        },
        "threadpool_transport": thread_report,
        "threadpool_all_exact": bool(thread_all_exact),
        "processpool_fork_transport": process_report,
        "processpool_fork_all_exact": bool(process_all_exact),
        "scheduler_fork_transport": scheduler_report,
        "scheduler_fork_all_exact": bool(scheduler_all_exact),
        "exact_repeat_cache": cache_report,
        "exact_repeat_cache_all_exact": bool(cache_all_exact),
        "panel_bpb_serial_equals_canonical_baseline": bool(panel_bpb_baseline_equal),
        "panel_bpb_canonical_baseline": baseline_panels,
        "panel_bpb_serial_engine": serial_panels,
        "canonical_processpool_gate": bool(canonical_process_gate),
        "canonical_scheduler_gate": bool(canonical_scheduler_gate),
        "canonical_exact_repeat_cache_gate": bool(canonical_cache_gate),
        "canonical_threadpool_gate": bool(thread_all_exact and fingerprints_unchanged),
        "interpretation": (
            "ThreadPool transport is rejected fail-closed if any canonical output differs; "
            "fork-process transport with COW shared frozen pages is the safe candidate."
        ),
        "elapsed_seconds": time.time() - started,
        "warning": "Research validation only; no canonical model/checkpoint modified.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    compact = {
        "status": report["status"],
        "workers": workers,
        "fingerprints_unchanged": report["checkpoint_fingerprints_unchanged"],
        "panel_bpb_baseline": baseline_panels,
        "panel_bpb_serial": serial_panels,
        "serial_vs_baseline_max_wiki_bit_diff": report["serial_reuse_engine"]["max_abs_bit_logit_diff_vs_canonical_baseline"],
        "threadpool": {k: {"exact_all_attempts": v["exact_equal_to_serial_all_attempts"],
                            "attempts_run": v["attempts_run"],
                            "failed_attempts": sum(1 for a in v["attempts"] if not a["exact_equal_to_serial"]),
                            "maxdiff": v["max_abs_finite_difference"],
                            "nan": v["nan_or_inf_count"]}
                       for k, v in thread_report.items()},
        "processpool": {k: {"exact_cold": v["exact_equal_cold"],
                             "exact_warm": v["exact_equal_warm"],
                             "cold_total_s": v["cold_total_seconds"],
                             "warm_map_s": v["warm_map_seconds"],
                             "speedup_cold": v["speedup_vs_serial_engine_cold"],
                             "speedup_warm": v["speedup_vs_serial_engine_warm"],
                             "panel_deltas": v["panel_bpb_delta_vs_canonical_baseline"]}
                         for k, v in process_report.items() if isinstance(v, dict)},
        "scheduler": {k: {"exact_cold": v["exact_equal_cold"],
                           "exact_warm": v["exact_equal_warm"],
                           "cold_total_s": v["cold_total_seconds_including_scheduler_construction"],
                           "warm_run_many_s": v["warm_run_many_seconds"],
                           "speedup_cold": v["speedup_vs_serial_engine_cold"],
                           "speedup_warm": v["speedup_vs_serial_engine_warm"],
                           "panel_deltas": v["panel_bpb_delta_vs_canonical_baseline"]}
                       for k, v in scheduler_report.items() if isinstance(v, dict)},
        "exact_repeat_cache": {k: v for k, v in cache_report.items()
                               if k in ("cold_total_seconds_including_scheduler_construction",
                                        "warm_repeat_seconds", "warm_repeat_segments_per_second",
                                        "warm_repeat_bits_per_second",
                                        "speedup_warm_repeat_vs_serial_engine",
                                        "fresh_scheduler_cached_pass_seconds",
                                        "speedup_fresh_scheduler_cached_pass_vs_serial_engine",
                                        "fresh_scheduler_worker_pool_created",
                                        "cache_stats_after_cold", "cache_stats_after_warm",
                                        "cache_stats_fresh_scheduler",
                                        "panel_bpb_delta_vs_canonical_baseline",
                                        "max_abs_finite_difference")},
        "canonical_processpool_gate": report["canonical_processpool_gate"],
        "canonical_scheduler_gate": report["canonical_scheduler_gate"],
        "canonical_exact_repeat_cache_gate": report["canonical_exact_repeat_cache_gate"],
        "canonical_threadpool_gate": report["canonical_threadpool_gate"],
        "out": str(args.out),
    }
    print(json.dumps(compact, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
