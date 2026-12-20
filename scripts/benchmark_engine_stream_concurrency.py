"""End-to-end multi-segment concurrency benchmark for the frozen SSCF inference path.

Uses a randomly initialized instance of the production architecture (no training
or checkpoint writes). Measures the complete context-embedding -> 3-layer
base GRU -> delta-memory -> two wiki experts -> byte-to-bit path on independent
2KB segments. Shared modules remain read-only; each task owns its input/output.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import statistics
import time
import sys
from pathlib import Path
from types import SimpleNamespace

# When invoked as `python scripts/<name>.py`, Python puts `scripts/` rather
# than the repository root on sys.path. Add the root for package imports.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from binarylm.sscf_unified import HashContextStream50M_v3, HybridExpert
from binarylm.compute_multiplier_reuse import ComputeMultiplierEngine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", default="1,2,4")
    ap.add_argument("--length", type=int, default=2048)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    workers = [int(x) for x in a.workers.split(",")]
    if not workers or any(x < 1 for x in workers) or len(set(workers)) != len(workers):
        raise SystemExit("workers must be unique positive integers")
    if a.length < 1 or a.warmup < 0 or a.repeats < 1:
        raise SystemExit("length/repeats must be positive and warmup non-negative")
    if 1 not in workers:
        raise SystemExit("workers must include 1 to establish the serial baseline")

    torch.manual_seed(20261220)
    np.random.seed(20261220)
    torch.set_num_threads(1)
    base = HashContextStream50M_v3().eval()
    shared = HybridExpert().eval()
    delta = HybridExpert().eval()
    for module in (base, shared, delta):
        for p in module.parameters():
            p.requires_grad_(False)
    system = SimpleNamespace(base=base, wiki_shared=shared, wiki_delta=delta)
    engine = ComputeMultiplierEngine(system)

    rng = np.random.default_rng(20261220)
    segments = [
        rng.integers(0, 256, size=a.length, dtype=np.uint8)
        for _ in range(max(workers))
    ]

    def run(i):
        return engine.wiki_bit_logits_single(segments[i])

    try:
        # Warm the serial path and establish one exact oracle output per segment.
        serial = [run(i) for i in range(max(workers))]
        results = {}
        configs = workers[:]
        for rep in range(a.repeats):
            order = configs[rep % len(configs):] + configs[:rep % len(configs)]
            for w in order:
                with ThreadPoolExecutor(max_workers=w) as pool:
                    for _ in range(a.warmup):
                        list(pool.map(run, range(w)))
                    t0 = time.perf_counter()
                    outputs = list(pool.map(run, range(w)))
                    elapsed = time.perf_counter() - t0
                exact = all(np.array_equal(outputs[i], serial[i]) for i in range(w))
                maxdiff = max(float(np.max(np.abs(outputs[i] - serial[i]))) for i in range(w))
                if not exact:
                    raise RuntimeError(
                        f"concurrent output differs from serial oracle: "
                        f"workers={w}, max_abs_logit_diff={maxdiff}"
                    )
                results.setdefault(w, []).append({
                    "seconds": elapsed,
                    "segments_per_second": w / elapsed,
                    "exact_equal_to_serial": exact,
                    "max_abs_logit_diff": maxdiff,
                })

        baseline = statistics.median(x["seconds"] for x in results[1])
        report = {}
        for w, samples in results.items():
            med_s = statistics.median(x["seconds"] for x in samples)
            report[str(w)] = {
                "median_batch_seconds": med_s,
                "segments_per_second": w / med_s,
                "throughput_speedup_vs_1_worker": (w / med_s) / (1 / baseline),
                "all_exact": all(x["exact_equal_to_serial"] for x in samples),
                "max_abs_logit_diff": max(x["max_abs_logit_diff"] for x in samples),
                "samples": samples,
            }
        print(json.dumps({
            "architecture": "HashContextStream50M_v3 + two HybridExpert adapters",
            "weights": "randomly initialized, frozen; no training",
            "segment_bytes": a.length,
            "torch_intra_threads": torch.get_num_threads(),
            "configurations_workers": report,
            "best_workers": max(report, key=lambda k: report[k]["segments_per_second"]),
            "acceptance_exact_concurrency": True,
            "note": "full inference path, synthetic weights/data; validate on canonical checkpoint/data before promotion",
        }, indent=2), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
