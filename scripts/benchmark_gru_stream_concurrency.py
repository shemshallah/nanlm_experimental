"""Measure native GRU throughput under concurrent independent streams.

The production engine can parallelize independent byte segments. This benchmark
compares intra-op threading with stream-level concurrency using one immutable
GRU and identical production-shaped inputs. It reports aggregate throughput,
not just single-call latency.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import statistics
import time

import torch
import torch.nn as nn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", default="1,2,4")
    ap.add_argument("--intra-threads", default="1,2")
    ap.add_argument("--length", type=int, default=2047)
    ap.add_argument("--input-size", type=int, default=374)
    ap.add_argument("--hidden", type=int, default=544)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    workers = [int(v) for v in a.workers.split(",")]
    threads = [int(v) for v in a.intra_threads.split(",")]
    if any(v < 1 for v in workers + threads):
        raise SystemExit("workers and intra-threads must be positive")

    torch.manual_seed(20261220)
    gru = nn.GRU(a.input_size, a.hidden, num_layers=a.layers,
                 batch_first=True, dropout=0.0).eval()
    xs = [torch.randn(1, a.length, a.input_size) for _ in range(max(workers))]
    h0s = [torch.zeros(a.layers, 1, a.hidden) for _ in range(max(workers))]
    configs = [(w, t) for w in workers for t in threads]
    # Rotate configuration order to reduce systematic thermal/order bias.
    results = {}
    for rep in range(a.repeats):
        order = configs[rep % len(configs):] + configs[:rep % len(configs)]
        for w, t in order:
            torch.set_num_threads(t)
            with ThreadPoolExecutor(max_workers=w) as pool, torch.no_grad():
                for _ in range(a.warmup):
                    list(pool.map(lambda i: gru(xs[i], h0s[i]), range(w)))
                t0 = time.perf_counter()
                list(pool.map(lambda i: gru(xs[i], h0s[i]), range(w)))
                elapsed = time.perf_counter() - t0
            results.setdefault((w, t), []).append(elapsed)

    medians = {f"workers={w},intra={t}": statistics.median(v)
               for (w, t), v in results.items()}
    baseline = medians["workers=1,intra=1"]
    report = {}
    for (w, t), samples in results.items():
        key = f"workers={w},intra={t}"
        med = statistics.median(samples)
        report[key] = {
            "median_batch_s": med,
            "segments_per_second": w / med,
            "throughput_vs_1x1": (w / med) / (1 / baseline),
            "samples_s": samples,
        }
    print(json.dumps({
        "shape_per_stream": [1, a.length, a.input_size, a.hidden, a.layers],
        "device": "cpu",
        "configurations": report,
        "best_configuration": max(report, key=lambda k: report[k]["segments_per_second"]),
        "note": "GRU-only concurrent throughput diagnostic; not end-to-end engine validation"
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
