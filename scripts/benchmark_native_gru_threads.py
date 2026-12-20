"""Measure native nn.GRU thread scaling at the production sequence shape."""
from __future__ import annotations
import argparse, json, statistics, time
import torch
import torch.nn as nn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thread-counts", default="1,2,4")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--length", type=int, default=2047)
    ap.add_argument("--input-size", type=int, default=374)
    ap.add_argument("--hidden", type=int, default=544)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    counts = [int(v) for v in a.thread_counts.split(",")]
    if not counts or any(v < 1 for v in counts):
        raise SystemExit("thread counts must be positive")
    torch.manual_seed(20261220)
    gru = nn.GRU(a.input_size, a.hidden, num_layers=a.layers,
                 batch_first=True, dropout=0.0).eval()
    x = torch.randn(a.batch, a.length, a.input_size)
    h0 = torch.zeros(a.layers, a.batch, a.hidden)
    results = {n: [] for n in counts}
    # Warm each configuration, then rotate order on every repeat to reduce
    # systematic thermal/order bias. All configurations use identical weights/input.
    with torch.no_grad():
        for n in counts:
            torch.set_num_threads(n)
            for _ in range(a.warmup):
                gru(x, h0)
        for rep in range(a.repeats):
            order = counts[rep % len(counts):] + counts[:rep % len(counts)]
            for n in order:
                torch.set_num_threads(n)
                t0 = time.perf_counter()
                gru(x, h0)
                results[n].append(time.perf_counter() - t0)
    medians = {str(n): statistics.median(v) for n, v in results.items()}
    best = min(medians.values())
    print(json.dumps({
        "shape":[a.batch,a.length,a.input_size,a.hidden,a.layers],
        "device":"cpu", "native_median_s":medians,
        "native_samples_s":{str(n):v for n,v in results.items()},
        "speedup_vs_one_thread": {
            str(n): medians[str(counts[0])] / medians[str(n)] for n in counts
        },
        "best_thread_count":min(medians,key=medians.get),
        "best_median_s":best
    }, indent=2), flush=True)

if __name__ == "__main__":
    main()
