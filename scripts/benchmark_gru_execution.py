"""Matched native-vs-preprojected GRU microbenchmark; no model/checkpoint writes."""
from __future__ import annotations
import argparse, json, statistics, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "binarylm"))
import torch
import torch.nn as nn
from gru_execution import preprojected_gru

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--length", type=int, default=2047)
    ap.add_argument("--input-size", type=int, default=374)
    ap.add_argument("--hidden", type=int, default=544)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    torch.manual_seed(20261219)
    gru = nn.GRU(a.input_size, a.hidden, num_layers=a.layers,
                 batch_first=True, dropout=0.0).to(device).eval()
    x = torch.randn(a.batch, a.length, a.input_size, device=device)
    h0 = torch.zeros(a.layers, a.batch, a.hidden, device=device)
    with torch.no_grad():
        ref, ref_h = gru(x, h0)
        got, got_h = preprojected_gru(gru, x, h0)
        max_diff = max((ref-got).abs().max().item(), (ref_h-got_h).abs().max().item())
    native, candidate = lambda: gru(x, h0), lambda: preprojected_gru(gru, x, h0)
    ns, cs = [], []
    for i in range(a.warmup + a.repeats):
        pair = (native, candidate) if i % 2 == 0 else (candidate, native)
        vals = []
        for fn in pair:
            if device.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter(); fn()
            if device.type == "cuda": torch.cuda.synchronize()
            vals.append(time.perf_counter()-t0)
        if i >= a.warmup:
            if i % 2 == 0: ns.append(vals[0]); cs.append(vals[1])
            else: cs.append(vals[0]); ns.append(vals[1])
    nm, cm = statistics.median(ns), statistics.median(cs)
    print(json.dumps({
        "shape":[a.batch,a.length,a.input_size,a.hidden,a.layers],
        "device":str(device),"threads":a.threads,"max_abs_output_or_state_difference":max_diff,
        "native_median_s":nm,"preprojected_median_s":cm,
        "speedup_native_over_candidate":nm/cm,
        "native_samples_s":ns,"candidate_samples_s":cs,
        "acceptance_numerical":max_diff <= 2e-5,
        "acceptance_speed":cm < nm,
        "note":"microbenchmark only; full 2KB end-to-end validation required"
    },indent=2),flush=True)

if __name__ == "__main__": main()
