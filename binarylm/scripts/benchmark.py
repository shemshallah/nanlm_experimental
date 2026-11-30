#!/usr/bin/env python3
"""Throughput / memory benchmark for the GPU model.

Run this on the target GPU before a long training job.  It uses random bits,
so it measures the model and the scan, not the corpus pipeline.

Example:
    python scripts/benchmark.py --batch-lanes 8192 --window-bits 512 --iters 20
"""

from __future__ import annotations

import argparse
import time

import torch

from binarylm.model import BinaryLM, count_parameters


def bench(batch: int, window: int, iters: int, warmup: int, scan_block: int) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.enabled = False
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    model = BinaryLM(scan_block=scan_block).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    state = model.init_state(batch, device)
    prev = torch.zeros(batch, 1, device=device)
    x = (torch.randint(0, 2, (batch, window), device=device).float() * 2 - 1)
    y = torch.randint(0, 2, (batch, window), device=device).float()

    def step():
        nonlocal state, prev
        logits, new_state = model(x, state)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        state = new_state.detach()
        prev = y[:, -1:] * 2 - 1
        return float(loss.detach())

    for _ in range(warmup):
        step()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    loss = 0.0
    for _ in range(iters):
        loss += step()
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    bits = batch * window * iters
    return {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "params": count_parameters(model),
        "batch_lanes": batch,
        "window_bits": window,
        "iters": iters,
        "seconds": dt,
        "bits_per_second": bits / dt,
        "gbit_per_second": bits / dt / 1e9,
        "projected_10b_seconds": 10e9 / (bits / dt),
        "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0,
        "mean_loss": loss / iters,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-lanes", type=int, default=8192)
    ap.add_argument("--window-bits", type=int, default=512)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--scan-block", type=int, default=32)
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()
    configs = [(args.batch_lanes, args.window_bits)]
    if args.sweep:
        configs = [
            (4096, 256), (4096, 512), (4096, 1024),
            (8192, 256), (8192, 512), (8192, 1024),
            (16384, 256), (16384, 512),
        ]
    for b, w in configs:
        try:
            out = bench(b, w, args.iters, args.warmup, args.scan_block)
            print(out, flush=True)
        except RuntimeError as e:
            print({"batch_lanes": b, "window_bits": w, "error": str(e)}, flush=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
