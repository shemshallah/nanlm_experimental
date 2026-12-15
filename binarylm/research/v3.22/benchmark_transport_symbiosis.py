"""Benchmark legacy, repaired, and JEPA retrieval on the same real byte stream.

This is a profiling tool, not a model-quality test. It reports each lane and
the combined sequential path so optimization decisions are based on measured
throughput rather than guessed bottlenecks.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from transport365 import Transport
from transport_jepa import TransportJEPAIndex


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--jepa-latents", default=None,
                   help="Optional [len(raw)+1,dim] .npy latent table")
    p.add_argument("--start-byte", type=int, default=0)
    # Keep profiling cheap enough to run before every GPU experiment.
    # Increase --bytes/--repeats only after the short diagnostic identifies
    # which lane needs a longer steady-state measurement.
    p.add_argument("--bytes", type=int, default=16384)
    p.add_argument("--chunk-bytes", type=int, default=4096)
    p.add_argument("--warmup-chunks", type=int, default=1)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--max-candidates", type=int, default=2048)
    p.add_argument("--max-verify-candidates", type=int, default=8192)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()

    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    raw = np.fromfile(a.raw, dtype=np.uint8)
    if a.start_byte < 0 or a.bytes < 1 or a.start_byte + a.bytes > len(raw):
        raise ValueError("requested byte window is outside the raw corpus")
    if a.chunk_bytes < 1 or a.warmup_chunks < 0 or a.repeats < 1:
        raise ValueError("invalid benchmark controls")
    transport = Transport(raw, cache_dir=a.cache_dir,
                          cache_key=f"bench:{Path(a.raw).resolve()}:{len(raw)}")
    latent_table = None
    memory = None
    if a.jepa_latents:
        latent_table = np.load(a.jepa_latents, mmap_mode="r")
        memory = TransportJEPAIndex(
            transport, latent_table, max_candidates=a.max_candidates,
            max_verify_candidates=a.max_verify_candidates,
        )

    start, end = a.start_byte, a.start_byte + a.bytes
    bits = np.unpackbits(raw[start:end]).astype(np.int64, copy=False)
    x = torch.from_numpy(bits[None]).to(device)

    def run_lane(which):
        legacy_state = repaired_state = None
        elapsed_jepa = 0.0
        sync(device)
        t0 = time.perf_counter()
        for lo in range(0, x.shape[1], a.chunk_bytes * 8):
            block = x[:, lo:lo + a.chunk_bytes * 8]
            absolute = start + lo // 8
            if which in ("legacy", "combined"):
                _, legacy_state = transport.read(block, legacy_state)
            if which in ("repaired", "combined"):
                _, repaired_state = transport.read_disjoint(
                    block, repaired_state, before=np.asarray([start], dtype=np.int64),
                    seed_history=(repaired_state is None),
                )
            if memory is not None and which in ("jepa", "combined"):
                sync(device)
                jt = time.perf_counter()
                first = absolute
                last = min(end, absolute + block.shape[1] // 8)
                for pos in range(first, last):
                    if pos - start < 8:
                        continue
                    context = raw[max(0, pos - 16):pos]
                    memory.retrieve(context, latent_table[pos], before=pos)
                elapsed_jepa += time.perf_counter() - jt
        sync(device)
        total = time.perf_counter() - t0
        return total, elapsed_jepa

    # Warm up JIT kernels and device transfers outside the timed repeats.
    warm_bytes = min(a.bytes, max(1, a.chunk_bytes * max(1, a.warmup_chunks)))
    warm_x = x[:, :warm_bytes * 8]
    if warm_x.shape[1]:
        transport.read(warm_x[:, :min(warm_x.shape[1], a.chunk_bytes * 8)])
        transport.read_disjoint(
            warm_x[:, :min(warm_x.shape[1], a.chunk_bytes * 8)],
            before=np.asarray([start], dtype=np.int64), seed_history=True,
        )
    sync(device)

    results = {}
    lanes = ["legacy", "repaired"] + (["jepa"] if memory is not None else [])
    for lane in lanes + ["combined"]:
        samples = []
        jepa_samples = []
        for _ in range(a.repeats):
            elapsed, jepa_elapsed = run_lane(lane)
            samples.append(elapsed)
            jepa_samples.append(jepa_elapsed)
        median = float(np.median(samples))
        results[lane] = {
            "seconds_median": median,
            "bits_per_second": float(a.bytes * 8 / max(median, 1e-12)),
            "bytes_per_second": float(a.bytes / max(median, 1e-12)),
            "seconds_each_repeat": samples,
        }
        if memory is not None and lane in ("jepa", "combined"):
            results[lane]["jepa_seconds_each_repeat"] = jepa_samples
    print(json.dumps({
        "raw_bytes": int(len(raw)), "window_start": start, "window_bytes": a.bytes,
        "chunk_bytes": a.chunk_bytes, "device": str(device),
        "transport_cache_hit": bool(transport.cache_hit),
        "jepa_enabled": memory is not None, "results": results,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
