#!/usr/bin/env python3
"""Build long-stream (8KB) training rows from v7 pool for adaptive-context fusion.

Concatenates 8 consecutive 1025-byte v7 pool rows into one 8193-byte sequence:
  - legacy 10 static channel features are concatenated/trimmed per row
  - 3 adaptive channels are recomputed causally over the concatenated 8193-byte
    sequence so that local context length matches the 8KB train-calib stream.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

V7 = "/home/ubuntu/data/retr_pool_v7_clean_shards"
OUT = "/home/ubuntu/data/retr_pool_v8_long_shards"
ORDERS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)
ALPHAS = (-4.0, -8.0, -16.0)
GROUP = 8
LONG_LEN = 8193


def make_scanner():
    from binarylm.sscf_unified import CausalCorpusMemory
    return CausalCorpusMemory(
        "/home/ubuntu/data/v3data/wiki.train.raw",
        adaptive_orders=ORDERS, adaptive_alphas=ALPHAS,
        exclude_span=(17_500_000, 17_508_192), holdout_bytes=2_000_000,
        cache_dir=None)


def build_shard(index: int, out_dir: Path, v7_dir: Path):
    out_path = out_dir / f"shard_{index:02d}.npz"
    if out_path.exists():
        z = np.load(out_path)
        if z["bytes"].shape[1] == LONG_LEN and z["feats"].shape[2] == 13:
            print("SKIP", index, flush=True)
            return
    z = np.load(v7_dir / f"shard_{index:02d}.npz")
    rows = np.asarray(z["bytes"], dtype=np.uint8)  # [N,1025]
    feats = np.asarray(z["feats"], dtype=np.float32)  # [N,1025,13,8]
    names = [str(x) for x in z["channel_names"].tolist()]
    N, T = rows.shape
    ng = N // GROUP
    flat = rows.reshape(ng, GROUP * T)[:, :LONG_LEN].copy()
    old = feats[:, :, :10, :].reshape(ng, GROUP * T, 10, 8)[:, :LONG_LEN, :, :].copy()
    t0 = time.time()
    cm = make_scanner()
    t1 = time.time()
    ad, _ = cm.scan_adaptive(flat, use_cache=False)  # [3,ng,LONG_LEN,8]
    print("SHARD_ADAPTIVE_DONE", index, "sec", round(time.time() - t1, 1), flush=True)
    ad = np.ascontiguousarray(ad.transpose(1, 2, 0, 3), dtype=np.float32)
    out_feats = np.ascontiguousarray(np.concatenate([old, ad], axis=2), dtype=np.float32)
    tmp = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez(tmp, bytes=flat, feats=out_feats, channel_names=np.array(names))
    tmp.replace(out_path)
    print("SHARD_V8_SAVED", index, flat.shape, out_feats.shape,
          "sec", round(time.time() - t0, 1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7-dir", default=V7)
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--shard", type=int, required=True)
    a = ap.parse_args()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    build_shard(int(a.shard), out_dir, Path(a.v7_dir))


if __name__ == "__main__":
    main()
