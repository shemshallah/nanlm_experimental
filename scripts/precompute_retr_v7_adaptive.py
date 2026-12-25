#!/usr/bin/env python3
"""Append causal in-stream adaptive PPM channels to v6 clean retrieval data.

For pool rows, adaptive counts only use earlier bytes of the same independent
row (strictly causal, no calibration data).  For the calibration cache the four
contiguous train-calib segments are flattened into one causal 8192-byte stream
(matching the unified bit model's stream), then reshaped back to [4,2048,C,8].
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

V6 = "/home/ubuntu/data/retr_pool_v6_clean_shards"
OUT = "/home/ubuntu/data/retr_pool_v7_clean_shards"
CAL6 = "/home/ubuntu/work/retr_calib_v6.npz"
CAL7 = "/home/ubuntu/work/retr_calib_v7.npz"

ORDERS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)
ALPHAS = (-4.0, -8.0, -16.0)
NEW_NAMES = ["adaptive_stream_alpha-4", "adaptive_stream_alpha-8", "adaptive_stream_alpha-16"]


def make_scanner():
    from binarylm.sscf_unified import CausalCorpusMemory
    return CausalCorpusMemory(
        "/home/ubuntu/data/v3data/wiki.train.raw",
        adaptive_orders=ORDERS, adaptive_alphas=ALPHAS,
        exclude_span=(17_500_000, 17_508_192), holdout_bytes=2_000_000,
        cache_dir=None)


def build_calib(out_path: Path):
    z = np.load(CAL6)
    segs = np.asarray(z["bytes"], dtype=np.uint8).reshape(4, 2048)
    old = np.asarray(z["feats"], dtype=np.float32)
    names = [str(x) for x in z["channel_names"].tolist()]
    t0 = time.time()
    cm = make_scanner()
    flat = np.ascontiguousarray(segs.reshape(1, -1))
    bits, _ = cm.scan_adaptive(flat, use_cache=False)  # [C,1,8192,8]
    new = bits.reshape(len(ALPHAS), 4, 2048, 8).transpose(1, 2, 0, 3)
    feats = np.ascontiguousarray(np.concatenate([old, new], axis=2), dtype=np.float32)
    np.savez(out_path, bytes=segs, feats=feats,
             channel_names=np.array(names + NEW_NAMES))
    print("CALIB_V7_SAVED", json.dumps({"path": str(out_path),
          "shape": list(feats.shape), "sec": round(time.time() - t0, 1)}), flush=True)


def build_shard(index: int, out_dir: Path, v6_dir: Path):
    out_path = out_dir / f"shard_{index:02d}.npz"
    if out_path.exists():
        z = np.load(out_path)
        if z["feats"].shape[2] == 10 + len(ALPHAS):
            print("SKIP", index, flush=True)
            return
    z = np.load(v6_dir / f"shard_{index:02d}.npz")
    rows = np.ascontiguousarray(np.asarray(z["bytes"], dtype=np.uint8))
    old = np.asarray(z["feats"], dtype=np.float32)  # [N,T,10,8]
    names = [str(x) for x in z["channel_names"].tolist()]
    t0 = time.time()
    cm = make_scanner()
    bits, _ = cm.scan_adaptive(rows, use_cache=False)  # [C,N,T,8]
    new = np.ascontiguousarray(bits.transpose(1, 2, 0, 3), dtype=np.float32)
    feats = np.ascontiguousarray(np.concatenate([old, new], axis=2), dtype=np.float32)
    tmp = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez(tmp, bytes=rows, feats=feats,
             channel_names=np.array(names + NEW_NAMES))
    tmp.replace(out_path)
    print("SHARD_V7_SAVED", index, "shape", feats.shape,
          "sec", round(time.time() - t0, 1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6-dir", default=V6)
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--calib-out", default=CAL7)
    ap.add_argument("--shard", type=int, default=-1)
    a = ap.parse_args()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if a.calib:
        build_calib(Path(a.calib_out))
    if a.shard >= 0:
        build_shard(int(a.shard), out_dir, Path(a.v6_dir))


if __name__ == "__main__":
    main()
