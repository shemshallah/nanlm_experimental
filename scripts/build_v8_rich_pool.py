#!/usr/bin/env python3
"""Append 16 rich causal retrieval expert channels to v7d pool/calib caches.

New channels: hierarchical PPM-bit backoff, long single match, weighted
multi-match, extended byte-context orders, and 10 richer online logistic
expert-mixing modes (learned causally per row with AdaGrad).  All features are
strictly causal (target byte t uses only bytes < t and target prefix bits < b
for conditional bit features) matching the existing v7d alignment.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from binarylm.bitfirst_unified import (
    CAL_HI,
    CAL_LO,
    HOLDOUT,
    RAW,
    V8_BASE_MASK,
    V8_CHANNEL_NAMES,
    scan_rich_retrieval_extra,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default="/home/ubuntu/data/retr_pool_v7d_hard50_shards")
    ap.add_argument("--out-dir", default="/home/ubuntu/data/retr_pool_v8_rich_hard50_shards")
    ap.add_argument("--calib-old-cache", default="/home/ubuntu/work/retr_calib_v7d.npz")
    ap.add_argument("--calib-out", default="/home/ubuntu/work/retr_calib_v8.npz")
    ap.add_argument("--wiki-train", default=RAW)
    ap.add_argument("--limit-shards", type=int, default=0)
    ap.add_argument("--skip-calib", action="store_true")
    a = ap.parse_args()

    src = Path(a.src_dir)
    outd = Path(a.out_dir)
    outd.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.npz"))
    if a.limit_shards > 0:
        files = files[: a.limit_shards]
    names = np.array(V8_CHANNEL_NAMES)
    t_all = time.time()
    for fi, f in enumerate(files):
        z = np.load(f)
        rows = np.ascontiguousarray(z["bytes"], dtype=np.uint8)
        feats = np.ascontiguousarray(z["feats"], dtype=np.float32)
        if feats.ndim != 4 or feats.shape[2] != 40 or feats.shape[3] != 8:
            raise ValueError(f"unexpected old shard {f} {feats.shape}")
        t0 = time.time()
        extra = scan_rich_retrieval_extra(rows, feats,
                                          base_mask=V8_BASE_MASK)
        new_feats = np.ascontiguousarray(
            np.concatenate([feats, extra], axis=2), dtype=np.float32)
        outp = outd / f.name
        tmp = outp.with_name(outp.name + ".tmp.npz")
        np.savez(tmp, bytes=rows, feats=new_feats, channel_names=names)
        tmp.replace(outp)
        print("RICH_SHARD_SAVED", json.dumps({
            "file": f.name, "rows": int(rows.shape[0]),
            "shape": list(new_feats.shape),
            "sec": round(time.time() - t0, 2),
            "total_sec": round(time.time() - t_all, 1)}), flush=True)
        del z, rows, feats, extra, new_feats

    if not a.skip_calib:
        z = np.load(a.calib_old_cache)
        old_feats = np.ascontiguousarray(z["feats"], dtype=np.float32)
        arr = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
        calib = np.stack([
            np.asarray(arr[CAL_LO + j * 2048:CAL_LO + (j + 1) * 2048],
                       dtype=np.uint8).copy()
            for j in range(4)
        ])
        flat = np.ascontiguousarray(calib.reshape(1, 8192))
        base_flat = np.ascontiguousarray(old_feats.reshape(1, 8192, 40, 8))
        t0 = time.time()
        extra = scan_rich_retrieval_extra(flat, base_flat,
                                          base_mask=V8_BASE_MASK)
        new_feats = np.ascontiguousarray(
            np.concatenate([old_feats, extra.reshape(4, 2048, 16, 8)], axis=2),
            dtype=np.float32)
        np.savez(a.calib_out, bytes=calib, feats=new_feats,
                 channel_names=names)
        print("RICH_CALIB_SAVED", json.dumps({
            "path": a.calib_out, "shape": list(new_feats.shape),
            "sec": round(time.time() - t0, 2)}), flush=True)


if __name__ == "__main__":
    main()
