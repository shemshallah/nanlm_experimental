#!/usr/bin/env python3
"""Build v7d hard-pool/calibration features: v7b 20 + count-local-mix 12 + online mixer 8.

Input hard pool is the existing train-only v7c top-25% hard pool (first 20
channels are bit-identical to v7b).  The count-level corpus-prior + in-stream
local context mixer is computed for all hard rows in one call, then the
strengthened bit-level online context mixer consumes v7b(20)+localmix(12) as
base experts and emits 4 bucketed mixer modes plus 4 raw local experts.
Calibration uses one flat 8192-byte stream to preserve causal streaming state.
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

RAW = "/home/ubuntu/data/v3data/wiki.train.raw"
MASK = "/home/ubuntu/data/v3data/wiki.train.maskedpool.raw"
V7C_HARD = "/home/ubuntu/data/retr_pool_v7c_hard25_shards"
OUT_DIR = "/home/ubuntu/data/retr_pool_v7d_hard25_shards"
CAL7B = "/home/ubuntu/work/retr_calib_v7b.npz"
CAL7D = "/home/ubuntu/work/retr_calib_v7d.npz"
LOCALMIX_CKPT = "/home/ubuntu/work/localmix_hard25_v7d.npz"

LOCAL_ALPHAS = [-4.0, -6.0, -8.0] * 4
LOCAL_WLOCALS = [0.0] * 3 + [1.0] * 3 + [2.0] * 3 + [4.0] * 3
LOCAL_NAMES = [
    f"corpus_local_w{w:g}_a{a:g}"
    for w in (0.0, 1.0, 2.0, 4.0) for a in (-4.0, -6.0, -8.0)
]

# Base channel count for online mixer = 20 v7b + 12 localmix = 32.
BASE_N = 32
MIX_CONFIGS = [
    dict(buckets=5, bucket_kind=1, lr=0.04),   # prev-byte class buckets (best)
    dict(buckets=2, bucket_kind=3, lr=0.05),   # previous-byte class parity
    dict(buckets=5, bucket_kind=1, lr=0.07),   # faster adaptation
    dict(buckets=4, bucket_kind=2, lr=0.04),   # match-length buckets
    dict(raw_expert=BASE_N + 10),              # local longest-match expert
    dict(raw_expert=BASE_N + 5),               # lowercase byte-context expert
    dict(raw_expert=BASE_N + 12),              # contiguous order-1 expert
    dict(raw_expert=BASE_N + 13),              # contiguous order-2 expert
]
MIX_NAMES = [
    "online_mix_k1b5_lr04", "online_mix_k3b2_lr05",
    "online_mix_k1b5_lr07", "online_mix_matchb4_lr04",
    "online_match", "online_lowerbyte", "online_order1", "online_order2",
]
BASE_MASK = [1] * BASE_N
BASE_MASK[5] = 0
FINAL_NAMES = None  # filled from source channel names + LOCAL_NAMES + MIX_NAMES
FINAL_MASK = None


def localmix_rows(rows: np.ndarray) -> np.ndarray:
    from binarylm.corpus_local_mixer import scan_corpus_local_mix
    out, _ = scan_corpus_local_mix(
        MASK, rows, alphas=LOCAL_ALPHAS, wlocals=LOCAL_WLOCALS,
        exclude_span=(17_500_000, 17_508_192), holdout_bytes=2_000_000)
    return np.ascontiguousarray(out.transpose(1, 2, 0, 3), dtype=np.float32)


def online_rows(rows: np.ndarray, v7b20: np.ndarray, lm12: np.ndarray) -> np.ndarray:
    from binarylm.online_mixer import scan_online_mixer
    base = np.ascontiguousarray(np.concatenate([v7b20, lm12], axis=2), dtype=np.float32)
    bits, _ = scan_online_mixer(
        rows, base, MIX_CONFIGS, base_mask=BASE_MASK, uniform_base_init=True)
    return np.ascontiguousarray(bits.transpose(1, 2, 0, 3), dtype=np.float32)


def build_pool(out_dir: Path):
    files = sorted(glob.glob(str(Path(V7C_HARD) / "shard_*.npz")))
    if not files:
        raise FileNotFoundError(V7C_HARD)
    rows_parts, f20_parts, counts, names = [], [], [], None
    for f in files:
        z = np.load(f)
        r = np.asarray(z["bytes"], dtype=np.uint8)
        f_full = np.asarray(z["feats"], dtype=np.float32)
        if f_full.shape[2] < 25:
            raise ValueError(f"unexpected v7c hard feats {f_full.shape}")
        if names is None:
            names = [str(x) for x in z["channel_names"].tolist()[:20]]
        rows_parts.append(r)
        f20_parts.append(f_full[:, :, :20, :])
        counts.append(int(r.shape[0]))
    rows = np.ascontiguousarray(np.concatenate(rows_parts, axis=0))
    v7b20 = np.ascontiguousarray(np.concatenate(f20_parts, axis=0), dtype=np.float32)
    names = list(names) + LOCAL_NAMES + MIX_NAMES
    print("V7D_POOL_INPUT", json.dumps({"rows": int(rows.shape[0]), "files": len(files),
                                        "shard_counts": counts}), flush=True)
    lm12 = None
    ck = Path(LOCALMIX_CKPT)
    if ck.exists():
        z = np.load(ck)
        if z["lm"].shape == (rows.shape[0], rows.shape[1], 12, 8):
            lm12 = np.asarray(z["lm"], dtype=np.float32)
            print("LOCALMIX_REUSED", str(ck), flush=True)
    if lm12 is None:
        t0 = time.time()
        lm12 = localmix_rows(rows)
        print("LOCALMIX_DONE", lm12.shape, "sec", round(time.time() - t0, 1), flush=True)
        np.savez(ck, lm=lm12)
    t0 = time.time()
    om8 = online_rows(rows, v7b20, lm12)
    print("ONLINE_MIX_DONE", om8.shape, "sec", round(time.time() - t0, 1), flush=True)
    feats = np.ascontiguousarray(np.concatenate([v7b20, lm12, om8], axis=2),
                                 dtype=np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    pos = 0
    for i, n in enumerate(counts):
        r = np.ascontiguousarray(rows[pos:pos + n])
        f = np.ascontiguousarray(feats[pos:pos + n])
        outp = out_dir / f"shard_{i:02d}.npz"
        tmp = outp.with_name(outp.name + ".tmp.npz")
        np.savez(tmp, bytes=r, feats=f, channel_names=np.array(names))
        tmp.replace(outp)
        pos += n
        print("V7D_SHARD_SAVED", i, f.shape, flush=True)
    print("V7D_POOL_DONE", json.dumps({"rows": int(rows.shape[0]),
                                        "channels": int(feats.shape[2]),
                                        "names": names}), flush=True)


def build_calib(out_path: Path):
    from binarylm.online_mixer import scan_online_mixer
    from binarylm.corpus_local_mixer import scan_corpus_local_mix
    z = np.load(CAL7B)
    segs = np.asarray(z["bytes"], dtype=np.uint8).reshape(4, 2048)
    old = np.asarray(z["feats"], dtype=np.float32)  # [4,2048,20,8]
    names20 = [str(x) for x in z["channel_names"].tolist()]
    flat = segs.reshape(1, -1)
    t0 = time.time()
    lm, _ = scan_corpus_local_mix(
        MASK, flat, alphas=LOCAL_ALPHAS, wlocals=LOCAL_WLOCALS,
        exclude_span=(17_500_000, 17_508_192), holdout_bytes=2_000_000)
    lm12 = np.ascontiguousarray(lm[:, 0].transpose(1, 0, 2), dtype=np.float32)  # [8192,12,8]
    print("CALIB_LOCALMIX_DONE", round(time.time() - t0, 1), flush=True)
    f20 = np.ascontiguousarray(old.reshape(8192, 20, 8), dtype=np.float32)
    base = np.ascontiguousarray(np.concatenate([f20, lm12], axis=1), dtype=np.float32)
    bits, _ = scan_online_mixer(flat, base[None], MIX_CONFIGS,
                                base_mask=BASE_MASK, uniform_base_init=True)
    om8 = np.ascontiguousarray(bits[:, 0].transpose(1, 0, 2), dtype=np.float32)  # [8192,M,8]
    flat_feats = np.ascontiguousarray(np.concatenate([f20, lm12, om8], axis=1),
                                      dtype=np.float32)
    feats = np.ascontiguousarray(flat_feats.reshape(4, 2048, -1, 8), dtype=np.float32)
    names = names20 + LOCAL_NAMES + MIX_NAMES
    np.savez(out_path, bytes=segs, feats=feats, channel_names=np.array(names))
    print("CALIB_V7D_SAVED", json.dumps({"path": str(out_path), "shape": list(feats.shape),
                                         "sec": round(time.time() - t0, 1)}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--calib-out", default=CAL7D)
    ap.add_argument("--pool", action="store_true")
    ap.add_argument("--calib", action="store_true")
    a = ap.parse_args()
    if a.pool:
        build_pool(Path(a.out_dir))
    if a.calib:
        build_calib(Path(a.calib_out))


if __name__ == "__main__":
    main()
