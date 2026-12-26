#!/usr/bin/env python3
"""Build clean expanded retrieval features (v6): legacy 3 channels + 7 frontier channels.

Layout (R=10, legacy channels kept first so old checkpoints migrate exactly):
  0,1,2: legacy char alpha=1, alpha=2 (orders 2,4,6,8,10,12,16) + word-bigram beta=.02
  3: char Witten-Bell dynamic smoothing (-8*dist), extended orders
  4: char Witten-Bell dynamic smoothing (-16*dist), extended orders
  5: char fixed smoothing alpha=4, extended orders
  6..9: hierarchical word n-gram tiers prefix / bigram / trigram / fourgram with
        model_params (-4,-4,-2,-4), K=16.

All retrieval corpus queries come from the masked pool corpus (pool query spans
zeroed) with calibration span [17_500_000, 17_508_192) and 2MB tail holdout
excluded.  Training pool rows are original train-only rows, never calibration.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RAW = "/home/ubuntu/data/v3data/wiki.train.raw"
MASK = "/home/ubuntu/data/v3data/wiki.train.maskedpool.raw"
V5 = "/home/ubuntu/data/retr_pool_v5_clean_shards"
OUT = "/home/ubuntu/data/retr_pool_v6_clean_shards"
CAL_LO = 17_500_000
CAL_HI = 17_508_192
HOLDOUT = 2_000_000

CHAR_ORDERS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)
CHAR_ALPHAS = (-8.0, -16.0, 4.0)
WORD_PARAMS = (-4.0, -4.0, -2.0, -4.0)
WORD_K = 16
CHANNEL_NAMES = [
    "char_context_alpha1.0", "char_context_alpha2.0", "word_bigram_beta0.02",
    "char_wb_dyn8", "char_wb_dyn16", "char_alpha4",
    "word_hier_prefix", "word_hier_bigram", "word_hier_trigram", "word_hier_fourgram",
]


def compute_new_channels(corpus_path: str, queries: np.ndarray,
                         ex_lo: int, ex_hi: int, holdout: int) -> np.ndarray:
    """Return [7, N, T, 8] float32 new retrieval channel bit logits."""
    import ctypes
    from binarylm.sscf_unified import CausalCorpusMemory, _get_corpus_memory_lib

    q = np.ascontiguousarray(queries, dtype=np.uint8)
    N, T = q.shape
    cm = CausalCorpusMemory(
        corpus_path, orders=CHAR_ORDERS, alphas=tuple(),
        word_K=WORD_K, word_betas=(), exclude_span=(ex_lo, ex_hi),
        holdout_bytes=holdout, cache_dir=None)
    arows = np.ascontiguousarray(
        np.array([CHAR_ALPHAS] * len(CHAR_ORDERS), dtype=np.float64).T)
    # arows shape [n_channels, n_orders], C-contiguous for the ctypes scanner
    ctx_bits, _ = cm.scan_ctx_matrix(q, CHAR_ORDERS, arows, use_cache=False)
    ctx_bits = np.ascontiguousarray(ctx_bits, dtype=np.float32)

    kind, lib = _get_corpus_memory_lib()
    if kind != "c":
        raise RuntimeError("compiled corpus scanner unavailable")
    wbits = np.zeros((len(WORD_PARAMS), N, T, 8), dtype=np.float32)
    wmeta = np.zeros((N, T), dtype=np.int32)
    pars = np.array(WORD_PARAMS, dtype=np.float64)
    rc = lib.sscf_corpus_wordngram_scan(
        corpus_path.encode(), ctypes.c_longlong(ex_lo), ctypes.c_longlong(ex_hi),
        ctypes.c_longlong(holdout), int(N), int(T),
        ctypes.c_void_p(q.ctypes.data), int(WORD_K),
        int(len(WORD_PARAMS)), ctypes.c_void_p(pars.ctypes.data),
        ctypes.c_void_p(wbits.ctypes.data), ctypes.c_void_p(wmeta.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"word ngram scan failed rc={rc}")
    return np.concatenate([ctx_bits, wbits], axis=0)


def build_calib(out_dir: Path, cache_path: Path):
    raw = np.memmap(RAW, mode="r", dtype=np.uint8)
    segs = np.stack([
        np.asarray(raw[CAL_LO + j * 2048: CAL_LO + (j + 1) * 2048]).copy()
        for j in range(4)])
    old = np.load("/home/ubuntu/work/retr_calib_v5.npz")
    old_feats = np.asarray(old["feats"], dtype=np.float32)  # [4,2048,3,8]
    assert old_feats.shape[:2] == segs.shape and old_feats.shape[2] == 3
    t0 = time.time()
    new = compute_new_channels(MASK, segs, CAL_LO, CAL_HI, HOLDOUT)  # [7,4,2048,8]
    feats = np.concatenate([old_feats.transpose(2, 0, 1, 3), new], axis=0)
    feats = np.ascontiguousarray(feats.transpose(1, 2, 0, 3), dtype=np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, bytes=segs, feats=feats,
             channel_names=np.array(CHANNEL_NAMES))
    print("CALIB_SAVED", json.dumps({"path": str(cache_path), "shape": list(feats.shape),
                                    "sec": round(time.time() - t0, 1)}), flush=True)


def build_shard(index: int, out_dir: Path, v5_dir: Path):
    out_path = out_dir / f"shard_{index:02d}.npz"
    old = np.load(v5_dir / f"shard_{index:02d}.npz")
    rows = np.asarray(old["bytes"], dtype=np.uint8)
    old_feats = np.asarray(old["feats"], dtype=np.float32)  # [N,T,3,8]
    if out_path.exists():
        z = np.load(out_path)
        if z["feats"].shape == (rows.shape[0], rows.shape[1], len(CHANNEL_NAMES), 8):
            print("SKIP", index, flush=True)
            return
    t0 = time.time()
    new = compute_new_channels(MASK, rows, CAL_LO, CAL_HI, HOLDOUT)
    print("SHARD_NEW_DONE", index, "sec", round(time.time() - t0, 1), flush=True)
    new_nTC = np.ascontiguousarray(new.transpose(1, 2, 0, 3), dtype=np.float32)
    feats = np.concatenate([old_feats, new_nTC], axis=2)
    feats = np.ascontiguousarray(feats, dtype=np.float32)
    tmp = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez(tmp, bytes=rows, feats=feats,
             channel_names=np.array(CHANNEL_NAMES))
    tmp.replace(out_path)
    print("SHARD_SAVED", index, "shape", feats.shape,
          "sec_total", round(time.time() - t0, 1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--v5-dir", default=V5)
    ap.add_argument("--calib-cache", default="/home/ubuntu/work/retr_calib_v6.npz")
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--shard", type=int, default=-1)
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.calib:
        build_calib(out_dir, Path(a.calib_cache))
    if a.shard >= 0:
        build_shard(int(a.shard), out_dir, Path(a.v5_dir))


if __name__ == "__main__":
    main()
