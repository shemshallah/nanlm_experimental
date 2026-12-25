#!/usr/bin/env python3
"""Build clean 20-channel v7b shards 8..15 from pre-masked train-only offsets.

The existing masked corpus zeroed all 16,384 original pool spans; shards 0..7
used offsets 0..8191.  This script builds the remaining offsets 8192..16383
(another ~8.4 MB) with the exact same 20-channel v7b schema, enabling fusion
training on a 16.8 MB clean pool without touching train-calib or panels.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RAW = "/home/ubuntu/data/v3data/wiki.train.raw"
MASK = "/home/ubuntu/data/v3data/wiki.train.maskedpool.raw"
OFFSETS = "/home/ubuntu/data/retr_pool_offsets.npy"
OUT = "/home/ubuntu/data/retr_pool_v7b_clean_shards"
SEQ = 1025
CAL_LO, CAL_HI, HOLDOUT = 17_500_000, 17_508_192, 2_000_000
LEGACY_ORDERS = (2, 4, 6, 8, 10, 12, 16)
CHAR_ORDERS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)
CHAR_ALPHAS = (-8.0, -16.0, 4.0)
WORD4_PARAMS = (-4.0, -4.0, -2.0, -4.0)
ADAPT_CONFIGS = [
    ((1,2,3,4,5,6,8,10,12,16,24,32), (-4.0, -8.0, -16.0)),
    ((1,2,3,4,5,6,8,10,12,16,24,32), (-2.0, -3.0, -6.0, -12.0)),
    ((1,2,3,4,6,8,12,16), (-2.0, -4.0, -8.0)),
]
CHANNEL_NAMES = [
    "char_context_alpha1.0", "char_context_alpha2.0", "word_bigram_beta0.02",
    "char_wb_dyn8", "char_wb_dyn16", "char_alpha4",
    "word_hier_prefix", "word_hier_bigram", "word_hier_trigram", "word_hier_fourgram",
    "adaptive_stream_alpha-4", "adaptive_stream_alpha-8", "adaptive_stream_alpha-16",
    "adaptive_stream_alpha-2", "adaptive_stream_alpha-3", "adaptive_stream_alpha-6",
    "adaptive_stream_alpha-12", "adaptive_short_alpha-2", "adaptive_short_alpha-4",
    "adaptive_short_alpha-8",
]


def compute_static10(rows: np.ndarray) -> np.ndarray:
    from binarylm.sscf_unified import CausalCorpusMemory, _get_corpus_memory_lib
    q = np.ascontiguousarray(rows, dtype=np.uint8)
    N, T = q.shape
    # Legacy 3 channels
    cm_old = CausalCorpusMemory(
        MASK, orders=LEGACY_ORDERS, alphas=(1.0, 2.0), word_K=16,
        word_betas=(), word_bigram_betas=(0.02,),
        exclude_span=(CAL_LO, CAL_HI), holdout_bytes=HOLDOUT, cache_dir=None)
    old_ctx, _ = cm_old.scan_ctx_matrix(
        q, LEGACY_ORDERS, np.ascontiguousarray(np.array([[1.0]*7, [2.0]*7])),
        use_cache=False)
    old_wb, _ = cm_old.scan_word_bigram(q, use_cache=False)
    # New char matrix 3 channels
    cm_char = CausalCorpusMemory(
        MASK, orders=CHAR_ORDERS, alphas=tuple(), word_K=16, word_betas=(),
        exclude_span=(CAL_LO, CAL_HI), holdout_bytes=HOLDOUT, cache_dir=None)
    amat = np.ascontiguousarray(np.array([CHAR_ALPHAS] * len(CHAR_ORDERS), dtype=np.float64).T)
    new_ctx, _ = cm_char.scan_ctx_matrix(q, CHAR_ORDERS, amat, use_cache=False)
    # Word hierarchical 4 channels
    kind, lib = _get_corpus_memory_lib()
    if kind != "c":
        raise RuntimeError("compiled corpus scanner unavailable")
    wbits = np.zeros((4, N, T, 8), dtype=np.float32)
    wmeta = np.zeros((N, T), dtype=np.int32)
    pars = np.array(WORD4_PARAMS, dtype=np.float64)
    rc = lib.sscf_corpus_wordngram_scan(
        MASK.encode(), ctypes.c_longlong(CAL_LO), ctypes.c_longlong(CAL_HI),
        ctypes.c_longlong(HOLDOUT), int(N), int(T), ctypes.c_void_p(q.ctypes.data),
        16, 4, ctypes.c_void_p(pars.ctypes.data),
        ctypes.c_void_p(wbits.ctypes.data), ctypes.c_void_p(wmeta.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"word ngram scan failed rc={rc}")
    static10 = np.concatenate([old_ctx, old_wb, new_ctx, wbits], axis=0)
    return np.ascontiguousarray(static10, dtype=np.float32)  # [10,N,T,8]


def compute_adaptive10(rows: np.ndarray) -> np.ndarray:
    from binarylm.sscf_unified import CausalCorpusMemory
    q = np.ascontiguousarray(rows, dtype=np.uint8)
    parts = []
    for orders, alphas in ADAPT_CONFIGS:
        cm = CausalCorpusMemory(
            RAW, adaptive_orders=orders, adaptive_alphas=alphas,
            exclude_span=(CAL_LO, CAL_HI), holdout_bytes=HOLDOUT, cache_dir=None)
        b, _ = cm.scan_adaptive(q, use_cache=False)  # [C,N,T,8]
        parts.append(np.ascontiguousarray(b, dtype=np.float32))
    return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)  # [10,N,T,8]


def build_shard(index: int, out_dir: Path, offsets_path: Path):
    out_path = out_dir / f"shard_{index:02d}.npz"
    if out_path.exists():
        z = np.load(out_path)
        if z["feats"].shape[2] == 20 and z["bytes"].shape[1] == SEQ:
            print("SKIP", index, flush=True)
            return
    offs = np.load(offsets_path)
    raw = np.memmap(RAW, mode="r", dtype=np.uint8)
    start = int(index) * 1024
    if start + 1024 > len(offs):
        raise ValueError("offset table too short")
    rows = np.stack([
        np.asarray(raw[int(o):int(o) + SEQ], dtype=np.uint8).copy()
        for o in offs[start:start + 1024]
    ])
    t0 = time.time()
    static = compute_static10(rows)
    t1 = time.time()
    adaptive = compute_adaptive10(rows)
    t2 = time.time()
    feats = np.ascontiguousarray(
        np.concatenate([static, adaptive], axis=0).transpose(1, 2, 0, 3), dtype=np.float32)
    tmp = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez(tmp, bytes=rows, feats=feats, channel_names=np.array(CHANNEL_NAMES))
    tmp.replace(out_path)
    print("EXTRA_SHARD_SAVED", index, "shape", feats.shape,
          "static_sec", round(t1 - t0, 1), "adaptive_sec", round(t2 - t1, 1),
          "total_sec", round(time.time() - t0, 1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--offsets", default=OFFSETS)
    ap.add_argument("--shard", type=int, required=True)
    a = ap.parse_args()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    build_shard(int(a.shard), out_dir, Path(a.offsets))


if __name__ == "__main__":
    main()
