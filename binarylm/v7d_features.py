"""Self-contained deterministic v7d retrieval/online-mixing feature builder.

Given a byte stream, rebuilds all 40 causal bit-logit channels used by the
v7d fusion head from the train-only corpus:
  0..19   v7b static corpus + per-stream adaptive channels
  20..31  count-level corpus-prior + local stream count mixer (12 configs)
  32..39  strengthened bit-level online context mixer modes/local experts
No calibration or panel bytes are ever added to any corpus count (the calib
span and 2MB tail holdout are excluded, and training-pool spans were zeroed in
the masked corpus file).
"""
from __future__ import annotations

import ctypes

import numpy as np

RAW = "/home/ubuntu/data/v3data/wiki.train.raw"
MASK = "/home/ubuntu/data/v3data/wiki.train.maskedpool.raw"
CAL_LO = 17_500_000
CAL_HI = 17_508_192
HOLDOUT = 2_000_000

LEGACY_ORDERS = (2, 4, 6, 8, 10, 12, 16)
CHAR_ORDERS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)
CHAR_ALPHAS = (-8.0, -16.0, 4.0)
WORD4_PARAMS = (-4.0, -4.0, -2.0, -4.0)
ADAPT_CONFIGS = [
    ((1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32), (-4.0, -8.0, -16.0)),
    ((1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32), (-2.0, -3.0, -6.0, -12.0)),
    ((1, 2, 3, 4, 6, 8, 12, 16), (-2.0, -4.0, -8.0)),
]
V7B_NAMES = [
    "char_context_alpha1.0", "char_context_alpha2.0", "word_bigram_beta0.02",
    "char_wb_dyn8", "char_wb_dyn16", "char_alpha4",
    "word_hier_prefix", "word_hier_bigram", "word_hier_trigram", "word_hier_fourgram",
    "adaptive_stream_alpha-4", "adaptive_stream_alpha-8", "adaptive_stream_alpha-16",
    "adaptive_stream_alpha-2", "adaptive_stream_alpha-3", "adaptive_stream_alpha-6",
    "adaptive_stream_alpha-12", "adaptive_short_alpha-2", "adaptive_short_alpha-4",
    "adaptive_short_alpha-8",
]
LOCAL_ALPHAS = [-4.0, -6.0, -8.0] * 4
LOCAL_WLOCALS = [0.0] * 3 + [1.0] * 3 + [2.0] * 3 + [4.0] * 3
LOCAL_NAMES = [
    f"corpus_local_w{w:g}_a{a:g}"
    for w in (0.0, 1.0, 2.0, 4.0) for a in (-4.0, -6.0, -8.0)
]
BASE_N = 32
BASE_MASK = [1] * BASE_N
BASE_MASK[5] = 0
MIX_CONFIGS = [
    dict(buckets=5, bucket_kind=1, lr=0.04),
    dict(buckets=2, bucket_kind=3, lr=0.05),
    dict(buckets=5, bucket_kind=1, lr=0.07),
    dict(buckets=4, bucket_kind=2, lr=0.04),
    dict(raw_expert=BASE_N + 10),
    dict(raw_expert=BASE_N + 5),
    dict(raw_expert=BASE_N + 12),
    dict(raw_expert=BASE_N + 13),
]
MIX_NAMES = [
    "online_mix_k1b5_lr04", "online_mix_k3b2_lr05",
    "online_mix_k1b5_lr07", "online_mix_matchb4_lr04",
    "online_match", "online_lowerbyte", "online_order1", "online_order2",
]
V7D_CHANNEL_NAMES = V7B_NAMES + LOCAL_NAMES + MIX_NAMES
V7D_N_CHANNELS = len(V7D_CHANNEL_NAMES)
# Channel 5 (fixed char alpha=4) was masked in the promoted v20 fusion head.
V7D_CHANNEL_MASK = [1.0] * V7D_N_CHANNELS
V7D_CHANNEL_MASK[5] = 0.0


def compute_static10(rows: np.ndarray, mask_path: str = MASK,
                     cal_lo: int = CAL_LO, cal_hi: int = CAL_HI,
                     holdout: int = HOLDOUT) -> np.ndarray:
    from binarylm.sscf_unified import CausalCorpusMemory, _get_corpus_memory_lib
    q = np.ascontiguousarray(rows, dtype=np.uint8)
    N, T = q.shape
    cm_old = CausalCorpusMemory(
        mask_path, orders=LEGACY_ORDERS, alphas=(1.0, 2.0), word_K=16,
        word_betas=(), word_bigram_betas=(0.02,),
        exclude_span=(cal_lo, cal_hi), holdout_bytes=holdout, cache_dir=None)
    old_ctx, _ = cm_old.scan_ctx_matrix(
        q, LEGACY_ORDERS, np.ascontiguousarray(np.array([[1.0] * 7, [2.0] * 7])),
        use_cache=False)
    old_wb, _ = cm_old.scan_word_bigram(q, use_cache=False)
    cm_char = CausalCorpusMemory(
        mask_path, orders=CHAR_ORDERS, alphas=tuple(), word_K=16, word_betas=(),
        exclude_span=(cal_lo, cal_hi), holdout_bytes=holdout, cache_dir=None)
    amat = np.ascontiguousarray(
        np.array([CHAR_ALPHAS] * len(CHAR_ORDERS), dtype=np.float64).T)
    new_ctx, _ = cm_char.scan_ctx_matrix(q, CHAR_ORDERS, amat, use_cache=False)
    kind, lib = _get_corpus_memory_lib()
    if kind != "c":
        raise RuntimeError("compiled corpus scanner unavailable")
    wbits = np.zeros((4, N, T, 8), dtype=np.float32)
    wmeta = np.zeros((N, T), dtype=np.int32)
    pars = np.array(WORD4_PARAMS, dtype=np.float64)
    rc = lib.sscf_corpus_wordngram_scan(
        mask_path.encode(), ctypes.c_longlong(cal_lo), ctypes.c_longlong(cal_hi),
        ctypes.c_longlong(holdout), int(N), int(T),
        ctypes.c_void_p(q.ctypes.data), 16, 4,
        ctypes.c_void_p(pars.ctypes.data),
        ctypes.c_void_p(wbits.ctypes.data), ctypes.c_void_p(wmeta.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"word ngram scan failed rc={rc}")
    return np.ascontiguousarray(
        np.concatenate([old_ctx, old_wb, new_ctx, wbits], axis=0), dtype=np.float32)


def compute_adaptive10(rows: np.ndarray, raw_path: str = RAW,
                       cal_lo: int = CAL_LO, cal_hi: int = CAL_HI,
                       holdout: int = HOLDOUT) -> np.ndarray:
    from binarylm.sscf_unified import CausalCorpusMemory
    q = np.ascontiguousarray(rows, dtype=np.uint8)
    parts = []
    for orders, alphas in ADAPT_CONFIGS:
        cm = CausalCorpusMemory(
            raw_path, adaptive_orders=orders, adaptive_alphas=alphas,
            exclude_span=(cal_lo, cal_hi), holdout_bytes=holdout, cache_dir=None)
        b, _ = cm.scan_adaptive(q, use_cache=False)
        parts.append(np.ascontiguousarray(b, dtype=np.float32))
    return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)


def build_v7d_features(segments: np.ndarray, raw_path: str = RAW,
                       mask_path: str = MASK, cal_lo: int = CAL_LO,
                       cal_hi: int = CAL_HI,
                       holdout_bytes: int = HOLDOUT) -> np.ndarray:
    """Return causal [Nseg,T,40,8] float32 logits matching v7b/v7d caches.

    Static corpus channels are scanned per provided segment (matching the
    v7b cache builder), while adaptive/count-local/online-mixing channels are
    streamed over the flattened byte sequence (matching the causal evaluator
    stream).
    """
    from binarylm.corpus_local_mixer import scan_corpus_local_mix
    from binarylm.online_mixer import scan_online_mixer
    arr = np.asarray(segments, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError("segments must be [N,T] or [T]")
    nseg, T = arr.shape
    flat = np.ascontiguousarray(arr.reshape(1, nseg * T))
    static10 = compute_static10(arr, mask_path, cal_lo, cal_hi, holdout_bytes)
    adaptive10 = compute_adaptive10(flat, raw_path, cal_lo, cal_hi, holdout_bytes)
    static_flat = static10.transpose(1, 2, 0, 3).reshape(nseg * T, 10, 8)
    adapt_flat = adaptive10[:, 0].transpose(1, 0, 2)  # [N*T,10,8]
    v7b20 = np.ascontiguousarray(
        np.concatenate([static_flat, adapt_flat], axis=1)[None], dtype=np.float32)
    lm, _ = scan_corpus_local_mix(
        mask_path, flat, alphas=LOCAL_ALPHAS, wlocals=LOCAL_WLOCALS,
        exclude_span=(cal_lo, cal_hi), holdout_bytes=holdout_bytes)
    lm12 = np.ascontiguousarray(lm.transpose(1, 2, 0, 3), dtype=np.float32)
    base = np.ascontiguousarray(np.concatenate([v7b20, lm12], axis=2), dtype=np.float32)
    om, _ = scan_online_mixer(flat, base, MIX_CONFIGS,
                              base_mask=BASE_MASK, uniform_base_init=True)
    om = np.ascontiguousarray(om.transpose(1, 2, 0, 3), dtype=np.float32)
    feats = np.ascontiguousarray(np.concatenate([v7b20, lm12, om], axis=2),
                                 dtype=np.float32)
    return np.ascontiguousarray(feats.reshape(nseg, T, V7D_N_CHANNELS, 8),
                                dtype=np.float32)
