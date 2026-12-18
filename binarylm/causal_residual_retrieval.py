"""Causal exact-context continuation retrieval for byte prediction.

The index contains only training-prefix -> next-byte observations. Contexts are
packed exactly (up to six bytes), so there is no hash collision. At inference,
the query is the already-observed prefix and the returned distribution is over
the following byte. The caller is responsible for keeping the indexed corpus
strictly inside the training split.

Storage is a sorted uint64 composite key (context << 8 | next_byte) plus a
uint32 count. This is deliberately a simple, auditable v0: no learned router,
no validation-derived index, and no online writes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


FORMAT = "nan-causal-byte-retrieval-v1"


def _pack_contexts(data: np.ndarray, context_bytes: int, stride: int,\n                  exclude_ranges: tuple[tuple[int, int], ...] = ()) -> np.ndarray:
    x = np.asarray(data, dtype=np.uint8).reshape(-1)
    if not 1 <= context_bytes <= 6:
        raise ValueError("context_bytes must be in [1, 6]")
    if stride < 1:
        raise ValueError("stride must be >= 1")
    n = len(x) - context_bytes
    if n <= 0:
        return np.empty(0, dtype=np.uint64)
    # Each record is [context bytes..., following byte]. uint64 safely holds
    # the 7-byte composite for context_bytes <= 6.
    starts = np.arange(0, n, stride, dtype=np.int64)
    packed = np.zeros(starts.size, dtype=np.uint64)
    for j in range(context_bytes):
        packed = (packed << np.uint64(8)) | x[starts + j].astype(np.uint64)
    packed = (packed << np.uint64(8)) | x[starts + context_bytes].astype(np.uint64)
    return packed


def build_index(data: np.ndarray, context_bytes: int = 4, stride: int = 4,\n                exclude_ranges: tuple[tuple[int, int], ...] = ()) -> tuple[np.ndarray, np.ndarray]:
    """Build sorted exact (context,next_byte) counts from training bytes."""
    packed = _pack_contexts(data, context_bytes, stride, exclude_ranges)
    if packed.size == 0:
        raise ValueError("training data is too short for the requested context")
    keys, counts = np.unique(packed, return_counts=True)
    if int(counts.max()) > np.iinfo(np.uint32).max:
        raise OverflowError("a continuation count exceeds uint32")
    return keys.astype(np.uint64, copy=False), counts.astype(np.uint32, copy=False)


def save_index(path: str | Path, keys: np.ndarray, counts: np.ndarray, *, context_bytes: int, stride: int, source_sha256: str, exclude_ranges: tuple[tuple[int, int], ...] = ()) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, format=np.asarray(FORMAT), context_bytes=np.asarray(context_bytes, np.int32),
                        stride=np.asarray(stride, np.int32), source_sha256=np.asarray(source_sha256),
                        keys=np.asarray(keys, np.uint64), counts=np.asarray(counts, np.uint32))


def load_index(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        if str(z["format"].item()) != FORMAT:
            raise ValueError("unsupported retrieval index format")
        keys = z["keys"].astype(np.uint64, copy=True)
        counts = z["counts"].astype(np.uint32, copy=True)
        if keys.ndim != 1 or counts.shape != keys.shape or (keys.size > 1 and np.any(keys[1:] <= keys[:-1])):
            raise ValueError("corrupt or unsorted retrieval index")
        return {"context_bytes": int(z["context_bytes"]), "stride": int(z["stride"]),
                "source_sha256": str(z["source_sha256"].item()),\n                "exclude_ranges": z["exclude_ranges"].astype(np.int64, copy=True), "keys": keys, "counts": counts}


def query_counts(index: dict, contexts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return [N,256] continuation counts and total observations per context."""
    cbytes = int(index["context_bytes"])
    ctx = np.asarray(contexts, dtype=np.uint8)
    if ctx.ndim != 2 or ctx.shape[1] != cbytes:
        raise ValueError(f"contexts must have shape [N,{cbytes}]")
    packed = np.zeros(ctx.shape[0], dtype=np.uint64)
    for j in range(cbytes):
        packed = (packed << np.uint64(8)) | ctx[:, j].astype(np.uint64)
    lo = packed << np.uint64(8)
    keys = index["keys"]
    counts = index["counts"]
    left = np.searchsorted(keys, lo, side="left")
    right = np.searchsorted(keys, lo + np.uint64(255), side="right")
    out = np.zeros((ctx.shape[0], 256), dtype=np.float32)
    totals = np.zeros(ctx.shape[0], dtype=np.uint32)
    for i, (a, b) in enumerate(zip(left, right)):
        if a == b:
            continue
        suffix = (keys[a:b] & np.uint64(255)).astype(np.int64)
        out[i, suffix] = counts[a:b].astype(np.float32)
        totals[i] = np.sum(counts[a:b], dtype=np.uint64)
    return out, totals


def retrieval_distribution(counts: np.ndarray, smoothing: float = 0.5) -> np.ndarray:
    c = np.asarray(counts, dtype=np.float32)
    if c.ndim != 2 or c.shape[1] != 256:
        raise ValueError("counts must have shape [N,256]")
    if smoothing < 0:
        raise ValueError("smoothing must be nonnegative")
    denom = c.sum(axis=1, keepdims=True) + 256.0 * smoothing
    return (c + smoothing) / np.maximum(denom, 1e-12)


def mix_with_incumbent(base: np.ndarray, retrieved: np.ndarray, totals: np.ndarray,
                       *, strength: float = 1.0, count_scale: float = 8.0) -> np.ndarray:
    """Conservative mixture; zero evidence is exactly the incumbent."""
    p = np.asarray(base, dtype=np.float64)
    q = np.asarray(retrieved, dtype=np.float64)
    n = np.asarray(totals, dtype=np.float64).reshape(-1, 1)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 256 or p.shape[0] != n.shape[0]:
        raise ValueError("base/retrieved/totals shape mismatch")
    if strength < 0 or count_scale <= 0:
        raise ValueError("strength must be >= 0 and count_scale must be > 0")
    w = strength * n / (n + count_scale)
    w = np.clip(w, 0.0, 1.0)
    out = (1.0 - w) * p + w * q
    out /= np.maximum(out.sum(axis=1, keepdims=True), 1e-30)
    return out.astype(np.float32)



def evaluate_segment(index: dict, segment: np.ndarray, base_probs: np.ndarray, *,
                    strength: float = 1.0, count_scale: float = 8.0,
                    smoothing: float = 0.5, seed: int = 0) -> dict:
    """Score aligned incumbent probabilities against causal retrieval controls.

    base_probs[t] must be the incumbent's 256-way distribution for segment[t],
    produced without seeing segment[t]. The first context_bytes positions are
    omitted because they do not have a complete in-segment retrieval context.
    """
    y = np.asarray(segment, dtype=np.uint8).reshape(-1)
    p_all = np.asarray(base_probs, dtype=np.float64)
    cbytes = int(index["context_bytes"])
    if p_all.shape != (y.size, 256):
        raise ValueError("base_probs must have shape [len(segment),256]")
    if y.size <= cbytes:
        raise ValueError("segment is too short for the retrieval context")
    if not np.all(np.isfinite(p_all)) or np.any(p_all < 0):
        raise ValueError("base probabilities must be finite and nonnegative")
    p_all = p_all / np.maximum(p_all.sum(axis=1, keepdims=True), 1e-30)
    windows = np.lib.stride_tricks.sliding_window_view(y, cbytes + 1)
    contexts = windows[:, :cbytes]
    targets = y[cbytes:]
    base = p_all[cbytes:]
    counts, totals = query_counts(index, contexts)
    retrieved = retrieval_distribution(counts, smoothing=smoothing)
    mixed = mix_with_incumbent(base, retrieved, totals, strength=strength,
                               count_scale=count_scale)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(targets))
    # Random-label control preserves each row's confidence/evidence but breaks
    # the semantic mapping between retrieved byte IDs and target byte IDs.
    label_perm = rng.permutation(256)
    random_labels = retrieved[:, label_perm]
    randomized = mix_with_incumbent(base, random_labels, totals,
                                    strength=strength, count_scale=count_scale)
    wrong_counts, wrong_totals = query_counts(index, contexts[perm])
    wrong_retrieval = retrieval_distribution(wrong_counts, smoothing=smoothing)
    mismatched = mix_with_incumbent(base, wrong_retrieval, wrong_totals,
                                    strength=strength, count_scale=count_scale)

    def loss(probs: np.ndarray) -> float:
        return float(-np.log2(np.maximum(probs[np.arange(len(targets)), targets], 1e-30)).mean())

    return {
        "n_bytes": int(len(targets)),
        "incumbent_bpb": loss(base),
        "retrieval_only_bpb": loss(retrieved),
        "mixed_bpb": loss(mixed),
        "randomized_retrieval_mixed_bpb": loss(randomized),
        "mismatched_context_mixed_bpb": loss(mismatched),
        "retrieval_coverage": float(np.mean(totals > 0)),
        "mean_matching_observations": float(totals.mean()),
        "median_matching_observations": float(np.median(totals)),
        "strength": float(strength),
        "count_scale": float(count_scale),
        "smoothing": float(smoothing),
    }


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True, help="training bytes only")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--context-bytes", type=int, default=4)
    ap.add_argument("--stride", type=int, default=4)
    args = ap.parse_args()
    data = np.memmap(args.train, mode="r", dtype=np.uint8)
    keys, counts = build_index(data, args.context_bytes, args.stride)
    save_index(args.out, keys, counts, context_bytes=args.context_bytes,
               stride=args.stride, source_sha256=sha256_file(args.train))
    print(json.dumps({"format": FORMAT, "source_sha256": sha256_file(args.train),
                      "context_bytes": args.context_bytes, "stride": args.stride,
                      "records": int(counts.sum()), "unique_context_continuations": int(keys.size),
                      "max_count": int(counts.max()), "excluded_ranges": excluded, "output": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
