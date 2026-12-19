"""Causal exact-context continuation retrieval for byte prediction.

Records are exact preceding-byte contexts paired with the following byte.
Held-out intervals are excluded by record-span intersection, not merely by
excluding target offsets. This keeps both context and continuation bytes out
of the index for every excluded prediction position.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

FORMAT = "nan-causal-byte-retrieval-v1"


def _normalize_exclusions(ranges):
    normalized = []
    for item in ranges:
        if len(item) != 2:
            raise ValueError("each exclusion must be a (start, end) pair")
        start, end = map(int, item)
        if start < 0 or end <= start:
            raise ValueError("exclusion ranges must satisfy 0 <= start < end")
        normalized.append((start, end))
    return tuple(sorted(normalized))


def _pack_contexts(data: np.ndarray, context_bytes: int, stride: int,
                   exclude_ranges=()) -> np.ndarray:
    x = np.asarray(data, dtype=np.uint8).reshape(-1)
    if not 1 <= context_bytes <= 6:
        raise ValueError("context_bytes must be in [1, 6]")
    if stride < 1:
        raise ValueError("stride must be >= 1")
    exclusions = _normalize_exclusions(exclude_ranges)
    n = len(x) - context_bytes
    if n <= 0:
        return np.empty(0, dtype=np.uint64)
    starts = np.arange(0, n, stride, dtype=np.int64)
    if exclusions:
        keep = np.ones(starts.size, dtype=bool)
        record_end = starts + context_bytes + 1
        for lo, hi in exclusions:
            if hi > len(x):
                raise ValueError("exclusion range extends beyond training data")
            keep &= (starts >= hi) | (record_end <= lo)
        starts = starts[keep]
    packed = np.zeros(starts.size, dtype=np.uint64)
    for j in range(context_bytes):
        packed = (packed << np.uint64(8)) | x[starts + j].astype(np.uint64)
    packed = (packed << np.uint64(8)) | x[starts + context_bytes].astype(np.uint64)
    return packed


def build_index(data: np.ndarray, context_bytes: int = 4, stride: int = 4,
                exclude_ranges=()) -> tuple[np.ndarray, np.ndarray]:
    """Build sorted exact (context,next_byte) counts from training bytes."""
    packed = _pack_contexts(data, context_bytes, stride, exclude_ranges)
    if packed.size == 0:
        raise ValueError("no training records remain after context/exclusion filtering")
    keys, counts = np.unique(packed, return_counts=True)
    if int(counts.max()) > np.iinfo(np.uint32).max:
        raise OverflowError("a continuation count exceeds uint32")
    return keys.astype(np.uint64, copy=False), counts.astype(np.uint32, copy=False)



def build_index_chunked(data: np.ndarray, context_bytes: int = 4, stride: int = 4,
                        exclude_ranges=(), *, chunk_records: int = 1_000_000
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Memory-bounded exact index construction using 256 first-byte partitions.

    Only one input chunk and one partition are resident during aggregation.
    Partition identity is the first context byte, so concatenating partitions
    in byte order preserves the global uint64 key order without a final sort.
    """
    x = np.asarray(data, dtype=np.uint8).reshape(-1)
    if not 1 <= context_bytes <= 6:
        raise ValueError("context_bytes must be in [1, 6]")
    if stride < 1 or chunk_records < 1:
        raise ValueError("stride and chunk_records must be >= 1")
    exclusions = _normalize_exclusions(exclude_ranges)
    n = len(x) - context_bytes
    if n <= 0:
        raise ValueError("training data is too short for the context width")
    for lo, hi in exclusions:
        if hi > len(x):
            raise ValueError("exclusion range extends beyond training data")

    key_parts, count_parts = [], []
    with tempfile.TemporaryDirectory(prefix="nan-causal-index-") as tmp:
        root = Path(tmp)
        paths = [root / f"p{i:03d}.bin" for i in range(256)]
        # Chunk boundaries are expressed in record-index space, preserving
        # exactly the same global stride phase as _pack_contexts.
        for first in range(0, n, chunk_records):
            last = min(n, first + chunk_records)
            starts = np.arange(first, last, dtype=np.int64)
            if stride != 1:
                starts = starts[(starts % stride) == 0]
            if exclusions:
                keep = np.ones(starts.size, dtype=bool)
                record_end = starts + context_bytes + 1
                for lo, hi in exclusions:
                    keep &= (starts >= hi) | (record_end <= lo)
                starts = starts[keep]
            if not starts.size:
                continue
            packed = np.zeros(starts.size, dtype=np.uint64)
            for j in range(context_bytes):
                packed = (packed << np.uint64(8)) | x[starts + j].astype(np.uint64)
            packed = (packed << np.uint64(8)) | x[starts + context_bytes].astype(np.uint64)
            partition = (packed >> np.uint64(8 * context_bytes)).astype(np.uint8)
            for bucket in np.unique(partition):
                selected = packed[partition == bucket]
                with paths[int(bucket)].open("ab") as stream:
                    selected.tofile(stream)

        for path in paths:
            if not path.exists():
                continue
            records = np.fromfile(path, dtype=np.uint64)
            if not records.size:
                continue
            keys, counts = np.unique(records, return_counts=True)
            if int(counts.max()) > np.iinfo(np.uint32).max:
                raise OverflowError("a continuation count exceeds uint32")
            key_parts.append(keys.astype(np.uint64, copy=False))
            count_parts.append(counts.astype(np.uint32, copy=False))

    if not key_parts:
        raise ValueError("no training records remain after context/exclusion filtering")
    # The first context byte is the most-significant byte of every packed key;
    # partitions are visited in ascending order and are therefore disjoint and
    # globally sorted when concatenated.
    return np.concatenate(key_parts), np.concatenate(count_parts)


def save_index(path: str | Path, keys: np.ndarray, counts: np.ndarray, *,
               context_bytes: int, stride: int, source_sha256: str,
               exclude_ranges=()) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exclusions = np.asarray(_normalize_exclusions(exclude_ranges), dtype=np.int64).reshape(-1, 2)
    np.savez_compressed(
        path, format=np.asarray(FORMAT),
        context_bytes=np.asarray(context_bytes, np.int32),
        stride=np.asarray(stride, np.int32),
        source_sha256=np.asarray(source_sha256),
        exclude_ranges=exclusions,
        keys=np.asarray(keys, np.uint64), counts=np.asarray(counts, np.uint32),
    )


def load_index(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        if str(z["format"].item()) != FORMAT:
            raise ValueError("unsupported retrieval index format")
        keys = z["keys"].astype(np.uint64, copy=True)
        counts = z["counts"].astype(np.uint32, copy=True)
        exclusions = z["exclude_ranges"].astype(np.int64, copy=True)
        if exclusions.ndim != 2 or exclusions.shape[1] != 2:
            raise ValueError("corrupt exclusion metadata")
        if keys.ndim != 1 or counts.shape != keys.shape or (
            keys.size > 1 and np.any(keys[1:] <= keys[:-1])
        ):
            raise ValueError("corrupt or unsorted retrieval index")
        cbytes, stride = int(z["context_bytes"]), int(z["stride"])
        if not 1 <= cbytes <= 6 or stride < 1:
            raise ValueError("corrupt index configuration")
        return {
            "context_bytes": cbytes, "stride": stride,
            "source_sha256": str(z["source_sha256"].item()),
            "exclude_ranges": exclusions, "keys": keys, "counts": counts,
        }


def query_counts(index: dict, contexts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return [N,256] continuation counts and uint64 totals per context."""
    cbytes = int(index["context_bytes"])
    ctx = np.asarray(contexts, dtype=np.uint8)
    if ctx.ndim != 2 or ctx.shape[1] != cbytes:
        raise ValueError(f"contexts must have shape [N,{cbytes}]")
    packed = np.zeros(ctx.shape[0], dtype=np.uint64)
    for j in range(cbytes):
        packed = (packed << np.uint64(8)) | ctx[:, j].astype(np.uint64)
    lo = packed << np.uint64(8)
    keys, counts = index["keys"], index["counts"]
    left = np.searchsorted(keys, lo, side="left")
    right = np.searchsorted(keys, lo + np.uint64(255), side="right")
    out = np.zeros((ctx.shape[0], 256), dtype=np.float32)
    totals = np.zeros(ctx.shape[0], dtype=np.uint64)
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
    p, q = np.asarray(base, np.float64), np.asarray(retrieved, np.float64)
    n = np.asarray(totals, np.float64).reshape(-1, 1)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 256 or p.shape[0] != n.shape[0]:
        raise ValueError("base/retrieved/totals shape mismatch")
    if strength < 0 or count_scale <= 0:
        raise ValueError("strength must be >= 0 and count_scale must be > 0")
    w = np.clip(strength * n / (n + count_scale), 0.0, 1.0)
    out = (1.0 - w) * p + w * q
    out /= np.maximum(out.sum(axis=1, keepdims=True), 1e-30)
    return out.astype(np.float32)


def evaluate_segment(index: dict, segment: np.ndarray, base_probs: np.ndarray, *,
                     strength: float = 1.0, count_scale: float = 8.0,
                     smoothing: float = 0.5, seed: int = 0) -> dict:
    """Score aligned causal incumbent probabilities against retrieval controls.

    base_probs[t] predicts segment[t] without observing it. The first cbytes
    positions are omitted because their full query context is not in-segment.
    """
    y = np.asarray(segment, dtype=np.uint8).reshape(-1)
    p_all = np.asarray(base_probs, dtype=np.float64).copy()
    cbytes = int(index["context_bytes"])
    if p_all.shape != (y.size, 256):
        raise ValueError("base_probs must have shape [len(segment),256]")
    if y.size <= cbytes:
        raise ValueError("segment is too short for the retrieval context")
    if not np.all(np.isfinite(p_all)) or np.any(p_all < 0):
        raise ValueError("base probabilities must be finite and nonnegative")
    if np.any(p_all.sum(axis=1) <= 0):
        raise ValueError("each base probability row must have positive mass")
    p_all /= p_all.sum(axis=1, keepdims=True)
    windows = np.lib.stride_tricks.sliding_window_view(y, cbytes + 1)
    contexts, targets = windows[:, :cbytes], y[cbytes:]
    base = p_all[cbytes:]
    counts, totals = query_counts(index, contexts)
    retrieved = retrieval_distribution(counts, smoothing=smoothing)
    mixed = mix_with_incumbent(base, retrieved, totals, strength=strength,
                               count_scale=count_scale)

    rng = np.random.default_rng(seed)
    label_perm = rng.permutation(256)
    randomized = mix_with_incumbent(
        base, retrieved[:, label_perm], totals,
        strength=strength, count_scale=count_scale,
    )
    wrong_contexts = contexts[rng.permutation(len(contexts))]
    wrong_counts, wrong_totals = query_counts(index, wrong_contexts)
    wrong_retrieval = retrieval_distribution(wrong_counts, smoothing=smoothing)
    mismatched = mix_with_incumbent(
        base, wrong_retrieval, wrong_totals,
        strength=strength, count_scale=count_scale,
    )

    def loss(probs):
        return float(-np.log2(np.maximum(
            probs[np.arange(len(targets)), targets], 1e-30
        )).mean())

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
        "strength": float(strength), "count_scale": float(count_scale),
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
    ap.add_argument("--chunk-records", type=int, default=1_000_000,
                    help="maximum record positions per indexing chunk")
    ap.add_argument("--exclude-range", action="append", default=[],
                    metavar="START:END", help="exclude any record intersecting this byte interval")
    args = ap.parse_args()
    exclusions = []
    for spec in args.exclude_range:
        try:
            lo, hi = map(int, spec.split(":"))
        except Exception as exc:
            raise SystemExit(f"invalid --exclude-range {spec!r}; expected START:END") from exc
        exclusions.append((lo, hi))
    exclusions = _normalize_exclusions(exclusions)
    data = np.memmap(args.train, mode="r", dtype=np.uint8)
    keys, counts = build_index_chunked(data, args.context_bytes, args.stride, exclusions,
                                       chunk_records=args.chunk_records)
    digest = sha256_file(args.train)
    save_index(args.out, keys, counts, context_bytes=args.context_bytes,
               stride=args.stride, source_sha256=digest, exclude_ranges=exclusions)
    print(json.dumps({
        "format": FORMAT, "source_sha256": digest,
        "context_bytes": args.context_bytes, "stride": args.stride,
        "records": int(counts.sum()), "unique_context_continuations": int(keys.size),
        "max_count": int(counts.max()), "excluded_ranges": exclusions,
        "output": str(args.out),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def evaluate_segment_bits(index: dict, segment: np.ndarray, base_bit_logits: np.ndarray, *,
                          strength: float = 1.0, count_scale: float = 8.0,
                          smoothing: float = 0.5, seed: int = 0) -> dict:
    """Evaluate retrieval against SSCF's causal conditional-bit predictions.

    base_bit_logits[t,b] predicts bit b of segment[t] using only its causal
    prefix. Unlike a 256-way byte softmax, these predictions are available on
    the observed prefix path, so the comparison is made by mixing conditional
    Bernoulli probabilities at each bit and scoring the exact bit sequence.
    """
    y = np.asarray(segment, dtype=np.uint8).reshape(-1)
    z = np.asarray(base_bit_logits, dtype=np.float64)
    if z.shape == (y.size * 8,):
        z = z.reshape(y.size, 8)
    if z.shape != (y.size, 8):
        raise ValueError("base_bit_logits must have shape [len(segment),8] or [len(segment)*8]")
    if not np.all(np.isfinite(z)):
        raise ValueError("base bit logits must be finite")
    cbytes = int(index["context_bytes"] if isinstance(index, dict) else index.context_bytes)
    if strength < 0 or count_scale <= 0:
        raise ValueError("strength must be >= 0 and count_scale must be > 0")
    if y.size <= cbytes:
        raise ValueError("segment is too short for the retrieval context")

    def query(ctx):
        if isinstance(index, dict):
            return query_counts(index, ctx)
        return index.query(ctx)

    windows = np.lib.stride_tricks.sliding_window_view(y, cbytes + 1)
    contexts, targets = windows[:, :cbytes], y[cbytes:]
    base_z = z[cbytes:]
    base_p = 1.0 / (1.0 + np.exp(-np.clip(base_z, -30, 30)))
    counts, totals = query(contexts)
    retrieved = retrieval_distribution(counts, smoothing=smoothing)

    def conditional_path(byte_dist, target_bytes):
        out = np.empty((len(target_bytes), 8), dtype=np.float64)
        for i, (dist, target) in enumerate(zip(byte_dist, target_bytes)):
            prefix = 0
            for bit in range(8):
                width = 1 << (7 - bit)
                lo = prefix * (width << 1)
                mid = lo + width
                m0 = float(dist[lo:mid].sum())
                m1 = float(dist[mid:lo + (width << 1)].sum())
                out[i, bit] = (m1 + 1e-12) / (m0 + m1 + 2e-12)
                prefix = (prefix << 1) | ((int(target) >> (7 - bit)) & 1)
        return out

    retrieval_p = conditional_path(retrieved, targets)
    w = np.clip(strength * totals.astype(np.float64) /
                (totals.astype(np.float64) + count_scale), 0.0, 1.0)[:, None]
    mixed_suffix = (1.0 - w) * base_p + w * retrieval_p

    rng = np.random.default_rng(seed)
    randomized = conditional_path(retrieved[:, rng.permutation(256)], targets)
    wrong_contexts = contexts[rng.permutation(len(contexts))]
    wrong_counts, _ = query(wrong_contexts)
    wrong_retrieval = retrieval_distribution(wrong_counts, smoothing=smoothing)
    mismatched = conditional_path(wrong_retrieval, targets)

    full_base_p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    bits = np.unpackbits(y[:, None], axis=1).astype(np.float64)

    def with_suffix(suffix_p):
        out = full_base_p.copy()
        out[cbytes:] = suffix_p
        return out

    def bpb(probs, target_bits=None):
        probs = np.clip(probs, 1e-12, 1.0 - 1e-12)
        tb = bits if target_bits is None else target_bits
        nll = -(tb * np.log2(probs) + (1.0 - tb) * np.log2(1.0 - probs))
        return float(nll.mean() * 8.0)

    return {
        "n_bytes": int(len(y)),
        "n_retrieval_bytes": int(len(targets)),
        "incumbent_bpb": bpb(full_base_p),
        "retrieval_only_bpb": bpb(retrieval_p, bits[cbytes:]),
        "mixed_bpb": bpb(with_suffix(mixed_suffix)),
        "randomized_retrieval_mixed_bpb": bpb(
            with_suffix((1.0 - w) * base_p + w * randomized)
        ),
        "mismatched_context_mixed_bpb": bpb(
            with_suffix((1.0 - w) * base_p + w * mismatched)
        ),
        "retrieval_coverage": float(np.mean(totals > 0)),
        "mean_matching_observations": float(totals.mean()),
        "median_matching_observations": float(np.median(totals)),
        "strength": float(strength), "count_scale": float(count_scale),
        "smoothing": float(smoothing),
        "scoring": "causal_conditional_bits_full_segment_incumbent_prefix_fallback",
    }
