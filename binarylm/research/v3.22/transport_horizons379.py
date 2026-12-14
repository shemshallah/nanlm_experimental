"""v3.79 research: genuine multi-horizon byte transport.

This module is deliberately an evidence generator, not another outer router.
It builds one 16-byte suffix index and queries true nested horizons (2, 4, 8,
12, 16 bytes). Each deeper conditional is shrunk into its parent posterior
using effective independent support. The returned law is a single normalized
byte distribution. All index positions precede the prediction target.

No existing checkpoint or transport365 interface is modified here.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from numba import njit

HORIZONS = (2, 4, 8, 12, 16)
INDEX_DTYPE = np.dtype([("hi", "<u8"), ("lo", "<u8"), ("pos", "<u4")])


@njit(cache=True)
def _build_records(raw: np.ndarray, stride: int) -> np.ndarray:
    count = (len(raw) - 16 + stride - 1) // stride
    rows = np.empty(count, dtype=INDEX_DTYPE)
    k = 0
    for end in range(16, len(raw), stride):
        hi = np.uint64(0)
        lo = np.uint64(0)
        for j in range(8):
            hi = (hi << np.uint64(8)) | np.uint64(raw[end - 1 - j])
            lo = (lo << np.uint64(8)) | np.uint64(raw[end - 9 - j])
        rows[k]["hi"] = hi
        rows[k]["lo"] = lo
        rows[k]["pos"] = end
        k += 1
    return rows


def _key16(raw: np.ndarray, end: int) -> tuple[int, int]:
    b = raw[end - 16:end]
    b = b[::-1].copy()  # newest byte is the most significant key byte
    return int.from_bytes(b[:8].tobytes(), "big"), int.from_bytes(b[8:].tobytes(), "big")


def _prefix_bounds(hi: int, lo: int, n: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    # Big-endian 128-bit key, with all bytes after the requested suffix zeroed.
    shift = 8 * (16 - n)
    key = (hi << 64) | lo
    low = (key >> shift) << shift
    high = low | ((1 << shift) - 1)
    return ((low >> 64, low & ((1 << 64) - 1), 0),
            (high >> 64, high & ((1 << 64) - 1), 2**32 - 1))



def _record_key(value: tuple[int, int, int]):
    """NumPy 2.x requires a structured scalar, not a Python tuple."""
    return np.asarray(value, dtype=INDEX_DTYPE)[()]

def effective_sample_size(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    s = float(w.sum())
    q = float(np.square(w).sum())
    return 0.0 if s <= 0 or q <= 0 else s * s / q


@dataclass
class HorizonEvidence:
    probabilities: np.ndarray       # [5, 256], each row normalized
    counts: np.ndarray              # causal match count in the stride-sampled index
    sampled_counts: np.ndarray      # candidates actually examined per horizon
    effective: np.ndarray           # independent effective support
    entropy: np.ndarray             # continuation entropy, bits
    distances: np.ndarray           # mean match distance, bytes
    weights: np.ndarray             # posterior mass assigned to each horizon
    fused: np.ndarray               # [256], normalized final byte distribution


class MultiHorizonIndex:
    """Exact nested suffix index over raw bytes; no tokenizer or word table."""

    def __init__(self, raw: np.ndarray, max_candidates: int = 1024,
                 independence_gap: int = 4096, alpha: float = 8.0,
                 max_index_records: int = 5_000_000):
        self.raw = np.ascontiguousarray(raw, dtype=np.uint8)
        if len(self.raw) <= 16 or len(self.raw) >= 2**32:
            raise ValueError("corpus must contain 17..2^32-1 bytes")
        self.max_candidates = int(max_candidates)
        self.max_index_records = int(max_index_records)
        self.independence_gap = int(independence_gap)
        self.alpha = float(alpha)
        if self.max_candidates < 1 or self.independence_gap < 1 or self.alpha <= 0 or self.max_index_records < 1:
            raise ValueError("invalid retrieval controls")
        # Bound index memory independently of corpus size: 5M records x
        # 20 bytes is about 100 MB, not a multi-gigabyte full-byte index.
        stride = max(1, (len(self.raw) - 16 + self.max_index_records - 1)
                     // self.max_index_records)
        rows = _build_records(self.raw, stride)
        rows.sort(order=("hi", "lo", "pos"), kind="quicksort")
        self.index_stride = stride
        self.records = rows
        self.hi = rows["hi"]
        self.lo = rows["lo"]
        self.pos = rows["pos"]
        for a in (self.raw, self.records, self.hi, self.lo, self.pos):
            a.flags.writeable = False

    def _matches(self, context: np.ndarray, n: int, before: int) -> np.ndarray:
        suffix = np.ascontiguousarray(context[-n:], dtype=np.uint8)
        padded = np.zeros(16, dtype=np.uint8)
        padded[:n] = suffix[::-1]  # newest-first prefix key
        hi = int.from_bytes(padded[:8].tobytes(), "big")
        lo = int.from_bytes(padded[8:].tobytes(), "big")
        lower, upper = _prefix_bounds(hi, lo, n)
        left = np.searchsorted(self.records, _record_key(lower), side="left")
        causal_upper = (upper[0], upper[1], min(upper[2], max(0, before - 1)))
        right = np.searchsorted(self.records, _record_key(causal_upper), side="right")
        count = right - left
        if count <= 0:
            return np.empty(0, dtype=np.int64)
        k = min(count, self.max_candidates)
        # Deterministic stratified sampling across the causal occurrence range.
        ix = left + ((np.arange(k, dtype=np.int64) * count) // k)
        return self.pos[ix].astype(np.int64)

    def predict(self, context: np.ndarray, prior: np.ndarray | None = None,
                before: int | None = None) -> HorizonEvidence:
        context = np.asarray(context, dtype=np.uint8)
        if len(context) < 16:
            raise ValueError("at least 16 context bytes required")
        before = len(self.raw) if before is None else int(before)
        if before < 0 or before > len(self.raw):
            raise ValueError("before must be a corpus byte offset")
        p0 = np.full(256, 1.0 / 256.0) if prior is None else np.asarray(prior, dtype=np.float64)
        if p0.shape != (256,) or np.any(p0 < 0) or not np.isfinite(p0).all() or p0.sum() <= 0:
            raise ValueError("prior must be a finite nonnegative 256-way distribution")
        p0 = p0 / p0.sum()
        laws = np.empty((len(HORIZONS), 256), dtype=np.float64)
        counts = np.zeros(len(HORIZONS), dtype=np.float64)
        sampled_counts = np.zeros(len(HORIZONS), dtype=np.float64)
        ess = np.zeros(len(HORIZONS), dtype=np.float64)
        entropy = np.full(len(HORIZONS), 8.0, dtype=np.float64)
        distances = np.full(len(HORIZONS), float(len(self.raw)), dtype=np.float64)
        parent = p0.copy()
        for j, n in enumerate(HORIZONS):
            positions = self._matches(context, n, before)
            # Distinguish corpus coverage from the bounded sample actually
            # examined. _matches returns only sampled positions.
            suffix = np.ascontiguousarray(context[-n:], dtype=np.uint8)[::-1]
            padded = np.zeros(16, dtype=np.uint8)
            padded[:n] = suffix
            qhi = int.from_bytes(padded[:8].tobytes(), "big")
            qlo = int.from_bytes(padded[8:].tobytes(), "big")
            lower, upper = _prefix_bounds(qhi, qlo, n)
            left = np.searchsorted(self.records, _record_key(lower), side="left")
            causal_upper = (upper[0], upper[1], min(upper[2], max(0, before - 1)))
            right = np.searchsorted(self.records, _record_key(causal_upper), side="right")
            counts[j] = max(0, int(right - left))
            sampled_counts[j] = len(positions)
            if len(positions):
                # One observation per temporal neighborhood prevents a copied
                # passage from masquerading as many independent documents.
                order = np.argsort(positions)
                selected = []
                last = -self.independence_gap
                for pos in positions[order]:
                    if int(pos) - last >= self.independence_gap:
                        selected.append(int(pos))
                        last = int(pos)
                selected = np.asarray(selected, dtype=np.int64)
                # Recency is useful but bounded; weights remain interpretable.
                age = (before - selected).astype(np.float64)
                w = 1.0 / np.sqrt(1.0 + age / max(1, len(self.raw) * 0.05))
                c = np.bincount(self.raw[selected], weights=w, minlength=256)
                ess[j] = effective_sample_size(w)
                distances[j] = float(np.average(age, weights=w))
                total = float(c.sum())
                if total:
                    q = c / total
                    nz = q > 0
                    entropy[j] = float(-(q[nz] * np.log2(q[nz])).sum())
                    # One empirical-Bayes update. Convert weighted counts to
                    # an effective-count likelihood, then shrink exactly once
                    # toward the previous (shorter-horizon) posterior.
                    child = (ess[j] * q + self.alpha * parent) / (ess[j] + self.alpha)
                    child = np.maximum(child, 1e-15)
                    parent = child / child.sum()
            laws[j] = parent
        # Horizons are a nested Bayesian update chain, not independent
        # experts. The final posterior already contains every shorter-tier
        # prior; averaging the nested posteriors would count the same evidence
        # repeatedly. weights is diagnostic marginal-support strength only.
        weights = ess / (ess + self.alpha)
        fused = np.maximum(laws[-1], 1e-12)
        fused /= fused.sum()
        return HorizonEvidence(laws, counts, sampled_counts, ess, entropy, distances, weights, fused)



def byte_distribution_to_bit_log_probs(probabilities: np.ndarray,
                                       observed_byte: int) -> np.ndarray:
    """Factor a 256-way byte law into exact sequential bit conditionals.

    Returns [8,2] log probabilities in MSB-first order, conditioning each
    bit on the already-observed prefix of this byte. The chain product for
    observed_byte is exactly its original byte probability.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    if p.shape != (256,) or not np.isfinite(p).all() or np.any(p < 0) or p.sum() <= 0:
        raise ValueError("probabilities must be a finite nonnegative 256-way law")
    if not 0 <= int(observed_byte) <= 255:
        raise ValueError("observed_byte must be in [0,255]")
    p = p / p.sum()
    values = np.arange(256, dtype=np.uint8)
    bits = np.unpackbits(values[:, None], axis=1)
    observed = np.unpackbits(np.array([observed_byte], dtype=np.uint8))
    out = np.empty((8, 2), dtype=np.float64)
    prefix = np.ones(256, dtype=bool)
    for i in range(8):
        denom = float(p[prefix].sum())
        if denom <= 0:
            raise ValueError("observed prefix has zero probability")
        for bit in (0, 1):
            mass = float(p[prefix & (bits[:, i] == bit)].sum())
            out[i, bit] = math.log(max(mass / denom, 1e-300))
        prefix &= bits[:, i] == observed[i]
    return out

def retrieval_curriculum(step: int, total_steps: int) -> dict[str, float]:
    """Smoothly reduce retrieval dependence without starving it of training."""
    if total_steps <= 0 or not 0 <= step < total_steps:
        raise ValueError("step must be inside the training run")
    t = step / max(1, total_steps - 1)
    # Native-only and corrupted views are training perturbations, never eval.
    return {
        "full": 0.70 - 0.15 * t,
        "retrieval_suppressed": 0.20 + 0.10 * t,
        "retrieval_corrupted": 0.10 + 0.05 * t,
    }


def hard_case_weights(native_nll: np.ndarray, transport_nll: np.ndarray,
                      target_nll: np.ndarray | None = None) -> np.ndarray:
    """Bounded importance weights for complementary errors; mean is one."""
    n = np.asarray(native_nll, dtype=np.float64)
    r = np.asarray(transport_nll, dtype=np.float64)
    if n.shape != r.shape or not np.isfinite(n).all() or not np.isfinite(r).all():
        raise ValueError("paired finite NLL arrays required")
    # Reward cases where one source rescues the other; retain both-wrong cases.
    rescue = np.abs(n - r)
    jointly_hard = np.minimum(n, r)
    w = 1.0 + 0.35 * np.tanh(rescue) + 0.20 * np.tanh(jointly_hard)
    w = np.clip(w, 0.5, 2.0)
    return w / max(float(w.mean()), 1e-12)


def self_test() -> None:
    # Two independent copies of a motif separated beyond the deduplication
    # radius provide a known continuation; an immediate duplicate is ignored.
    motif = np.frombuffer(b"the quick brown fox jumps over the ", dtype=np.uint8)
    raw = np.concatenate((motif, np.frombuffer(b"alpha ", dtype=np.uint8),
                          motif, np.frombuffer(b"beta ", dtype=np.uint8),
                          np.tile(np.frombuffer(b"ordinary text stream ", dtype=np.uint8), 80)))
    index = MultiHorizonIndex(raw, max_candidates=128, independence_gap=32)
    context = np.concatenate((np.frombuffer(b"prefix ", dtype=np.uint8), motif))[-16:]
    out = index.predict(context)
    assert out.probabilities.shape == (5, 256)
    assert np.allclose(out.probabilities.sum(-1), 1.0, atol=1e-10)
    assert np.isclose(out.fused.sum(), 1.0)
    assert np.isfinite(out.fused).all() and np.all(out.fused >= 0)
    assert np.all(out.effective <= out.sampled_counts + 1e-9)
    assert np.all(out.sampled_counts <= out.counts + 1e-9)
    assert np.all(out.counts.astype(np.int64) % 1 == 0)
    # Force bounded stride sampling and verify indexed count is distinct from
    # the candidate budget while all candidate positions remain causal.
    bounded = MultiHorizonIndex(raw, max_candidates=3, independence_gap=1,
                                max_index_records=32)
    bounded_out = bounded.predict(context, before=len(raw))
    assert bounded.index_stride > 1
    assert np.all(bounded_out.sampled_counts <= 3)
    assert np.all(bounded_out.sampled_counts <= bounded_out.counts)
    assert np.isclose(effective_sample_size(np.ones(4)), 4.0)
    # A future-only occurrence must not enter a prediction cut off before it.
    repeated = np.concatenate((motif, np.frombuffer(b"tail", dtype=np.uint8), motif))
    causal = MultiHorizonIndex(repeated, max_candidates=256, independence_gap=1)
    ctx = repeated[4:20]
    full = causal.predict(ctx, before=len(repeated))
    past = causal.predict(ctx, before=24)
    assert np.all(past.counts <= full.counts)
    changed_future = repeated.copy()
    changed_future[24:] ^= np.uint8(0xA5)
    causal_changed = MultiHorizonIndex(changed_future, max_candidates=256, independence_gap=1)
    past_changed = causal_changed.predict(ctx, before=24)
    assert np.array_equal(past.counts, past_changed.counts)
    assert np.allclose(past.fused, past_changed.fused, atol=1e-12), "future corpus bytes changed a past-cutoff prediction"
    # The final posterior is exactly the deepest node in the nested update.
    assert np.allclose(out.fused, out.probabilities[-1], atol=1e-12)
    # Byte-to-bit factorization must preserve the exact observed-byte mass.
    probe = np.random.default_rng(37901).uniform(0.01, 1.0, 256)
    probe /= probe.sum()
    observed = 173
    bit_lp = byte_distribution_to_bit_log_probs(probe, observed)
    observed_bits = np.unpackbits(np.array([observed], dtype=np.uint8))
    chain_nll = sum(bit_lp[i, int(observed_bits[i])] for i in range(8))
    assert np.isclose(np.exp(chain_nll), probe[observed], rtol=1e-10, atol=1e-14)
    a = retrieval_curriculum(0, 100)
    b = retrieval_curriculum(99, 100)
    assert np.isclose(sum(a.values()), 1.0) and np.isclose(sum(b.values()), 1.0)
    w = hard_case_weights(np.array([1., 4., 2.]), np.array([4., 1., 3.]))
    assert np.isclose(w.mean(), 1.0) and np.all(w > 0)
    print("HORIZON_TRANSPORT_SELF_TEST_PASS",
          {"index_records": len(index.records), "index_stride": index.index_stride,
           "counts": out.counts.tolist(), "sampled": out.sampled_counts.tolist(),
           "ess": out.effective.tolist(),
           "entropy": out.entropy.tolist(), "weights": out.weights.tolist()})


if __name__ == "__main__":
    self_test()
