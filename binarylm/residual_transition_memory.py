"""Causal second-order predictor of conditional-bit residuals."""
from __future__ import annotations
import numpy as np
from binarylm.prequential_residual_memory import _validate, _keys, correct_logits, bit_bpb

FORMAT = "nan-residual-transition-v1"
_THRESHOLDS = np.asarray([0.25, 0.75, 1.5], dtype=np.float64)


def surprise_signature(targets, logits):
    """Pack eight two-bit ordinal bins of previous-byte realized surprisal."""
    y = np.asarray(targets, dtype=np.uint8).reshape(-1)
    z = np.asarray(logits, dtype=np.float64)
    if z.shape != (len(y), 8) or not np.all(np.isfinite(z)):
        raise ValueError("logits must be finite with shape [N,8]")
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    bits = np.unpackbits(y[:, None], axis=1).astype(np.float64)
    realized_p = np.where(bits > 0, p, 1.0 - p)
    surprise = -np.log2(np.clip(realized_p, 1e-12, 1.0))
    bins = np.digitize(surprise, _THRESHOLDS).astype(np.uint16)
    shifts = (np.arange(8, dtype=np.uint16) * 2)[None, :]
    return np.bitwise_or.reduce(bins << shifts, axis=1).astype(np.uint16)


def _transition_keys(contexts, targets, previous_signature):
    base = _keys(contexts, targets)
    sig = np.asarray(previous_signature, dtype=np.uint64).reshape(-1)
    if len(sig) != len(base):
        raise ValueError("previous_signature length mismatch")
    return (base << np.uint64(16)) | sig[:, None]


def build_transition_memory(contexts, targets, logits, *, protocol,
                            source_sha256, model_sha256):
    if protocol not in {"prequential", "disjoint"}:
        raise ValueError("protocol must be 'prequential' or 'disjoint'")
    if not source_sha256 or not model_sha256:
        raise ValueError("source_sha256 and model_sha256 are required")
    c, y, z = _validate(contexts, targets, logits)
    if c.shape[1] > 4:
        raise ValueError("transition keys support context_bytes in [1,4]")
    if len(y) < 2:
        raise ValueError("at least two bytes are required")
    sig = surprise_signature(y[:-1], z[:-1])
    keys = _transition_keys(c[1:], y[1:], sig).reshape(-1)
    p = 1.0 / (1.0 + np.exp(-np.clip(z[1:], -30.0, 30.0)))
    bits = np.unpackbits(y[1:, None], axis=1).astype(np.float64)
    residual = (bits - p).reshape(-1)
    order = np.argsort(keys, kind="stable")
    sk, sr = keys[order], residual[order]
    unique, first, counts = np.unique(sk, return_index=True, return_counts=True)
    if np.any(counts > np.iinfo(np.uint32).max):
        raise OverflowError("transition support exceeds uint32")
    return {
        "format": FORMAT, "context_bytes": int(c.shape[1]),
        "keys": unique.astype(np.uint64),
        "residual_sum": np.add.reduceat(sr, first).astype(np.float64),
        "abs_residual_sum": np.add.reduceat(np.abs(sr), first).astype(np.float64),
        "counts": counts.astype(np.uint32), "protocol": protocol,
        "source_sha256": str(source_sha256), "model_sha256": str(model_sha256),
        "records": int(len(y) - 1),
        "state_semantics": "previous-byte-realized-surprisal-4x2bit",
    }


def query_transition_memory(memory, contexts, targets, logits):
    c, y, z = _validate(contexts, targets, logits, memory["context_bytes"])
    n = len(y)
    sums = np.zeros((n, 8), dtype=np.float64)
    abs_sums = np.zeros((n, 8), dtype=np.float64)
    counts = np.zeros((n, 8), dtype=np.uint32)
    if n < 2 or len(memory["keys"]) == 0:
        return sums, abs_sums, counts
    sig = surprise_signature(y[:-1], z[:-1])
    q = _transition_keys(c[1:], y[1:], sig).reshape(-1)
    keys = memory["keys"]
    pos = np.searchsorted(keys, q)
    valid = pos < len(keys)
    valid[valid] &= keys[pos[valid]] == q[valid]
    sums[1:].reshape(-1)[valid] = memory["residual_sum"][pos[valid]]
    abs_sums[1:].reshape(-1)[valid] = memory["abs_residual_sum"][pos[valid]]
    counts[1:].reshape(-1)[valid] = memory["counts"][pos[valid]]
    return sums, abs_sums, counts


def evaluate_transition_memory(memory, contexts, targets, logits, *,
                               strength=0.2, count_scale=64.0,
                               max_correction=0.15, seed=0, include_controls=True):
    c, y, z = _validate(contexts, targets, logits, memory["context_bytes"])
    sums, abs_sums, counts = query_transition_memory(memory, c, y, z)
    corrected = correct_logits(z, sums, counts, strength=strength,
                               count_scale=count_scale, max_correction=max_correction)
    result = {
        "incumbent_bpb": bit_bpb(z, y), "transition_bpb": bit_bpb(corrected, y),
        "coverage": float(np.mean(counts[1:] > 0)) if len(y) > 1 else 0.0,
        "mean_support": float(counts.mean()), "corrected_logits": corrected,
    }
    if include_controls:
        rng = np.random.default_rng(seed)
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=sums.shape)
        sign_control = correct_logits(z, signs * abs_sums, counts, strength=strength,
                                      count_scale=count_scale, max_correction=max_correction)
        if len(c) > 1:
            perm = rng.permutation(len(c) - 1) + 1
            wrong_c = c.copy()
            wrong_c[1:] = c[perm]
            wrong_sums, _, wrong_counts = query_transition_memory(memory, wrong_c, y, z)
        else:
            wrong_sums, wrong_counts = sums, counts
        mismatch = correct_logits(z, wrong_sums, wrong_counts, strength=strength,
                                  count_scale=count_scale, max_correction=max_correction)
        result.update({
            "sign_destroyed_control_bpb": bit_bpb(sign_control, y),
            "mismatched_context_control_bpb": bit_bpb(mismatch, y),
        })
    return result
