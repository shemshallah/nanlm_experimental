"""Temporal conditional-bit residual field.

Stores residual sufficient statistics by causal state and chronological block.
At query time it applies exponential recency weighting and a sign-coherence
gate: persistent errors survive, alternating errors cancel, and stale regimes
lose influence. This is an inference-time research component only.
"""
from __future__ import annotations

import numpy as np

from binarylm.prequential_residual_memory import _validate, _keys, correct_logits, bit_bpb

FORMAT = "nan-temporal-bit-residual-v1"


def build_temporal_residual_memory(contexts, targets, logits, *, block_size=256,
                                   protocol, source_sha256, model_sha256):
    if protocol not in {"prequential", "disjoint"}:
        raise ValueError("protocol must be 'prequential' or 'disjoint'")
    if not source_sha256 or not model_sha256:
        raise ValueError("source_sha256 and model_sha256 are required")
    if int(block_size) <= 0:
        raise ValueError("block_size must be positive")
    c, y, z = _validate(contexts, targets, logits)
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    residual = np.unpackbits(y[:, None], axis=1).astype(np.float64) - p
    keys = _keys(c, y).reshape(-1)
    blocks = np.repeat(np.arange(len(y), dtype=np.int64) // int(block_size), 8)
    r = residual.reshape(-1)
    order = np.lexsort((blocks, keys))
    sk, sb, sr = keys[order], blocks[order], r[order]
    # Aggregate each (causal state, chronological block) independently.
    starts = np.r_[0, np.flatnonzero((sk[1:] != sk[:-1]) | (sb[1:] != sb[:-1])) + 1]
    unique_keys, unique_blocks = sk[starts], sb[starts]
    sums = np.add.reduceat(sr, starts)
    abs_sums = np.add.reduceat(np.abs(sr), starts)
    counts = np.diff(np.r_[starts, len(sr)]).astype(np.uint32)
    return {
        "format": FORMAT, "context_bytes": int(c.shape[1]),
        "keys": unique_keys.astype(np.uint64), "blocks": unique_blocks.astype(np.int32),
        "residual_sum": sums, "abs_residual_sum": abs_sums, "counts": counts,
        "latest_block": int(blocks.max(initial=0)), "block_size": int(block_size),
        "protocol": protocol, "source_sha256": str(source_sha256),
        "model_sha256": str(model_sha256), "records": int(len(y)),
    }


def query_temporal_residual_memory(memory, contexts, targets, *, decay_rate=0.35):
    if decay_rate < 0:
        raise ValueError("decay_rate must be nonnegative")
    c, y, _ = _validate(contexts, targets, np.zeros((len(targets), 8)),
                        memory["context_bytes"])
    q = _keys(c, y).reshape(-1)
    keys, blocks = memory["keys"], memory["blocks"]
    if len(keys) == 0:
        shape = (len(y), 8)
        zeros = np.zeros(shape, np.float64)
        return zeros, zeros.copy(), zeros.copy()

    # Collapse each key's chronological blocks once, then vectorized lookup.
    # This avoids a Python loop over every predicted bit during grid search.
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    unique_keys = keys[starts]
    age = memory["latest_block"] - blocks.astype(np.int64)
    weights = np.exp(-decay_rate * age)
    weighted_sum = np.add.reduceat(weights * memory["residual_sum"], starts)
    weighted_abs = np.add.reduceat(weights * memory["abs_residual_sum"], starts)
    weighted_count = np.add.reduceat(weights * memory["counts"].astype(np.float64), starts)

    pos = np.searchsorted(unique_keys, q)
    valid = pos < len(unique_keys)
    valid[valid] &= unique_keys[pos[valid]] == q[valid]
    means = np.zeros(len(q), np.float64)
    support = np.zeros(len(q), np.float64)
    coherence = np.zeros(len(q), np.float64)
    means[valid] = weighted_sum[pos[valid]] / np.maximum(weighted_count[pos[valid]], 1e-12)
    support[valid] = weighted_count[pos[valid]]
    coherence[valid] = np.abs(weighted_sum[pos[valid]]) / np.maximum(
        weighted_abs[pos[valid]], 1e-12)
    shape = (len(y), 8)
    return means.reshape(shape), support.reshape(shape), coherence.reshape(shape)

def correct_temporal_logits(logits, residual_mean, support, coherence, *,
                            strength=1.0, count_scale=16.0,
                            max_correction=0.15, min_coherence=0.15):
    if not 0 <= min_coherence <= 1:
        raise ValueError("min_coherence must be in [0,1]")
    gate = np.where(coherence >= min_coherence, coherence, 0.0)
    # correct_logits accepts integer-style support and divides its input
    # sum by max(n, 1). Temporal decay can make effective support fractional,
    # so preserve the weighted mean explicitly while retaining fractional n
    # for the confidence term n/(n+count_scale).
    weighted_sum = residual_mean * np.maximum(support, 1.0)
    corrected = correct_logits(
        logits, weighted_sum * gate, support,
        strength=strength, count_scale=count_scale,
        max_correction=max_correction,
    )
    active = (support > 0) & (gate > 0) & (np.abs(residual_mean) > 0) & (strength > 0)
    return np.where(active, corrected, np.asarray(logits, dtype=np.float32))


def evaluate_temporal_residual_memory(memory, contexts, targets, logits, *,
                                      strength=1.0, count_scale=16.0,
                                      decay_rate=0.35, min_coherence=0.15, seed=0,
                                      include_controls=True):
    mean, support, coherence = query_temporal_residual_memory(
        memory, contexts, targets, decay_rate=decay_rate)
    corrected = correct_temporal_logits(
        logits, mean, support, coherence, strength=strength,
        count_scale=count_scale, min_coherence=min_coherence)
    control_metrics = {}
    if include_controls:
        rng = np.random.default_rng(seed)
        sign_memory = dict(memory)
        sign_memory["residual_sum"] = (
            rng.choice(np.asarray([-1.0, 1.0]), size=len(memory["keys"]))
            * memory["abs_residual_sum"]
        )
        sm, ss, sc = query_temporal_residual_memory(
            sign_memory, contexts, targets, decay_rate=decay_rate)
        sign_logits = correct_temporal_logits(
            logits, sm, ss, sc, strength=strength, count_scale=count_scale,
            min_coherence=min_coherence)
        c = np.asarray(contexts, dtype=np.uint8)
        y = np.asarray(targets, dtype=np.uint8).reshape(-1)
        wrong_contexts = c[rng.permutation(len(c))]
        wm, ws, wc = query_temporal_residual_memory(
            memory, wrong_contexts, y, decay_rate=decay_rate)
        wrong_logits = correct_temporal_logits(
            logits, wm, ws, wc, strength=strength, count_scale=count_scale,
            min_coherence=min_coherence)
        control_metrics = {
            "sign_destroyed_control_bpb": bit_bpb(sign_logits, targets),
            "mismatched_context_control_bpb": bit_bpb(wrong_logits, targets),
        }
    return {
        "incumbent_bpb": bit_bpb(logits, targets),
        "temporal_bpb": bit_bpb(corrected, targets),
        **control_metrics,
        "coverage": float(np.mean(support > 0)),
        "mean_support": float(support.mean()),
        "mean_coherence": float(coherence[support > 0].mean()) if np.any(support > 0) else 0.0,
        "suppressed_fraction": float(np.mean((support > 0) & (coherence < min_coherence))),
        "corrected_logits": corrected,
    }
