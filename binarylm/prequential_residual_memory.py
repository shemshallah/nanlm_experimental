"""Causal prequential residual memory for SSCF conditional-bit predictions.

The memory stores signed calibration residuals, not next-byte frequencies.
Training logits must be produced prequentially (before each target updates the
model) or on a source partition disjoint from the model's training data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT = "nan-prequential-bit-residual-v1"


def _validate(contexts, targets, logits, context_bytes=None):
    c = np.asarray(contexts, dtype=np.uint8)
    y = np.asarray(targets, dtype=np.uint8).reshape(-1)
    z = np.asarray(logits, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != len(y):
        raise ValueError("contexts must have shape [N, context_bytes]")
    if context_bytes is not None and c.shape[1] != int(context_bytes):
        raise ValueError("context width mismatch")
    if not 1 <= c.shape[1] <= 6:
        raise ValueError("context_bytes must be in [1,6]")
    if z.shape != (len(y), 8) or not np.all(np.isfinite(z)):
        raise ValueError("logits must be finite with shape [N,8]")
    return c, y, z


def _keys(contexts: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """One key per conditional bit: context || bit-index || observed bit prefix."""
    n, width = contexts.shape
    packed = np.zeros(n, dtype=np.uint64)
    for j in range(width):
        packed = (packed << np.uint64(8)) | contexts[:, j].astype(np.uint64)
    out = np.empty((n, 8), dtype=np.uint64)
    for bit in range(8):
        prefix = (targets.astype(np.uint16) >> (8 - bit)) & ((1 << bit) - 1) if bit else np.zeros(n, np.uint16)
        out[:, bit] = (packed << np.uint64(10)) | (np.uint64(bit) << np.uint64(7)) | prefix.astype(np.uint64)
    return out


def build_residual_memory(contexts, targets, logits, *, protocol: str,
                          source_sha256: str, model_sha256: str):
    """Aggregate residual sums, absolute sums and counts by causal bit-state.

    protocol is deliberately fail-closed: only 'prequential' or 'disjoint'
    prediction streams are accepted. Caller must establish that provenance.
    """
    if protocol not in {"prequential", "disjoint"}:
        raise ValueError("protocol must be 'prequential' or 'disjoint'")
    if not source_sha256 or not model_sha256:
        raise ValueError("source_sha256 and model_sha256 are required")
    c, y, z = _validate(contexts, targets, logits)
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    bits = np.unpackbits(y[:, None], axis=1).astype(np.float64)
    residual = bits - p
    keys = _keys(c, y).reshape(-1)
    r = residual.reshape(-1)
    order = np.argsort(keys, kind="stable")
    sk, sr = keys[order], r[order]
    unique, first, counts = np.unique(sk, return_index=True, return_counts=True)
    sums = np.add.reduceat(sr, first)
    abs_sums = np.add.reduceat(np.abs(sr), first)
    if np.any(counts > np.iinfo(np.uint32).max):
        raise OverflowError("residual support exceeds uint32")
    return {
        "format": FORMAT, "context_bytes": int(c.shape[1]),
        "keys": unique.astype(np.uint64), "residual_sum": sums.astype(np.float64),
        "abs_residual_sum": abs_sums.astype(np.float64),
        "counts": counts.astype(np.uint32), "protocol": protocol,
        "source_sha256": str(source_sha256), "model_sha256": str(model_sha256),
        "records": int(len(y)), "prediction_semantics": "causal-pre-target-bit-logits",
    }


def query_residual_memory(memory: dict, contexts, targets):
    c, y, _ = _validate(contexts, targets, np.zeros((len(targets), 8)), memory["context_bytes"])
    q = _keys(c, y)
    keys = memory["keys"]
    flat = q.reshape(-1)
    pos = np.searchsorted(keys, flat)
    valid = pos < len(keys)
    valid[valid] &= keys[pos[valid]] == flat[valid]
    sums = np.zeros(flat.size, np.float64)
    abs_sums = np.zeros(flat.size, np.float64)
    counts = np.zeros(flat.size, np.uint32)
    sums[valid] = memory["residual_sum"][pos[valid]]
    abs_sums[valid] = memory["abs_residual_sum"][pos[valid]]
    counts[valid] = memory["counts"][pos[valid]]
    shape = (len(y), 8)
    return (sums.reshape(shape), abs_sums.reshape(shape), counts.reshape(shape))


def correct_logits(logits, residual_sum, counts, *, strength=1.0, count_scale=16.0,
                   max_correction=0.15):
    z = np.asarray(logits, dtype=np.float64)
    sums = np.asarray(residual_sum, dtype=np.float64)
    n = np.asarray(counts, dtype=np.float64)
    if z.shape != sums.shape or z.shape != n.shape or z.ndim != 2 or z.shape[1] != 8:
        raise ValueError("logits, residual_sum and counts must share [N,8] shape")
    if strength < 0 or count_scale <= 0 or not 0 < max_correction < 0.5:
        raise ValueError("invalid correction parameters")
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    mean = sums / np.maximum(n, 1.0)
    weight = n / (n + count_scale)
    delta = np.clip(strength * weight * mean, -max_correction, max_correction)
    corrected = np.clip(p + delta, 1e-7, 1 - 1e-7)
    out = np.log(corrected / (1.0 - corrected)).astype(np.float32)
    # Preserve the incumbent bit-for-bit wherever there is no usable evidence.
    active = (n > 0) & (strength > 0)
    return np.where(active, out, np.asarray(logits, dtype=np.float32))


def bit_bpb(logits, targets):
    z = np.asarray(logits, dtype=np.float64)
    y = np.unpackbits(np.asarray(targets, dtype=np.uint8).reshape(-1, 1), axis=1)
    if z.shape != y.shape:
        raise ValueError("logits and target bytes are not aligned")
    # Stable Bernoulli cross entropy in bits per byte (8 bit events per byte).
    return float(np.mean((np.logaddexp(0.0, z) - y * z) / np.log(2.0)) * 8.0)


def evaluate_residual_memory(memory, contexts, targets, logits, *, strength=1.0,
                             count_scale=16.0, max_correction=0.15, seed=0):
    c, y, z = _validate(contexts, targets, logits, memory["context_bytes"])
    sums, abs_sums, counts = query_residual_memory(memory, c, y)
    corrected = correct_logits(z, sums, counts, strength=strength,
                               count_scale=count_scale, max_correction=max_correction)
    rng = np.random.default_rng(seed)
    # Sign-destroyed control preserves each matched state's residual magnitude.
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=sums.shape)
    sign_destroyed = correct_logits(
        z, signs * abs_sums, counts, strength=strength,
        count_scale=count_scale, max_correction=max_correction,
    )
    # Context-mismatch control permutes query contexts while preserving targets/logits.
    wrong_contexts = c[rng.permutation(len(c))]
    wrong_sums, _, wrong_counts = query_residual_memory(memory, wrong_contexts, y)
    mismatched = correct_logits(z, wrong_sums, wrong_counts, strength=strength,
                                count_scale=count_scale, max_correction=max_correction)
    return {
        "incumbent_bpb": bit_bpb(z, y),
        "residual_memory_bpb": bit_bpb(corrected, y),
        "sign_destroyed_control_bpb": bit_bpb(sign_destroyed, y),
        "mismatched_context_control_bpb": bit_bpb(mismatched, y),
        "coverage": float(np.mean(counts > 0)),
        "mean_support": float(counts.mean()),
        "useful_correction_fraction": float(np.mean(
            np.abs(np.unpackbits(y[:, None], axis=1) -
                   1.0 / (1.0 + np.exp(-np.clip(corrected, -30, 30)))) <
            np.abs(np.unpackbits(y[:, None], axis=1) -
                   1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))))
        )),
        "support_bins": {
            label: {
                "n": int(np.sum((counts >= lo) & (counts < hi))),
                "mean_support": float(counts[(counts >= lo) & (counts < hi)].mean()) if np.any((counts >= lo) & (counts < hi)) else 0.0,
            }
            for label, lo, hi in (("0", 0, 1), ("1", 1, 2), ("2-4", 2, 5), ("5-16", 5, 17), ("17+", 17, 2**32))
        },
    }


def save_residual_memory(path, memory):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, format=np.asarray(memory["format"]),
        context_bytes=np.asarray(memory["context_bytes"], np.int32),
        keys=memory["keys"], residual_sum=memory["residual_sum"],
        abs_residual_sum=memory["abs_residual_sum"], counts=memory["counts"],
        protocol=np.asarray(memory["protocol"]),
        source_sha256=np.asarray(memory["source_sha256"]),
        model_sha256=np.asarray(memory["model_sha256"]),
        records=np.asarray(memory["records"], np.int64),
        prediction_semantics=np.asarray(memory["prediction_semantics"]),
    )


def load_residual_memory(path):
    with np.load(path, allow_pickle=False) as z:
        if str(z["format"].item()) != FORMAT:
            raise ValueError("unsupported residual-memory format")
        memory = {k: z[k].copy() for k in (
            "keys", "residual_sum", "abs_residual_sum", "counts"
        )}
        memory.update({
            "format": FORMAT, "context_bytes": int(z["context_bytes"]),
            "protocol": str(z["protocol"].item()),
            "source_sha256": str(z["source_sha256"].item()),
            "model_sha256": str(z["model_sha256"].item()),
            "records": int(z["records"]),
            "prediction_semantics": str(z["prediction_semantics"].item()),
        })
    if memory["protocol"] not in {"prequential", "disjoint"}:
        raise ValueError("invalid residual provenance protocol")
    n = len(memory["keys"])
    if any(memory[k].shape != (n,) for k in ("residual_sum", "abs_residual_sum", "counts")):
        raise ValueError("corrupt residual memory arrays")
    if n > 1 and np.any(memory["keys"][1:] <= memory["keys"][:-1]):
        raise ValueError("residual keys are not strictly sorted")
    return memory


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def exclude_source_segments(segment_names, source_name, paired_source_name):
    """Return evaluation names after removing a source and its paired derivative."""
    names = list(segment_names)
    if source_name == paired_source_name:
        raise ValueError("source and paired derivative must be distinct")
    if source_name not in names:
        raise ValueError("memory source is absent from candidate segments")
    excluded = {source_name, paired_source_name}
    return [name for name in names if name not in excluded]
