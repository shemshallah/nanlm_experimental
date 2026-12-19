"""Segment-local online conditional-bit residual memory with hierarchical backoff.

Every segment starts with an empty memory. Each bit is predicted before its
target is observed; its incumbent residual is inserted immediately afterward.
The hierarchy backs off from longer byte contexts to shorter contexts and
finally a context-free bit/prefix state.
"""
from __future__ import annotations

import numpy as np

from binarylm.prequential_residual_memory import bit_bpb

FORMAT = "nan-online-hierarchical-residual-v1"


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _state(context, bit, prefix, width):
    if width:
        packed = 0
        for v in context[-width:]:
            packed = (packed << 8) | int(v)
    else:
        packed = 0
    return (packed, int(bit), int(prefix))


def _validate(contexts, targets, logits):
    c = np.asarray(contexts, dtype=np.uint8)
    y = np.asarray(targets, dtype=np.uint8).reshape(-1)
    z = np.asarray(logits, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != len(y):
        raise ValueError("contexts must have shape [N,C]")
    if not 1 <= c.shape[1] <= 6:
        raise ValueError("context width must be in [1,6]")
    if z.shape != (len(y), 8) or not np.all(np.isfinite(z)):
        raise ValueError("logits must be finite with shape [N,8]")
    return c, y, z


def evaluate_online_residual_memory(contexts, targets, logits, *,
                                    hierarchy_widths=(2,),
                                    strength=0.2, count_scale=64.0,
                                    min_support=2, min_coherence=0.15,
                                    max_correction=0.15, control="none", seed=0):
    """Causal online evaluation; memory is reset at the start of this segment.

    hierarchy_widths is ordered most-specific to broadest. (2,) is the
    exact-context online baseline; (4,2,1,0) is hierarchical backoff.
    Residual updates always use incumbent probabilities, never corrected
    probabilities, so the adaptive layer cannot train on its own intervention.
    """
    c, y, z = _validate(contexts, targets, logits)
    widths = tuple(int(w) for w in hierarchy_widths)
    if not widths or any(w < 0 or w > c.shape[1] for w in widths):
        raise ValueError("hierarchy widths must be nonempty and within context width")
    if tuple(sorted(widths, reverse=True)) != widths:
        raise ValueError("hierarchy widths must be ordered descending")
    if strength < 0 or count_scale <= 0 or min_support < 1:
        raise ValueError("invalid correction/support parameters")
    if not 0 <= min_coherence <= 1 or not 0 < max_correction < 0.5:
        raise ValueError("invalid coherence/correction bound")

    # state -> [signed residual sum, absolute residual sum, support]
    if control not in {"none", "sign_destroyed", "context_mismatch"}:
        raise ValueError("control must be none, sign_destroyed, or context_mismatch")
    rng = np.random.default_rng(seed)
    memories = [dict() for _ in widths]
    lookup_contexts = c if control != "context_mismatch" else c[rng.permutation(len(c))]
    corrected = z.copy()
    selected = np.full((len(y), 8), -1, dtype=np.int8)
    support_out = np.zeros((len(y), 8), dtype=np.uint32)
    coherence_out = np.zeros((len(y), 8), dtype=np.float32)
    incumbent_p = _sigmoid(z)

    for i in range(len(y)):
        byte = int(y[i])
        prefix = 0
        for bit in range(8):
            target_bit = (byte >> (7 - bit)) & 1
            p0 = float(incumbent_p[i, bit])
            chosen = -1
            chosen_stats = None
            for level, width in enumerate(widths):
                key = _state(lookup_contexts[i], bit, prefix, width)
                stats = memories[level].get(key)
                if stats is None:
                    continue
                total, absolute, count = stats
                coherence = abs(total) / max(absolute, 1e-12)
                if count >= min_support and coherence >= min_coherence:
                    chosen, chosen_stats = level, (total, absolute, count, coherence)
                    break

            if chosen_stats is not None and strength > 0:
                total, absolute, count, coherence = chosen_stats
                mean = total / count
                confidence = count / (count + count_scale)
                delta = np.clip(strength * confidence * coherence * mean,
                                -max_correction, max_correction)
                p1 = float(np.clip(p0 + delta, 1e-7, 1.0 - 1e-7))
                corrected[i, bit] = np.log(p1 / (1.0 - p1))
                selected[i, bit] = chosen
                support_out[i, bit] = count
                coherence_out[i, bit] = coherence

            # Strict prequential update: reveal this bit only after prediction.
            residual = float(target_bit - p0)
            if control == "sign_destroyed":
                residual = float(rng.choice((-1.0, 1.0)) * abs(residual))
            for level, width in enumerate(widths):
                key = _state(c[i], bit, prefix, width)
                stats = memories[level].get(key)
                if stats is None:
                    memories[level][key] = [residual, abs(residual), 1]
                else:
                    stats[0] += residual
                    stats[1] += abs(residual)
                    stats[2] += 1
            prefix = (prefix << 1) | target_bit

    # Score directly from the corrected logits, with byte-aligned bit order.
    result = {
        "incumbent_bpb": bit_bpb(z, y),
        "online_bpb": bit_bpb(corrected, y),
        "delta_bpb": bit_bpb(corrected, y) - bit_bpb(z, y),
        "coverage": float(np.mean(selected >= 0)),
        "mean_selected_support": float(support_out[selected >= 0].mean()) if np.any(selected >= 0) else 0.0,
        "mean_selected_coherence": float(coherence_out[selected >= 0].mean()) if np.any(selected >= 0) else 0.0,
        "backoff_histogram": {
            str(level): int(np.sum(selected == level)) for level in range(len(widths))
        },
        "uncovered_bits": int(np.sum(selected < 0)),
        "control": control,
        "corrected_logits": corrected.astype(np.float32),
    }
    return result
