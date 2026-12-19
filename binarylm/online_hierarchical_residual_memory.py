"""Segment-local hierarchical online residual memory in the original masked protocol.

Exact reference semantics are defined by ``binarylm.online_residual_memory``:
canonical evidence mask gates both correction and memory updates, full raw byte
streams build causal keys, and a state with one prior observation is sufficient.
The hierarchy keeps those rules identical at every level; only the context
width that supplies a correction differs.
"""
from __future__ import annotations

import math

import numpy as np

from binarylm.online_residual_memory import build_online_keys

FORMAT = "nan-online-hierarchical-residual-v2"


def _context_free_keys(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1)
    T = len(raw)
    x = raw.astype(np.uint64)
    pref = np.zeros((T, 8), dtype=np.uint64)
    for k in range(1, 8):
        pref[:, k] = (x >> np.uint64(8 - k)) & np.uint64((1 << k) - 1)
    bit_pos = (np.arange(8, dtype=np.uint64) << np.uint64(7))[None, :]
    return bit_pos | pref


def context_free_dominance_from_level_stats(level_stats: dict) -> dict:
    """Report whether the width-0 fallback dominates absolute contribution.

    Contribution convention: positive BPB means a reduction in loss relative
    to the incumbent. The width-0 level is considered dominant on a panel when
    its absolute contribution is a strict majority of the summed absolute
    contributions of all levels.
    """
    contrib = {str(k): float(v["bpb_contribution"]) for k, v in level_stats.items()}
    total_abs = float(sum(abs(v) for v in contrib.values()))
    zero = float(contrib.get("0", 0.0))
    largest = None
    if total_abs > 0.0:
        largest = max(contrib.items(), key=lambda kv: (abs(kv[1]), kv[0]))[0]
    return {
        "context_free_bpb_contribution": zero,
        "absolute_contribution_sum": total_abs,
        "context_free_absolute_share": float(abs(zero) / total_abs) if total_abs > 0.0 else 0.0,
        "context_free_dominated": bool(total_abs > 0.0 and 2.0 * abs(zero) > total_abs),
        "largest_absolute_contributor": largest,
        "contribution_convention": "positive_bpb_reduction",
    }


def build_hierarchy_keys(raw: np.ndarray, widths, *, control: str = "none",
                         seed: int = 0):
    """Build full-stream causal key matrices for each context width."""
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1)
    keys = []
    for width in widths:
        width = int(width)
        if width == 0:
            keys.append(_context_free_keys(raw))
        else:
            keys.append(build_online_keys(
                raw, width, mismatch=(control == "mismatch"), seed=seed
            ))
    return keys


def evaluate_online_hierarchical_stream(raw, logits, mask, *,
                                        hierarchy_widths=(4, 2, 1, 0),
                                        strength: float = 0.2,
                                        count_scale: float = 64.0,
                                        max_correction: float = 0.15,
                                        control: str = "none",
                                        seed: int = 0) -> dict:
    """Score every bit; gate both corrections and updates by the evidence mask."""
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1)
    z = np.asarray(logits, dtype=np.float64)
    T = len(raw)
    if z.shape != (T, 8) or not np.all(np.isfinite(z)):
        raise ValueError("logits must be finite with shape [len(stream), 8]")
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (T, 8):
        raise ValueError("mask must have shape [len(stream), 8]")
    widths = tuple(int(w) for w in hierarchy_widths)
    if (not widths or any(w < 0 or w > 6 for w in widths)
            or tuple(sorted(widths, reverse=True)) != widths):
        raise ValueError("hierarchy widths must be nonempty descending values in [0,6]")
    if control not in {"none", "sign", "mismatch"}:
        raise ValueError("control must be none, sign, or mismatch")
    if strength < 0 or count_scale <= 0 or not 0 < max_correction < 0.5:
        raise ValueError("invalid correction parameters")

    p_all = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    bits = np.unpackbits(raw[:, None], axis=1).astype(np.float64)
    residuals = bits - p_all
    if control == "sign":
        rng = np.random.default_rng(int(seed))
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=(T, 8))
        update_residuals = signs * np.abs(residuals)
    else:
        update_residuals = residuals
    keys_by_level = build_hierarchy_keys(
        raw, widths, control=("mismatch" if control == "mismatch" else "none"),
        seed=seed,
    )
    keys_py = [k.tolist() for k in keys_by_level]
    p_py = p_all.tolist()
    bits_py = bits.tolist()
    r_py = update_residuals.tolist()
    mask_py = mask.tolist()
    memories = [dict() for _ in widths]
    selected_counts = [0] * len(widths)
    support_sums = [0.0] * len(widths)
    contributions = [0.0] * len(widths)
    base_loss = 0.0
    cand_loss = 0.0

    for t in range(T):
        for k in range(8):
            p = p_py[t][k]
            b = bits_py[t][k]
            event_base = -math.log2(p if b > 0.5 else 1.0 - p)
            base_loss += event_base
            pc = p
            selected = -1
            chosen_stats = None
            if mask_py[t][k] and strength > 0:
                for level, width in enumerate(widths):
                    if t < width:
                        continue
                    state = memories[level].get(keys_py[level][t][k])
                    if state is None or state[2] < 1.0:
                        continue
                    selected = level
                    chosen_stats = state
                    break
                if chosen_stats is not None:
                    total, _, count = chosen_stats
                    mean = total / count
                    delta = strength * (count / (count + count_scale)) * mean
                    if delta > max_correction:
                        delta = max_correction
                    elif delta < -max_correction:
                        delta = -max_correction
                    pc = p + delta
                    if pc < 1e-7:
                        pc = 1e-7
                    elif pc > 1.0 - 1e-7:
                        pc = 1.0 - 1e-7
            event_cand = -math.log2(pc if b > 0.5 else 1.0 - pc)
            cand_loss += event_cand
            if selected >= 0:
                selected_counts[selected] += 1
                support_sums[selected] += chosen_stats[2]
                contributions[selected] += event_base - event_cand
            if mask_py[t][k]:
                rr = r_py[t][k]
                ar = abs(rr)
                for level, width in enumerate(widths):
                    if t < width:
                        continue
                    key = keys_py[level][t][k]
                    state = memories[level].get(key)
                    if state is None:
                        memories[level][key] = [rr, ar, 1.0]
                    else:
                        state[0] += rr
                        state[1] += ar
                        state[2] += 1.0

    events = T * 8
    level_stats = {}
    for level, width in enumerate(widths):
        selected = selected_counts[level]
        level_stats[str(width)] = {
            "selected_events": int(selected),
            "coverage": float(selected / max(1, events)),
            "mean_support_when_selected": float(support_sums[level] / selected) if selected else 0.0,
            "bpb_contribution": float(contributions[level] / T),
            "stored_states": int(len(memories[level])),
        }
    dominance = context_free_dominance_from_level_stats(level_stats)
    return {
        "incumbent_bpb": float(base_loss / T),
        "online_bpb": float(cand_loss / T),
        "delta_bpb": float((cand_loss - base_loss) / T),
        "sum_level_bpb_contribution": float(sum(contributions) / T),
        "context_free_dominance": dominance,
        "n_events": int(events),
        "masked_events": int(mask.sum()),
        "coverage": float(sum(selected_counts) / max(1, events)),
        "selected_events": int(sum(selected_counts)),
        "level_stats": level_stats,
        "context_bytes": int(max(widths)),
        "hierarchy_widths": list(widths),
        "strength": float(strength),
        "count_scale": float(count_scale),
        "max_correction": float(max_correction),
        "control": control,
        "scoring": "causal_conditional_bits_full_stream_masked",
        "format": FORMAT,
    }
