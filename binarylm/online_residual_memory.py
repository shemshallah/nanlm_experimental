"""Online, segment-local, causal residual memory over final SSCF bit logits.

Unlike PR #17's fixed held-out source memory, the history here is built only
from residuals already observed inside the current stream. It never reads an
external source partition, so all four canonical evaluation panels remain
untouched and the protocol uses train-only calibration.
"""
from __future__ import annotations

import math

import numpy as np

FORMAT = "nan-online-residual-memory-v1"


def evidence_mask_from_bundle(ex, rss, n_bytes: int) -> np.ndarray:
    """Canonical evidence gate reshaped to [bytes, 8 bits]."""
    if ex is None or rss is None:
        return np.ones((int(n_bytes), 8), dtype=bool)
    raw = (np.asarray(ex) >= 12) | (np.asarray(rss) > 0.05)
    raw = np.asarray(raw, dtype=bool).reshape(-1)
    if raw.size != int(n_bytes) * 8:
        raise ValueError("evidence mask length must equal n_bytes * 8")
    return raw.reshape(int(n_bytes), 8)


def bernoulli_bpb(probs: np.ndarray, bits: np.ndarray) -> float:
    """Bits per byte from Bernoulli probabilities and 0/1 bits [N, 8]."""
    p = np.asarray(probs, dtype=np.float64)
    b = np.asarray(bits, dtype=np.float64)
    if p.shape != b.shape or p.ndim != 2 or p.shape[1] != 8:
        raise ValueError("probs and bits must share shape [N, 8]")
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(np.mean(-(b * np.log2(p) + (1.0 - b) * np.log2(1.0 - p))) * 8.0)


def build_online_keys(raw: np.ndarray, context_bytes: int,
                      mismatch: bool = False, seed: int = 0) -> np.ndarray:
    """Causal state keys [T,8]: preceding context || bit index || observed prefix."""
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1)
    T = len(raw)
    C = int(context_bytes)
    if not 1 <= C <= 6:
        raise ValueError("context_bytes must be in [1,6]")
    if T <= C:
        raise ValueError("stream is too short for the context width")
    x = raw.astype(np.uint64)
    N = T - C
    ctx = np.zeros(N, dtype=np.uint64)
    for j in range(C):
        ctx = (ctx << np.uint64(8)) | x[np.arange(N) + j]
    if mismatch:
        rng = np.random.default_rng(int(seed))
        ctx = ctx[rng.permutation(N)]
    pref = np.zeros((T, 8), dtype=np.uint64)
    for k in range(1, 8):
        pref[C:, k] = (x[C:] >> np.uint64(8 - k)) & np.uint64((1 << k) - 1)
    bit_pos = (np.arange(8, dtype=np.uint64) << np.uint64(7))[None, :]
    keys = np.zeros((T, 8), dtype=np.uint64)
    keys[C:, :] = (ctx[:, None] << np.uint64(10)) | bit_pos | pref[C:, :]
    return keys


def evaluate_online_stream(raw, logits, mask, *, context_bytes: int,
                           strength: float, count_scale: float,
                           max_correction: float = 0.15,
                           control: str = "none", seed: int = 0,
                           keys_override: np.ndarray | None = None) -> dict:
    """Sequentially score a segment, correcting only from earlier observed bits.

    A bit at byte t and bit index k sees only raw[0..t-1] in its context and
    earlier bits of byte t in its prefix; the current target bit is revealed
    only after its Bernoulli loss is scored and then updates the state memory.
    Masked-out events receive the unchanged incumbent prediction and no update.
    """
    if control not in {"none", "sign", "mismatch"}:
        raise ValueError("control must be none, sign, or mismatch")
    if strength < 0 or count_scale <= 0 or not 0 < max_correction < 0.5:
        raise ValueError("invalid correction parameters")
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1)
    z = np.asarray(logits, dtype=np.float64)
    T = len(raw)
    if z.shape != (T, 8):
        raise ValueError("logits must have shape [len(stream), 8]")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits must be finite")
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (T, 8):
        raise ValueError("mask must have shape [len(stream), 8]")
    C = int(context_bytes)
    if keys_override is None:
        keys = build_online_keys(
            raw, C, mismatch=(control == "mismatch"), seed=seed
        )
    else:
        keys = np.asarray(keys_override, dtype=np.uint64)
        if keys.shape != (T, 8):
            raise ValueError("keys_override must have shape [len(stream), 8]")
    p_all = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    bits = np.unpackbits(raw[:, None], axis=1).astype(np.float64)
    residuals = bits - p_all
    if control == "sign":
        rng = np.random.default_rng(int(seed))
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=(T, 8))
        update_residuals = signs * np.abs(residuals)
    else:
        update_residuals = residuals

    klist = keys.tolist()
    plist = p_all.tolist()
    blist = bits.tolist()
    rlist = update_residuals.tolist()
    mlist = mask.tolist()
    mem: dict[int, list[float]] = {}
    base_loss = 0.0
    cand_loss = 0.0
    covered = 0
    corrected = 0
    improved = 0
    support_sum = 0.0

    for t in range(T):
        valid_t = t >= C
        for k in range(8):
            p = plist[t][k]
            b = blist[t][k]
            base_loss += -math.log2(p if b > 0.5 else 1.0 - p)
            pc = p
            use = valid_t and mlist[t][k]
            if use:
                key = klist[t][k]
                state = mem.get(key)
                if state is not None:
                    s, a, n = state
                    if strength > 0.0 and n > 0:
                        mean = s / max(n, 1.0)
                        delta = strength * (n / (n + count_scale)) * mean
                        if delta > max_correction:
                            delta = max_correction
                        elif delta < -max_correction:
                            delta = -max_correction
                        if delta != 0.0:
                            pc = p + delta
                            if pc < 1e-7:
                                pc = 1e-7
                            elif pc > 1.0 - 1e-7:
                                pc = 1.0 - 1e-7
                            corrected += 1
                            if abs(pc - b) < abs(p - b):
                                improved += 1
                        covered += 1
                        support_sum += n
                # Reveal the current target bit only after scoring it.
                rr = rlist[t][k]
                if state is None:
                    mem[key] = [rr, abs(rr), 1.0]
                else:
                    mem[key][0] += rr
                    mem[key][1] += abs(rr)
                    mem[key][2] += 1.0
            cand_loss += -math.log2(pc if b > 0.5 else 1.0 - pc)

    events = T * 8
    return {
        "incumbent_bpb": float(base_loss / T),
        "candidate_bpb": float(cand_loss / T),
        "delta_bpb": float((cand_loss - base_loss) / T),
        "n_events": int(events),
        "masked_events": int(mask.sum()),
        "covered_events": int(covered),
        "coverage": float(covered / max(1, events)),
        "corrected_events": int(corrected),
        "mean_support_when_covered": float(support_sum / covered) if covered else 0.0,
        "useful_correction_fraction": float(improved / corrected) if corrected else 0.0,
        "state_count": int(len(mem)),
        "context_bytes": C,
        "strength": float(strength),
        "count_scale": float(count_scale),
        "max_correction": float(max_correction),
        "control": control,
        "scoring": "causal_conditional_bits_full_stream",
        "format": FORMAT,
    }
