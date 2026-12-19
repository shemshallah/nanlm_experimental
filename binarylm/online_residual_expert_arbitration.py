"""Online residual expert arbitration over context-specific specialists.

The exact reference implementation in ``binarylm.online_residual_memory`` is
left untouched. Each specialist width maintains the same masked, causal,
segment-local residual memory used by the reference: updates use incumbent
residuals, the canonical evidence mask gates both corrections and updates, and
every bit is scored.

Arbitration is a probability-space mixture of the incumbent prediction and all
specialist predictions. Weights follow a conservative exponentially weighted
(Hedge) update using each expert's actual Bernoulli log loss, with the
per-event loss difference against the incumbent bounded by ``loss_clip`` bits
so one extreme event cannot hijack the mixture. The incumbent has an explicit
floor weight and can never be eliminated.
"""
from __future__ import annotations

import math

import numpy as np

from binarylm.online_residual_memory import build_online_keys

FORMAT = "nan-online-residual-expert-arbitration-v1"


def _context_free_keys(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1)
    T = len(raw)
    x = raw.astype(np.uint64)
    pref = np.zeros((T, 8), dtype=np.uint64)
    for k in range(1, 8):
        pref[:, k] = (x >> np.uint64(8 - k)) & np.uint64((1 << k) - 1)
    bit_pos = (np.arange(8, dtype=np.uint64) << np.uint64(7))[None, :]
    return bit_pos | pref


def _expert_names(widths) -> list[str]:
    return ["incumbent"] + [f"w{int(w)}" for w in widths]


def _loss_array(probs: np.ndarray, bits: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    b = np.asarray(bits, dtype=np.float64)
    return -np.log2(np.where(b > 0.5, p, 1.0 - p))


def _validate_widths(widths) -> tuple[int, ...]:
    widths = tuple(int(w) for w in widths)
    if (not widths or any(w < 0 or w > 6 for w in widths)
            or len(set(widths)) != len(widths)
            or tuple(sorted(widths, reverse=True)) != widths):
        raise ValueError(
            "widths must be nonempty, unique descending integers in [0,6]"
        )
    return widths


def build_expert_predictions(raw, logits, mask, *, widths=(4, 2, 1, 0),
                             strength: float = 0.2,
                             count_scale: float = 64.0,
                             max_correction: float = 0.15,
                             control: str = "none", seed: int = 0) -> dict:
    """Build incumbent and specialist causal predictions once per stream."""
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1)
    z = np.asarray(logits, dtype=np.float64)
    T = len(raw)
    if z.shape != (T, 8) or not np.all(np.isfinite(z)):
        raise ValueError("logits must be finite with shape [len(stream), 8]")
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (T, 8):
        raise ValueError("mask must have shape [len(stream), 8]")
    widths = _validate_widths(widths)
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

    keys_by_width = []
    for width in widths:
        if width == 0:
            keys_by_width.append(_context_free_keys(raw))
        else:
            keys_by_width.append(build_online_keys(
                raw, width, mismatch=(control == "mismatch"), seed=seed
            ))

    expert_names = _expert_names(widths)
    predictions = []
    expert_metadata = {}
    base_loss_array = _loss_array(p_all, bits)
    base_loss = float(np.sum(base_loss_array))
    p_list = p_all.tolist()
    res_list = update_residuals.tolist()
    mask_list = mask.tolist()

    for wi, width in enumerate(widths):
        pred = p_all.copy()
        mem = {}
        keys_list = keys_by_width[wi].tolist()
        covered = 0
        corrected = 0
        support_sum = 0.0
        for t in range(width, T):
            for k in range(8):
                if not mask_list[t][k]:
                    continue
                key = keys_list[t][k]
                state = mem.get(key)
                if state is not None:
                    total, _, count = state
                    use = strength > 0.0 and count > 0
                    if use:
                        mean = total / max(count, 1.0)
                        delta = strength * (count / (count + count_scale)) * mean
                        if delta > max_correction:
                            delta = max_correction
                        elif delta < -max_correction:
                            delta = -max_correction
                        if delta != 0.0:
                            pc = p_list[t][k] + delta
                            if pc < 1e-7:
                                pc = 1e-7
                            elif pc > 1.0 - 1e-7:
                                pc = 1.0 - 1e-7
                            pred[t, k] = pc
                            corrected += 1
                    covered += 1
                    support_sum += count
                    rr = res_list[t][k]
                    state[0] += rr
                    state[1] += abs(rr)
                    state[2] += 1.0
                else:
                    rr = res_list[t][k]
                    mem[key] = [rr, abs(rr), 1.0]
        predictions.append(pred)
        standalone_bpb = float(np.sum(_loss_array(pred, bits)) / T)
        expert_metadata[expert_names[wi + 1]] = {
            "width": int(width),
            "standalone_bpb": standalone_bpb,
            "standalone_delta_bpb": float(standalone_bpb - base_loss / T),
            "stored_states": int(len(mem)),
            "covered_events": int(covered),
            "coverage": float(covered / max(1, T * 8)),
            "correction_events": int(corrected),
            "mean_support_when_covered": float(support_sum / covered) if covered else 0.0,
        }

    inds = np.argwhere(mask)
    t_idx = inds[:, 0]
    k_idx = inds[:, 1]
    masked_bits = bits[t_idx, k_idx].tolist()
    masked_p = [p_all[t_idx, k_idx].tolist()]
    masked_l = [base_loss_array[t_idx, k_idx].tolist()]
    for pred in predictions:
        masked_p.append(pred[t_idx, k_idx].tolist())
        masked_l.append(_loss_array(pred, bits)[t_idx, k_idx].tolist())
    base_mask_loss = float(np.sum(base_loss_array[t_idx, k_idx])) if len(inds) else 0.0

    return {
        "T": int(T),
        "widths": widths,
        "expert_names": expert_names,
        "control": control,
        "seed": int(seed),
        "strength": float(strength),
        "count_scale": float(count_scale),
        "max_correction": float(max_correction),
        "base_bpb": float(base_loss / T),
        "base_loss": base_loss,
        "base_mask_loss": base_mask_loss,
        "masked_events": int(len(inds)),
        "masked_bits": masked_bits,
        "masked_P": masked_p,
        "masked_L": masked_l,
        "expert_metadata": expert_metadata,
    }


def _softmax_with_floor(logw, floor: float):
    m = max(logw)
    exps = [math.exp(x - m) for x in logw]
    s = sum(exps)
    w = [(1.0 - floor) * (e / s) for e in exps]
    w[0] += floor
    return w


def arbitrate_online_experts(built: dict, *, eta: float,
                             incumbent_floor: float,
                             initial_weights=None,
                             loss_clip=1.0,
                             record_trajectory: bool = True,
                             trajectory_stride: int = 256,
                             detailed: bool = True) -> dict:
    """Run causal prequential arbitration over precomputed expert predictions."""
    names = built["expert_names"]
    K = len(names)
    if eta < 0 or not (0.0 < incumbent_floor < 1.0):
        raise ValueError("eta must be >= 0 and incumbent_floor in (0,1)")
    if loss_clip is not None and loss_clip <= 0:
        raise ValueError("loss_clip must be positive or None")
    if trajectory_stride < 1:
        raise ValueError("trajectory_stride must be >= 1")
    if initial_weights is None:
        init = [1.0 / K] * K
    else:
        init = [float(x) for x in initial_weights]
        if len(init) != K or any((not math.isfinite(x)) or x <= 0 for x in init):
            raise ValueError("initial_weights must be K finite positive values")
        total = sum(init)
        if abs(total - 1.0) > 1e-9:
            raise ValueError("initial_weights must sum to 1")
        init = [x / total for x in init]

    P = built["masked_P"]
    L = built["masked_L"]
    bits = built["masked_bits"]
    T = built["T"]
    n = built["masked_events"]
    base_loss = built["base_loss"]
    base_mask_loss = built["base_mask_loss"]
    logw = [math.log(x) for x in init]
    cand_loss = 0.0

    detailed_stats = None
    if detailed:
        sum_w = [0.0] * K
        min_w = [float("inf")] * K
        max_w = [float("-inf")] * K
        shift_sum = [0.0] * K
        trajectory = []
        first_pred_w = None
        last_pred_w = None

    for i in range(n):
        m = max(logw)
        exps = [math.exp(x - m) for x in logw]
        s = sum(exps)
        w = [(1.0 - incumbent_floor) * (e / s) for e in exps]
        w[0] += incumbent_floor
        p_inc = P[0][i]
        pm = 0.0
        if detailed:
            for j in range(K):
                wj = w[j]
                pj = P[j][i]
                pm += wj * pj
                sum_w[j] += wj
                if wj < min_w[j]:
                    min_w[j] = wj
                if wj > max_w[j]:
                    max_w[j] = wj
                shift_sum[j] += wj * abs(pj - p_inc)
            if first_pred_w is None:
                first_pred_w = list(w)
            last_pred_w = list(w)
            if record_trajectory and i % trajectory_stride == 0:
                trajectory.append({
                    "masked_event": int(i),
                    "weights": {names[j]: float(w[j]) for j in range(K)},
                })
        else:
            for j in range(K):
                pm += w[j] * P[j][i]
        b = bits[i]
        cand_loss += -math.log2(pm if b > 0.5 else 1.0 - pm)
        li = L[0][i]
        for j in range(K):
            dl = L[j][i] - li
            if loss_clip is not None:
                if dl > loss_clip:
                    dl = loss_clip
                elif dl < -loss_clip:
                    dl = -loss_clip
            logw[j] -= eta * dl
        mm = max(logw)
        for j in range(K):
            logw[j] -= mm

    post_w = _softmax_with_floor(logw, incumbent_floor)
    candidate_bpb = float((base_loss - base_mask_loss + cand_loss) / T)
    incumbent_bpb = float(base_loss / T)
    result = {
        "incumbent_bpb": incumbent_bpb,
        "candidate_bpb": candidate_bpb,
        "delta_bpb": float(candidate_bpb - incumbent_bpb),
        "masked_events": int(n),
        "masked_fraction": float(n / max(1, T * 8)),
        "eta": float(eta),
        "incumbent_floor": float(incumbent_floor),
        "loss_clip": None if loss_clip is None else float(loss_clip),
        "control": built["control"],
        "seed": built["seed"],
        "widths": list(built["widths"]),
        "expert_names": list(names),
    }
    if not detailed:
        return result

    if n > 0:
        mean_w = [x / n for x in sum_w]
        final_w = [float(x) for x in post_w]
    else:
        mean_w = list(init)
        min_w = list(init)
        max_w = list(init)
        shift_sum = [0.0] * K
        first_pred_w = list(_softmax_with_floor([math.log(x) for x in init], incumbent_floor))
        last_pred_w = list(first_pred_w)
        final_w = list(first_pred_w)
    if record_trajectory:
        trajectory.append({
            "masked_event": int(n),
            "after_last_update": True,
            "weights": {names[j]: float(post_w[j]) for j in range(K)},
        })

    expert_stats = {}
    for j, name in enumerate(names):
        meta = built["expert_metadata"].get(name, {})
        row = {
            "prior_weight": float(init[j]),
            "first_prediction_weight": float(first_pred_w[j]),
            "mean_weight": float(mean_w[j]),
            "min_weight": float(min_w[j]),
            "max_weight": float(max_w[j]),
            "final_weight": float(final_w[j]),
            "last_prediction_weight": float(last_pred_w[j]),
            "mean_weighted_abs_probability_shift_on_masked": (
                float(shift_sum[j] / n) if n else 0.0
            ),
        }
        if name == "incumbent":
            row.update({
                "width": None,
                "standalone_bpb": incumbent_bpb,
                "standalone_delta_bpb": 0.0,
                "stored_states": 0,
                "covered_events": 0,
                "coverage": 0.0,
                "correction_events": 0,
                "mean_support_when_covered": 0.0,
            })
        else:
            row.update(meta)
        expert_stats[name] = row

    result["expert_stats"] = expert_stats
    result["weight_trajectory"] = trajectory
    return result


def evaluate_online_expert_arbitration_stream(
        raw, logits, mask, *, widths=(4, 2, 1, 0),
        strength: float = 0.2, count_scale: float = 64.0,
        max_correction: float = 0.15,
        eta: float = 16.0, incumbent_floor: float = 0.01,
        initial_weights=None, loss_clip=1.0,
        control: str = "none", seed: int = 0,
        record_trajectory: bool = True,
        trajectory_stride: int = 256) -> dict:
    """Convenience end-to-end arbitration evaluation for one segment."""
    built = build_expert_predictions(
        raw, logits, mask, widths=widths, strength=strength,
        count_scale=count_scale, max_correction=max_correction,
        control=control, seed=seed,
    )
    result = arbitrate_online_experts(
        built, eta=eta, incumbent_floor=incumbent_floor,
        initial_weights=initial_weights, loss_clip=loss_clip,
        record_trajectory=record_trajectory,
        trajectory_stride=trajectory_stride, detailed=True,
    )
    result.update({
        "format": FORMAT,
        "strength": float(strength),
        "count_scale": float(count_scale),
        "max_correction": float(max_correction),
        "scoring": "causal_conditional_bits_full_stream_masked_arbitration",
    })
    return result
