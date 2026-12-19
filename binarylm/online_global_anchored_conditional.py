"""Global-anchored conditional-regret correction for online expert mixtures.

Global Hedge remains the base policy. Context can only apply a centered,
shrunk, trust-region-bounded correction to global expert log weights. Local
statistics estimate how each expert's incumbent-relative loss advantage in a
context differs from its global advantage. All features are pre-target;
all statistics update strictly after scoring the current target.
"""
from __future__ import annotations

import math


def _softmax(logw):
    m = max(logw)
    e = [math.exp(x - m) for x in logw]
    z = sum(e)
    return [x / z for x in e]


def _floor(weights, floor):
    out = [(1.0 - floor) * x for x in weights]
    out[0] += floor
    return out


def _context_features(probabilities):
    p0 = min(1.0 - 1e-12, max(1e-12, float(probabilities[0])))
    entropy = -(p0 * math.log2(p0) + (1.0 - p0) * math.log2(1.0 - p0))
    mean = sum(probabilities) / len(probabilities)
    disagreement = sum((float(p) - mean) ** 2 for p in probabilities) / len(probabilities)
    # Smooth, bounded coordinates. No target or realized loss is used.
    return entropy, math.sqrt(max(0.0, disagreement))


def _kernel_weights(entropy, disagreement, centers, bandwidth):
    vals = []
    for ce, cd in centers:
        d2 = ((entropy - ce) / bandwidth[0]) ** 2 + ((disagreement - cd) / bandwidth[1]) ** 2
        vals.append(math.exp(-0.5 * min(d2, 100.0)))
    s = sum(vals)
    return [v / s for v in vals] if s else [0.25] * 4


def _trust_region_correction(global_weights, raw, max_l1, max_logit):
    # Centering makes the correction a relative reweighting, not an
    # independently learned policy. Scale it until both constraints hold.
    centered = list(raw)
    mean = sum(w * c for w, c in zip(global_weights, centered))
    centered = [max(-max_logit, min(max_logit, c - mean)) for c in centered]
    def candidate(scale):
        return _softmax([math.log(max(1e-300, w)) + scale * c
                         for w, c in zip(global_weights, centered)])
    out = candidate(1.0)
    if sum(abs(a - b) for a, b in zip(out, global_weights)) <= max_l1:
        return out, 1.0
    lo, hi = 0.0, 1.0
    for _ in range(32):
        mid = (lo + hi) * 0.5
        trial = candidate(mid)
        if sum(abs(a - b) for a, b in zip(trial, global_weights)) <= max_l1:
            lo = mid
        else:
            hi = mid
    return candidate(lo), lo


def arbitrate_global_anchored_conditional(
    built: dict, *, eta_global: float, eta_conditional: float,
    incumbent_floor: float, loss_clip: float = 1.0,
    shrinkage: float = 128.0, max_l1: float = 0.10,
    max_logit: float = 0.5, bandwidth=(0.25, 0.03),
    centers=((0.25, 0.03), (0.25, 0.12), (0.85, 0.03), (0.85, 0.12)),
    conditional_enabled: bool = True, initial_weights=None,
    record_trajectory: bool = False, trajectory_stride: int = 256,
) -> dict:
    """Run global Hedge plus a conservative conditional-regret correction.

    Contexts are four overlapping RBF regions in pre-target entropy and expert
    disagreement. Each region stores weighted conditional expert advantages.
    The correction is local-minus-global advantage, shrunk by effective
    context evidence, then bounded by logit and mixture-L1 trust regions.
    """
    names = built["expert_names"]
    k = len(names)
    if k < 2 or eta_global < 0 or eta_conditional < 0:
        raise ValueError("invalid expert count or learning rate")
    if not 0 < incumbent_floor < 1 or loss_clip <= 0 or shrinkage < 0:
        raise ValueError("invalid floor, clipping, or shrinkage")
    if not 0 <= max_l1 <= 2 or max_logit < 0 or trajectory_stride < 1:
        raise ValueError("invalid trust-region settings")
    if len(centers) != 4 or len(bandwidth) != 2 or min(bandwidth) <= 0:
        raise ValueError("four centers and positive 2D bandwidth are required")
    if initial_weights is None:
        initial_weights = [1.0 / k] * k
    if len(initial_weights) != k or any(x <= 0 for x in initial_weights):
        raise ValueError("initial_weights must be K positive values")
    if abs(sum(initial_weights) - 1.0) > 1e-9:
        raise ValueError("initial_weights must sum to one")

    events = list(zip(*built["masked_P"], *built["masked_L"], built["masked_bits"]))
    n, T = built["masked_events"], built["T"]
    if len(events) != n:
        raise ValueError("masked event arrays are inconsistent")
    # Expert advantages are relative to incumbent and clipped for updates only.
    global_sum = [0.0] * k
    global_n = 0.0
    local_sum = [[0.0] * k for _ in range(4)]
    local_n = [0.0] * 4
    logw = [math.log(float(x)) for x in initial_weights]
    candidate_loss = 0.0
    state_mass = [0.0] * 4
    sum_weights = [0.0] * k
    sum_global_weights = [0.0] * k
    trajectory = []
    correction_l1_sum = 0.0
    trust_scale_sum = 0.0

    for i, ev in enumerate(events):
        probs = [float(ev[j]) for j in range(k)]
        losses = [float(ev[k + j]) for j in range(k)]
        bit = float(ev[2 * k])
        base_weights = _softmax(logw)
        gw = _floor(base_weights, incumbent_floor)
        entropy, disagreement = _context_features(probs)
        kw = _kernel_weights(entropy, disagreement, centers, bandwidth)

        if conditional_enabled and global_n > 0:
            global_mean = [x / global_n for x in global_sum]
            raw_correction = [0.0] * k
            for j in range(1, k):
                local_num = sum(kw[s] * local_sum[s][j] for s in range(4))
                local_den = sum(kw[s] * local_n[s] for s in range(4))
                if local_den > 0:
                    local_mean = local_num / local_den
                    # Center against global expert-relative advantage.
                    evidence = local_den / (local_den + shrinkage)
                    raw_correction[j] = -eta_conditional * evidence * (local_mean - global_mean[j])
            corrected, trust_scale = _trust_region_correction(
                base_weights, raw_correction, max_l1 / (1.0 - incumbent_floor), max_logit)
            weights = _floor(corrected, incumbent_floor)
            correction_l1 = sum(abs(a - b) for a, b in zip(weights, gw))
        else:
            trust_scale = 0.0
            correction_l1 = 0.0
            weights = gw

        pm = sum(w * p for w, p in zip(weights, probs))
        candidate_loss += -math.log2(max(1e-15, pm if bit > 0.5 else 1.0 - pm))

        # Post-score update: expert relative losses, clipped only for learning.
        adv = [0.0] * k
        for j in range(1, k):
            adv[j] = max(-loss_clip, min(loss_clip, losses[j] - losses[0]))
            global_sum[j] += adv[j]
        global_n += 1.0
        for s, q in enumerate(kw):
            local_n[s] += q
            state_mass[s] += q
            for j in range(1, k):
                local_sum[s][j] += q * adv[j]

        for j in range(k):
            sum_weights[j] += weights[j]
            sum_global_weights[j] += gw[j]
        correction_l1_sum += correction_l1
        trust_scale_sum += trust_scale
        if record_trajectory and i % trajectory_stride == 0:
            trajectory.append({"event": i, "entropy": entropy,
                               "disagreement": disagreement,
                               "kernel": kw, "trust_scale": trust_scale,
                               "correction_l1": correction_l1,
                               "weights": dict(zip(names, weights)),
                               "global_weights": dict(zip(names, gw))})
        for j in range(k):
            logw[j] -= eta_global * adv[j]
        shift = max(logw)
        logw = [x - shift for x in logw]

    candidate_bpb = (built["base_loss"] - built["base_mask_loss"] + candidate_loss) / T
    incumbent_bpb = built["base_loss"] / T
    return {
        "candidate_bpb": float(candidate_bpb),
        "incumbent_bpb": float(incumbent_bpb),
        "delta_bpb": float(candidate_bpb - incumbent_bpb),
        "eta_global": float(eta_global), "eta_conditional": float(eta_conditional),
        "incumbent_floor": float(incumbent_floor), "loss_clip": float(loss_clip),
        "shrinkage": float(shrinkage), "max_l1": float(max_l1),
        "max_logit": float(max_logit), "conditional_enabled": bool(conditional_enabled),
        "state_kernel_mass": [float(x) for x in state_mass],
        "mean_weights": {names[j]: float(sum_weights[j] / max(1, n)) for j in range(k)},
        "mean_global_weights": {names[j]: float(sum_global_weights[j] / max(1, n)) for j in range(k)},
        "mean_correction_l1": float(correction_l1_sum / max(1, n)),
        "mean_trust_scale": float(trust_scale_sum / max(1, n)),
        "weight_trajectory": trajectory,
        "scoring": "all_bits_uncapped; masked_events_update_only",
    }
