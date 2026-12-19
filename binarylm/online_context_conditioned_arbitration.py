"""Causal context-conditioned, two-timescale arbitration for residual experts.

The state is computed only from current pre-target expert probabilities:
incumbent entropy and weighted expert disagreement. Global Hedge learns
segment-wide expert quality; four local Hedge states learn conditional quality.
Local distributions shrink toward global weights until their own evidence
accumulates. Every loss update is post-score and clipped only for adaptation.
"""
from __future__ import annotations

import math


def _softmax(logw):
    m = max(logw)
    ex = [math.exp(x - m) for x in logw]
    s = sum(ex)
    return [x / s for x in ex]


def _with_floor(weights, floor):
    out = [(1.0 - floor) * x for x in weights]
    out[0] += floor
    return out


def _state_id(probs, global_weights, disagreement_scale):
    """Four deterministic states from pre-target uncertainty × disagreement."""
    p0 = min(1.0 - 1e-12, max(1e-12, float(probs[0])))
    entropy = -(p0 * math.log2(p0) + (1.0-p0) * math.log2(1.0-p0))
    mean = sum(w*p for w, p in zip(global_weights, probs))
    disagreement = sum(w*(p-mean)*(p-mean) for w, p in zip(global_weights, probs))
    # Normalize Bernoulli variance to [0,1]. Both thresholds are fixed,
    # deterministic and independent of targets or calibration outcomes.
    d = min(1.0, max(0.0, disagreement / max(disagreement_scale, 1e-12)))
    return (2 if entropy >= 0.75 else 0) + (1 if d >= 0.25 else 0), entropy, disagreement


def arbitrate_context_conditioned(built: dict, *, eta_global: float,
                                  eta_local: float, incumbent_floor: float,
                                  loss_clip: float = 1.0,
                                  shrinkage: float = 64.0,
                                  disagreement_scale: float = 0.01,
                                  disagreement_rate: bool = True,
                                  local_enabled: bool = True,
                                  initial_weights=None,
                                  record_trajectory: bool = True,
                                  trajectory_stride: int = 256) -> dict:
    """Run causal global/local Hedge with state-conditional shrinkage.

    Variants are obtained by disabling local adaptation, shrinkage, or
    disagreement-controlled local learning rate. Inputs are masked events in
    stream order; the caller's built object must come from one segment only.
    """
    names = built["expert_names"]
    k = len(names)
    if eta_global < 0 or eta_local < 0 or not 0 < incumbent_floor < 1:
        raise ValueError("invalid learning rate or incumbent floor")
    if loss_clip <= 0 or shrinkage < 0 or disagreement_scale <= 0:
        raise ValueError("loss_clip/disagreement_scale must be positive; shrinkage nonnegative")
    if initial_weights is None:
        initial_weights = [1.0 / k] * k
    if len(initial_weights) != k or any(x <= 0 for x in initial_weights):
        raise ValueError("initial_weights must contain K positive values")
    total = sum(initial_weights)
    if abs(total - 1.0) > 1e-9:
        raise ValueError("initial_weights must sum to one")

    prior = [math.log(float(x) / total) for x in initial_weights]
    global_logw = list(prior)
    local_logw = [list(prior) for _ in range(4)]
    local_counts = [0] * 4
    n, T = built["masked_events"], built["T"]
    base_loss, base_mask_loss = built["base_loss"], built["base_mask_loss"]
    candidate_loss = 0.0
    state_counts = [0] * 4
    state_loss_deltas = [0.0] * 4
    trajectory = []
    sum_weights = [0.0] * k
    global_sum = [0.0] * k

    # Cache flattened event tuples, pre-target incumbent entropy, and clipped
    # expert loss advantages on the built object. These depend only on the
    # segment/protocol, never on the arbitration hyperparameters.
    cache = built.get("_context_conditioned_cache")
    if cache is None:
        events = list(zip(*built["masked_P"], *built["masked_L"],
                          built["masked_bits"]))
        entropies = []
        for ev in events:
            p0 = min(1.0 - 1e-12, max(1e-12, float(ev[0])))
            entropies.append(-(p0 * math.log2(p0) + (1.0 - p0) * math.log2(1.0 - p0)))
        cache = {"events": events, "entropies": entropies, "adv": {}}
        built["_context_conditioned_cache"] = cache
    events = cache["events"]
    entropies = cache["entropies"]
    adv_key = round(float(loss_clip), 15)
    advantages = cache["adv"].get(adv_key)
    if advantages is None:
        advantages = []
        for ev in events:
            inc_loss = ev[k]
            row = []
            for j in range(k):
                dl = ev[k + j] - inc_loss
                if dl > loss_clip:
                    dl = loss_clip
                elif dl < -loss_clip:
                    dl = -loss_clip
                row.append(dl)
            advantages.append(tuple(row))
        cache["adv"][adv_key] = advantages

    one_minus_floor = 1.0 - incumbent_floor
    log2 = math.log2
    exp = math.exp

    for i in range(n):
        ev = events[i]
        entropy = entropies[i]

        m = max(global_logw)
        ex = [exp(x - m) for x in global_logw]
        s = sum(ex)
        gw = [x / s for x in ex]

        mean = 0.0
        for j in range(k):
            mean += gw[j] * ev[j]
        disagreement = 0.0
        for j in range(k):
            delta_p = ev[j] - mean
            disagreement += gw[j] * delta_p * delta_p
        normalized = disagreement / disagreement_scale
        d = 1.0 if normalized >= 1.0 else (0.0 if normalized <= 0.0 else normalized)
        state = (2 if entropy >= 0.75 else 0) + (1 if d >= 0.25 else 0)

        if local_enabled:
            lstate = local_logw[state]
            lm = max(lstate)
            lex = [exp(x - lm) for x in lstate]
            ls = sum(lex)
            lw = [x / ls for x in lex]
            if shrinkage == 0:
                rho = 1.0
            else:
                rho = local_counts[state] / (local_counts[state] + shrinkage)
            weights = [one_minus_floor * ((1.0 - rho) * gw[j] + rho * lw[j])
                       for j in range(k)]
        else:
            rho = 0.0
            weights = [one_minus_floor * gw[j] for j in range(k)]
        weights[0] += incumbent_floor

        pm = 0.0
        for j in range(k):
            pm += weights[j] * ev[j]
        bit = ev[2 * k]
        cand_event = -log2(pm if bit > 0.5 else 1.0 - pm)
        candidate_loss += cand_event

        adv = advantages[i]
        for j in range(k):
            global_logw[j] -= eta_global * adv[j]
        shift = max(global_logw)
        for j in range(k):
            global_logw[j] -= shift

        if local_enabled:
            rate = eta_local
            if disagreement_rate:
                ratio = disagreement / disagreement_scale
                if ratio < 0.05:
                    ratio = 0.05
                elif ratio > 1.0:
                    ratio = 1.0
                rate *= ratio
            upd = local_logw[state]
            for j in range(k):
                upd[j] -= rate * adv[j]
            shift = max(upd)
            for j in range(k):
                upd[j] -= shift
            local_counts[state] += 1

        state_counts[state] += 1
        state_loss_deltas[state] += cand_event - ev[k]
        for j in range(k):
            sum_weights[j] += weights[j]
            global_sum[j] += gw[j]
        if record_trajectory and i % trajectory_stride == 0:
            trajectory.append({
                "masked_event": i, "state": state,
                "state_count_before_update": local_counts[state] - (1 if local_enabled else 0),
                "shrinkage_fraction": float(rho), "entropy": float(entropy),
                "disagreement": float(disagreement),
                "weights": {names[j]: float(weights[j]) for j in range(k)},
            })

    candidate_bpb = (base_loss - base_mask_loss + candidate_loss) / T
    incumbent_bpb = base_loss / T
    return {
        "incumbent_bpb": float(incumbent_bpb),
        "candidate_bpb": float(candidate_bpb),
        "delta_bpb": float(candidate_bpb - incumbent_bpb),
        "eta_global": float(eta_global), "eta_local": float(eta_local),
        "incumbent_floor": float(incumbent_floor),
        "loss_clip": float(loss_clip), "shrinkage": float(shrinkage),
        "disagreement_rate": bool(disagreement_rate),
        "local_enabled": bool(local_enabled),
        "state_counts": {str(i): int(v) for i, v in enumerate(state_counts)},
        "state_delta_loss_bits": {str(i): float(v) for i, v in enumerate(state_loss_deltas)},
        "mean_weights": {names[j]: float(sum_weights[j] / max(1, n)) for j in range(k)},
        "mean_global_weights": {names[j]: float(global_sum[j] / max(1, n)) for j in range(k)},
        "weight_trajectory": trajectory,
        "states": ["low_entropy_low_disagreement", "low_entropy_high_disagreement",
                   "high_entropy_low_disagreement", "high_entropy_high_disagreement"],
        "scoring": "all_bits_uncapped; masked_events_update_only",
    }
