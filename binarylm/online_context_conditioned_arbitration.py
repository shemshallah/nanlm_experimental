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
    P, L, bits = built["masked_P"], built["masked_L"], built["masked_bits"]
    n, T = built["masked_events"], built["T"]
    base_loss, base_mask_loss = built["base_loss"], built["base_mask_loss"]
    candidate_loss = 0.0
    state_counts = [0] * 4
    state_loss_deltas = [0.0] * 4
    trajectory = []
    sum_weights = [0.0] * k
    global_sum = [0.0] * k

    for i in range(n):
        gw = _softmax(global_logw)
        event_probs = [row[i] for row in P]\n        state, entropy, disagreement = _state_id(event_probs, gw, disagreement_scale)
        if local_enabled:
            lw = _softmax(local_logw[state])
            if shrinkage == 0:
                rho = 1.0
            else:
                rho = local_counts[state] / (local_counts[state] + shrinkage)
            mixed = [(1.0-rho)*a + rho*b for a, b in zip(gw, lw)]
        else:
            rho = 0.0
            mixed = gw
        weights = _with_floor(mixed, incumbent_floor)
        pm = sum(w*p for w, p in zip(weights, (row[i] for row in P)))
        b = bits[i]
        candidate_loss += -math.log2(pm if b > 0.5 else 1.0-pm)
        losses = [row[i] for row in L]
        inc_loss = losses[0]
        clipped = [max(-loss_clip, min(loss_clip, loss-inc_loss)) for loss in losses]
        # Global updates on every masked event.
        for j in range(k):
            global_logw[j] -= eta_global * clipped[j]
        shift = max(global_logw)
        global_logw = [x-shift for x in global_logw]
        # Local updates are state-specific and post-score.
        if local_enabled:
            rate = eta_local
            if disagreement_rate:
                # More disagreement permits faster learning only when there is
                # already local evidence; sparse states remain shrinkage-bound.
                rate *= min(1.0, max(0.05, disagreement / disagreement_scale))
            for j in range(k):
                local_logw[state][j] -= rate * clipped[j]
            shift = max(local_logw[state])
            local_logw[state] = [x-shift for x in local_logw[state]]
            local_counts[state] += 1
        state_counts[state] += 1
        state_loss_deltas[state] += candidate_loss * 0.0 + (
            -math.log2(pm if b > 0.5 else 1.0-pm) - inc_loss
        )
        for j in range(k):
            sum_weights[j] += weights[j]
            global_sum[j] += gw[j]
        if record_trajectory and i % trajectory_stride == 0:
            trajectory.append({
                "masked_event": i, "state": state, "state_count_before_update": local_counts[state] - (1 if local_enabled else 0),
                "shrinkage_fraction": float(rho), "entropy": float(entropy),
                "disagreement": float(disagreement),
                "weights": {names[j]: float(weights[j]) for j in range(k)},
            })

    candidate_bpb = (base_loss-base_mask_loss+candidate_loss)/T
    incumbent_bpb = base_loss/T
    result = {
        "incumbent_bpb": float(incumbent_bpb),
        "candidate_bpb": float(candidate_bpb),
        "delta_bpb": float(candidate_bpb-incumbent_bpb),
        "eta_global": float(eta_global), "eta_local": float(eta_local),
        "incumbent_floor": float(incumbent_floor),
        "loss_clip": float(loss_clip), "shrinkage": float(shrinkage),
        "disagreement_rate": bool(disagreement_rate),
        "local_enabled": bool(local_enabled),
        "state_counts": {str(i): int(v) for i,v in enumerate(state_counts)},
        "state_delta_loss_bits": {str(i): float(v) for i,v in enumerate(state_loss_deltas)},
        "mean_weights": {names[j]: float(sum_weights[j]/max(1,n)) for j in range(k)},
        "mean_global_weights": {names[j]: float(global_sum[j]/max(1,n)) for j in range(k)},
        "weight_trajectory": trajectory,
        "states": ["low_entropy_low_disagreement", "low_entropy_high_disagreement",
                   "high_entropy_low_disagreement", "high_entropy_high_disagreement"],
        "scoring": "all_bits_uncapped; masked_events_update_only",
    }
    return result
