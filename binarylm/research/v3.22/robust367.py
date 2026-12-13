"""v3.67: prequential, shift-aware evidence arbitration.

Consumes already-computed expert log-probabilities. It does not own/copy
retrieval tables and does not change the native trunk. All reliability
updates occur AFTER the current target is predicted, preserving causality.
State is O(batch * (experts * 256)) rather than O(dictionary capacity).
"""
from __future__ import annotations
import argparse
import math
import torch
from extended363 import ExtendedEvidence


def _logp(laws):
    if laws.ndim != 4 or laws.shape[-1] != 2:
        raise ValueError("laws must have shape [batch,time,experts,2]")
    if not torch.isfinite(laws).all():
        raise ValueError("non-finite expert log probabilities")
    # Normalize each expert defensively; preserve FP32 for T4 parity.
    p = laws.float().softmax(-1)
    return p.clamp_min(1e-7).log()


def initial_state(batch, experts, device="cpu"):
    return {
        "global": torch.zeros(batch, experts, dtype=torch.float32, device=device),
        "context": torch.zeros(batch, 256, experts, dtype=torch.float32, device=device),
        "counts": torch.zeros(batch, 256, dtype=torch.float32, device=device),
        "code": torch.zeros(batch, dtype=torch.long, device=device),
        "clock": torch.zeros(batch, dtype=torch.long, device=device),
    }


@torch.no_grad()
def route(laws, targets, state=None, trusted=True, decay=0.997,
          context_strength=0.70, temperature=1.0, floor=0.01):
    """Return fused log-law, updated state, and diagnostics.

    Expert dimension is arbitrary; include native as expert zero. Context
    is the preceding 8 observed bits. Per-expert skill is measured by
    prequential log score relative to the contemporaneous expert mean.
    """
    lp = _logp(laws)
    bsz, steps, experts, _ = lp.shape
    if targets.shape != (bsz, steps):
        raise ValueError("targets must have shape [batch,time]")
    if not 0.0 < decay < 1.0 or temperature <= 0 or not 0 <= floor < 1:
        raise ValueError("invalid router hyperparameters")
    state = initial_state(bsz, experts, lp.device) if state is None else state
    g = state["global"].to(lp.device).clone()
    c = state["context"].to(lp.device).clone()
    n = state["counts"].to(lp.device).clone()
    code = state["code"].to(lp.device).clone()
    clock = state["clock"].to(lp.device).clone()
    out = torch.empty(bsz, steps, 2, dtype=torch.float32, device=lp.device)
    weight_sum = torch.zeros(experts, dtype=torch.float64, device=lp.device)
    context_used = 0
    for t in range(steps):
        ids = code & 255
        seen = n.gather(1, ids[:, None]).squeeze(1)
        local = c[torch.arange(bsz, device=lp.device), ids]
        shrink = seen / (seen + 16.0)
        # Relative log-score is a prequential reliability estimate.
        logits = (g + context_strength * shrink[:, None] * local) / temperature
        weights = torch.softmax(logits, dim=-1)
        weights = (1.0 - floor) * weights + floor / experts
        probs = (weights[..., None] * lp[:, t].exp()).sum(1).clamp(1e-7, 1-1e-7)
        out[:, t, 0] = probs[:, 0].log()
        out[:, t, 1] = probs[:, 1].log()
        weight_sum += weights.double().sum(0)
        context_used += int((seen > 0).sum())
        if trusted:
            y = targets[:, t].long()
            scores = lp[:, t].gather(-1, y[:, None, None].expand(-1, experts, 1)).squeeze(-1)
            relative = scores - scores.mean(-1, keepdim=True)
            g.mul_(decay).add_(relative.clamp(-4.0, 4.0), alpha=1.0-decay)
            old = c[torch.arange(bsz, device=lp.device), ids]
            updated = old * decay + relative.clamp(-4.0, 4.0) * (1.0-decay)
            c[torch.arange(bsz, device=lp.device), ids] = updated
            n[torch.arange(bsz, device=lp.device), ids] += 1.0
            code = ((code << 1) | y) & 255
            clock += 1
    new_state = {"global": g, "context": c, "counts": n, "code": code, "clock": clock}
    diag = {"mean_weights": (weight_sum / max(1, bsz * steps)).cpu().tolist(),
            "context_seen_fraction": context_used / max(1, bsz * steps),
            "accepted_positions": int((weight_sum > 0).sum().item())}
    return out, new_state, diag


def operator_check():
    torch.manual_seed(36701)
    b, t, e = 2, 517, 4
    raw = torch.randn(b, t, e, 2)
    laws = raw.log_softmax(-1)
    x = torch.randint(0, 2, (b, t))
    whole, sw, _ = route(laws, x)
    a, s, _ = route(laws[:, :173], x[:, :173])
    z, sz, _ = route(laws[:, 173:], x[:, 173:], s)
    assert torch.equal(whole, torch.cat((a, z), 1))
    assert torch.equal(sw["global"], sz["global"])
    assert torch.equal(sw["context"], sz["context"])
    changed = x.clone(); changed[:, 200:] ^= 1
    other, _, _ = route(laws, changed)
    assert torch.equal(whole[:, :201], other[:, :201])
    frozen, sf, _ = route(laws, x, sw, trusted=False)
    assert torch.equal(sf["global"], sw["global"])
    assert torch.equal(sf["context"], sw["context"])
    assert torch.equal(sf["counts"], sw["counts"])
    assert torch.allclose(whole.exp().sum(-1), torch.ones(b, t), atol=2e-6)
    # A formerly excellent retrieval expert becomes wrong under a shift.
    clean = torch.zeros(1, 512, 3, 2)
    target = torch.zeros(1, 512, dtype=torch.long)
    clean[..., 0] = math.log(0.97); clean[..., 1] = math.log(0.03)
    clean[:, :, 1, 0] = math.log(0.995); clean[:, :, 1, 1] = math.log(0.005)
    clean[:, :, 2, 0] = math.log(0.60); clean[:, :, 2, 1] = math.log(0.40)
    # Shift: expert 1 becomes confidently wrong, native remains reliable.
    shifted = clean.clone()
    shifted[:, 256:, 1, 0] = math.log(0.005)
    shifted[:, 256:, 1, 1] = math.log(0.995)
    _, st, _ = route(clean[:, :256], target[:, :256])
    _, st2, diag = route(shifted[:, 256:], target[:, 256:], st)
    assert diag["mean_weights"][1] < 0.40, diag
    print("ROUTER367_PREFLIGHT_PASS", diag, flush=True)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        operator_check()


class RobustExtendedEvidence(ExtendedEvidence):
    """v3.67 prequential router over native and outer evidence laws."""
    names = ExtendedEvidence.names + ("robust367",)
    router_experts = ("native", "contextual5", "calibrated_small",
                      "calibrated_large", "contextual3")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = "robust367"
        self.last_router = None

    @torch.no_grad()
    def forward(self, x, s=None):
        from robust367 import route
        base_state = None if s is None else s[:5]
        router_state = None if s is None or len(s) < 6 else s[5]
        requested = self.mode
        self.mode = requested if requested in ExtendedEvidence.names else "contextual3"
        try:
            selected, new_base = super().forward(x, base_state)
        finally:
            self.mode = requested
        available = [k for k in self.router_experts if k in self.last_laws]
        available += [k for k in self.last_laws if k.startswith("transport")]
        laws = torch.stack([self.last_laws[k] for k in available], -2)
        fused, new_router, diag = route(laws, x, router_state,
                                        trusted=not self.generated)
        self.last_laws["robust367"] = fused
        self.last_router = dict(experts=available, **diag)
        result = fused if requested == "robust367" else selected
        return result, (*new_base, new_router)
