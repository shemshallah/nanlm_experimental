"""v3.78: symbiotic371-anchored, prequential residual transport.

Transport is an incremental evidence source, never a competing replacement
law. The residual controller starts at exact symbiotic371 pass-through.
It learns from paired clean/corruption-augmented calibration rows and keeps
fast/slow causal estimates of transport's realized marginal log-likelihood.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def _transport_features(root):
    seen = set()
    stack = [root]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        value = getattr(obj, "last_transport_features", None)
        if value is not None:
            return value
        child = getattr(obj, "base", None)
        if child is not None:
            stack.append(child)
    return None


def _odds(law):
    return (law[..., 1] - law[..., 0]).float().clamp(-20.0, 20.0)


def residual_features(base, transport, retrieval, reliability, context_count):
    """Pre-target features; retrieval has shape [B,T,3,3]."""
    b = _odds(base)
    t = _odds(transport)
    r = retrieval.detach().float()
    if r.shape != (*b.shape, 3, 3):
        raise ValueError("retrieval features must be [batch,time,3,3]")
    horizon_odds = r[..., 0]
    horizon_support = torch.sigmoid(r[..., 1].clamp(-12, 12))
    horizon_mass = r[..., 2].clamp(-12, 12) / 8.0
    disagreement = (horizon_odds - horizon_odds.mean(-1, keepdim=True)).abs().mean(-1, keepdim=True) / 8.0
    rel = reliability[:, None, :].expand(-1, b.shape[1], -1)
    count_feature = (torch.log1p(context_count.clamp_min(0.0)) / 8.0)[:, None, None].expand(-1, b.shape[1], -1)
    return torch.cat((
        (b / 8.0).unsqueeze(-1),
        (t / 8.0).unsqueeze(-1),
        ((t - b) / 8.0).unsqueeze(-1),
        ((t - b).abs() / 8.0).unsqueeze(-1),
        horizon_odds.clamp(-16, 16) / 8.0,
        horizon_support,
        horizon_mass,
        disagreement,
        rel,
        count_feature,
    ), -1)


class ResidualTransportFusion(nn.Module):
    """Bounded positive transport correction with fast/slow prequential trust."""
    def __init__(self, hidden=32, fast_decay=0.80, slow_decay=0.98):
        super().__init__()
        if hidden < 8 or not 0 < fast_decay < slow_decay < 1:
            raise ValueError("invalid residual controller configuration")
        self.fast_decay = float(fast_decay)
        self.slow_decay = float(slow_decay)
        self.gate = nn.Sequential(
            nn.Linear(19, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def initial_state(self, batch, device, dtype=torch.float32):
        return {
            "global": torch.zeros(batch, 2, device=device, dtype=dtype),
            "context": torch.zeros(batch, 256, 2, device=device, dtype=dtype),
            "counts": torch.zeros(batch, 256, device=device, dtype=dtype),
            "code": torch.zeros(batch, device=device, dtype=torch.long),
        }

    def forward(self, base, transport, retrieval, targets=None, state=None,
                trusted=True, return_alpha=False, outer_cap=None):
        if base.shape != transport.shape or base.ndim != 3 or base.shape[-1] != 2:
            raise ValueError("base and transport must both be [B,T,2]")
        bsz, steps = base.shape[:2]
        if targets is not None and targets.shape != (bsz, steps):
            raise ValueError("targets must be [B,T]")
        if state is None:
            state = self.initial_state(bsz, base.device, torch.float32)
        if not isinstance(state, dict) or set(state) != {"global", "context", "counts", "code"}:
            raise ValueError("residual memory state schema mismatch")
        global_state = state["global"].to(device=base.device, dtype=torch.float32).clone()
        context_state = state["context"].to(device=base.device, dtype=torch.float32).clone()
        counts = state["counts"].to(device=base.device, dtype=torch.float32).clone()
        code = state["code"].to(device=base.device, dtype=torch.long).clone()
        if global_state.shape != (bsz, 2) or context_state.shape != (bsz, 256, 2) or counts.shape != (bsz, 256) or code.shape != (bsz,):
            raise ValueError("residual associative memory shape mismatch")
        batch_ids = torch.arange(bsz, device=base.device)
        base_odds = _odds(base)
        transport_odds = _odds(transport)
        delta = transport_odds - base_odds
        outputs, alphas = [], []
        for i in range(steps):
            slot = code
            local = context_state[batch_ids, slot]
            local_count = counts[batch_ids, slot]
            reliability = torch.cat((global_state, local), -1)
            features = residual_features(
                base[:, i:i+1], transport[:, i:i+1],
                retrieval[:, i:i+1], reliability, local_count
            )[:, 0]
            raw = self.gate(features).squeeze(-1)
            # Exactly zero at initialization; nonnegative, bounded influence.
            alpha = (2.0 * (torch.sigmoid(raw) - 0.5)).clamp(0.0, 1.0)
            # Global fast/slow trust plus context-keyed residual usefulness.
            global_trust = torch.sigmoid((0.65 * global_state[:, 0] + 0.35 * global_state[:, 1]) / 0.25)
            local_trust = torch.sigmoid((0.65 * local[:, 0] + 0.35 * local[:, 1]) / 0.25)
            local_confidence = local_count / (local_count + 4.0)
            trust = global_trust * (0.5 + 0.5 * local_confidence * local_trust)
            alpha = alpha * trust
            if outer_cap is not None:
                if outer_cap.shape != (bsz,):
                    raise ValueError("outer_cap must have shape [B]")
                alpha = alpha * outer_cap.to(device=base.device, dtype=alpha.dtype)
            logit = base_odds[:, i] + alpha * delta[:, i]
            lp = torch.stack((torch.zeros_like(logit), logit), -1).log_softmax(-1)
            outputs.append(lp)
            alphas.append(alpha)
            if trusted and targets is not None:
                y = targets[:, i].long()
                base_score = base[:, i].float().gather(-1, y[:, None]).squeeze(-1)
                transport_score = transport[:, i].float().gather(-1, y[:, None]).squeeze(-1)
                improvement = (transport_score - base_score).clamp(-4.0, 4.0)
                fast = self.fast_decay * global_state[:, 0] + (1.0-self.fast_decay) * improvement
                slow = self.slow_decay * global_state[:, 1] + (1.0-self.slow_decay) * improvement
                global_state = torch.stack((fast, slow), -1)
                local_fast = self.fast_decay * local[:, 0] + (1.0-self.fast_decay) * improvement
                local_slow = self.slow_decay * local[:, 1] + (1.0-self.slow_decay) * improvement
                context_state[batch_ids, slot, 0] = local_fast
                context_state[batch_ids, slot, 1] = local_slow
                counts[batch_ids, slot] += 1.0
                code = ((code << 1) | y) & 255
        next_state = {"global": global_state, "context": context_state,
                      "counts": counts, "code": code}
        out = torch.stack(outputs, 1) if outputs else base.new_empty((bsz, 0, 2))
        alpha_out = torch.stack(alphas, 1) if alphas else base.new_empty((bsz, 0))
        if return_alpha:
            return out, next_state, alpha_out
        return out, next_state


class ResidualTransportPredictor(nn.Module):
    """Wrap symbiotic371; all original laws and states remain available."""
    def __init__(self, base, fusion: ResidualTransportFusion):
        super().__init__()
        self.base = base
        self.fusion = fusion.eval()
        self.names = tuple(base.names) + ("symbiotic378",)
        self.mode = "symbiotic378"
        self.generated = False
        self.last_laws = {}
        self.last_alpha = None
        self.last_reliability = None

    @torch.no_grad()
    def forward(self, x, state=None):
        base_state, reliability_state = (None, None) if state is None else state
        # Causal hard safety boundary: cap the residual by the previous
        # chunk's symbiotic371 outer-router trust in transport-led symbiotic370.
        # Never use the current chunk's aggregate router diagnostics here.
        if base_state is None:
            outer_cap = torch.ones(x.shape[0], device=x.device, dtype=torch.float32)
        else:
            router_state = base_state[-1] if isinstance(base_state, (tuple, list)) and base_state else None
            global_scores = router_state.get("global") if isinstance(router_state, dict) else None
            if global_scores is None:
                outer_cap = torch.ones(x.shape[0], device=x.device, dtype=torch.float32)
            else:
                scores = torch.as_tensor(global_scores, device=x.device, dtype=torch.float32)
                outer_cap = torch.softmax(scores / max(float(self.base.temperature), 1e-6), -1)[:, 0].clamp(0.0, 1.0)
        self.base.generated = self.generated
        self.base.mode = "symbiotic371"
        _, next_base = self.base(x, base_state)
        laws = self.base.last_laws
        if "symbiotic371" not in laws or "transport365" not in laws:
            raise RuntimeError("v3.78 requires symbiotic371 and transport365 laws")
        retrieval = _transport_features(self.base)
        if retrieval is None:
            raise RuntimeError("v3.78 requires live transport retrieval features")
        fused, next_reliability, alpha = self.fusion(
            laws["symbiotic371"], laws["transport365"], retrieval,
            targets=x, state=reliability_state, trusted=not self.generated,
            return_alpha=True, outer_cap=outer_cap,
        )
        self.last_laws = dict(laws)
        self.last_laws["symbiotic378"] = fused
        self.last_alpha = alpha
        self.last_reliability = next_reliability
        if self.mode not in self.last_laws:
            raise KeyError("unknown evidence mode: " + str(self.mode))
        return self.last_laws[self.mode], (next_base, next_reliability)


@torch.no_grad()
def collect_residual_calibration(model, bits, chunk):
    """Collect causal sym371/transport laws and retrieval features."""
    if bits.ndim != 2 or bits.shape[0] != 1 or chunk <= 0:
        raise ValueError("bits must be [1,T] and chunk must be positive")
    model.generated = False
    model.mode = "symbiotic371"
    state = None
    bases, transports, retrievals, targets = [], [], [], []
    for block in bits.split(chunk, dim=1):
        _, state = model(block, state)
        laws = model.last_laws
        bases.append(laws["symbiotic371"].cpu())
        transports.append(laws["transport365"].cpu())
        retrieval = _transport_features(model)
        if retrieval is None:
            raise RuntimeError("transport features missing during calibration")
        retrievals.append(retrieval.cpu())
        targets.append(block.cpu())
    return tuple(torch.cat(v, 1) for v in (bases, transports, retrievals, targets))


def _corrupt_transport(base, transport, retrieval, generator):
    """Create a paired synthetic retrieval failure without changing targets."""
    b = base.detach()
    tr = transport.detach()
    r = retrieval.detach().clone()
    bo = _odds(b)
    delta = _odds(tr) - bo
    batch, steps = bo.shape
    # Three distinct failure families: stale match, conflicting continuation,
    # and loss of long-horizon support. A random mixture prevents one shortcut.
    mode = int(torch.randint(0, 3, (1,), generator=generator))
    if mode == 0:
        factor = torch.empty((batch, 1)).uniform_(0.0, 0.35, generator=generator)
        noise = torch.randn((batch, steps), generator=generator) * 0.20
        bad_odds = bo + factor * delta + noise
        r[..., 1] -= 1.5
        r[..., 2] -= 1.0
    elif mode == 1:
        factor = torch.empty((batch, 1)).uniform_(-0.8, -0.2, generator=generator)
        noise = torch.randn((batch, steps), generator=generator) * 0.35
        bad_odds = bo + factor * delta + noise
        r[..., 0] = -r[..., 0] + torch.randn(r[..., 0].shape, generator=generator) * 0.5
        r[..., 1] -= 0.8
    else:
        factor = torch.empty((batch, 1)).uniform_(0.0, 0.5, generator=generator)
        bad_odds = bo + factor * delta + torch.randn((batch, steps), generator=generator) * 0.15
        r[..., 2] -= 2.0
        r[..., 1] -= 1.2
        r[..., 0] = r[..., 0].roll(1, dims=1)
    bad = torch.stack((torch.zeros_like(bad_odds), bad_odds), -1).log_softmax(-1)
    return bad, r


def fit_residual(rows, steps=900, lr=0.0007, seed=37801,
                 unroll=128, warmup=256):
    """Fit on paired clean and corruption-augmented training-only calibration."""
    base, transport, retrieval, targets = rows
    if base.shape != transport.shape or base.shape[:2] != targets.shape:
        raise ValueError("residual calibration shapes disagree")
    if retrieval.shape != (*targets.shape, 3, 3):
        raise ValueError("retrieval calibration shape mismatch")
    if base.shape[0] != 1 or base.shape[1] <= unroll:
        raise ValueError("need one contiguous calibration sequence")
    if steps <= 0 or unroll <= 0 or warmup < 0:
        raise ValueError("invalid training schedule")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1)
    model = ResidualTransportFusion().train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = base.shape[1]
    for _ in range(steps):
        start = int(torch.randint(0, total-unroll, (1,), generator=generator))
        warm_start = max(0, start-warmup)
        clean_tr = transport
        bad_tr, bad_r = _corrupt_transport(base, transport, retrieval, generator)
        pair_base = torch.cat((base, base), 0)
        pair_tr = torch.cat((clean_tr, bad_tr), 0)
        pair_r = torch.cat((retrieval, bad_r), 0)
        pair_y = torch.cat((targets, targets), 0)
        state = None
        if start > warm_start:
            with torch.no_grad():
                _, state = model(pair_base[:, warm_start:start],
                                 pair_tr[:, warm_start:start],
                                 pair_r[:, warm_start:start],
                                 pair_y[:, warm_start:start], state)
        pred, _, alpha = model(
            pair_base[:, start:start+unroll],
            pair_tr[:, start:start+unroll],
            pair_r[:, start:start+unroll],
            pair_y[:, start:start+unroll], state, return_alpha=True)
        y = pair_y[:, start:start+unroll].long()
        nll = F.nll_loss(pred.reshape(-1, 2), y.reshape(-1))
        # Preserve a sparse correction and discourage unstable per-bit gating.
        smooth = (alpha[:, 1:] - alpha[:, :-1]).abs().mean() if unroll > 1 else alpha.new_zeros(())
        loss = nll + 0.0015 * alpha.square().mean() + 0.002 * smooth
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                       error_if_nonfinite=True)
        opt.step()
    model.eval().requires_grad_(False)
    return model


def operator_check():
    torch.manual_seed(37801)
    b, t = 2, 311
    base = torch.randn(b, t, 2).log_softmax(-1)
    transport = torch.randn(b, t, 2).log_softmax(-1)
    retrieval = torch.randn(b, t, 3, 3)
    targets = torch.randint(0, 2, (b, t))
    model = ResidualTransportFusion()
    # Exact pass-through at initialization.
    out, state, alpha = model(base, transport, retrieval, targets,
                              return_alpha=True)
    assert torch.equal(alpha, torch.zeros_like(alpha))
    assert torch.allclose(out, base, atol=2e-6, rtol=0)
    # Chunked state continuity is exact.
    left, sl = model(base[:, :113], transport[:, :113], retrieval[:, :113],
                     targets[:, :113])
    right, sr = model(base[:, 113:], transport[:, 113:], retrieval[:, 113:],
                      targets[:, 113:], sl)
    assert torch.equal(out, torch.cat((left, right), 1))
    assert all(torch.equal(state[k], sr[k]) for k in state)
    # The associative residual memory updates only after the current target.
    assert int(state["counts"].sum()) == b * t
    # Future target changes cannot alter earlier predictions.
    altered = targets.clone()
    altered[:, 150:] ^= 1
    other, _ = model(base, transport, retrieval, altered)
    assert torch.equal(out[:, :150], other[:, :150])
    # Generation freezes reliability state.
    _, frozen = model(base, transport, retrieval, targets, state,
                      trusted=False)
    assert all(torch.equal(state[k], frozen[k]) for k in state)
    # The preserved outer router is a hard cap, never overridden by the gate.
    cap_probe = ResidualTransportFusion()
    with torch.no_grad():
        cap_probe.gate[-1].bias.fill_(2.0)
    uncapped, _, uncapped_alpha = cap_probe(
        base, transport, retrieval, targets, return_alpha=True)
    assert float(uncapped_alpha.mean()) > 0.0
    capped, _, capped_alpha = cap_probe(
        base, transport, retrieval, targets,
        outer_cap=torch.zeros(b), return_alpha=True)
    assert torch.equal(capped_alpha, torch.zeros_like(capped_alpha))
    assert torch.allclose(capped, base, atol=2e-6, rtol=0)
    # Gradients reach the controller.
    trainable = ResidualTransportFusion().train()
    pred, _, _ = trainable(base[:, :64], transport[:, :64],
                           retrieval[:, :64], targets[:, :64],
                           return_alpha=True)
    loss = F.nll_loss(pred.reshape(-1, 2), targets[:, :64].reshape(-1))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in trainable.parameters())
    # Exercise paired corruption augmentation and the actual optimizer path.
    rows = (base[:1, :64], transport[:1, :64],
            retrieval[:1, :64], targets[:1, :64])
    fitted = fit_residual(rows, steps=2, unroll=16, warmup=8)
    fitted_out, _, fitted_alpha = fitted(
        rows[0], rows[1], rows[2], rows[3], return_alpha=True)
    assert torch.isfinite(fitted_out).all() and torch.isfinite(fitted_alpha).all()
    assert float(fitted_alpha.mean()) >= 0.0
    print("SYMBIOTIC378_RESIDUAL_TRANSPORT_PREFLIGHT_PASS", flush=True)


if __name__ == "__main__":
    operator_check()
