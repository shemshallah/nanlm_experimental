"""v3.80: signed, source-resolved residual arbitration over the v3.79 evidence schema.

Unlike v3.79's single nonnegative mixture gate, v3.80 learns an independently
signed coefficient for every predictive source plus signed pair interactions.
All coefficients are exactly zero at initialization, so the anchor is preserved.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from symbiotic379 import (
    SOURCES, FEATURES, PAIR_I, PAIR_J, make_features, ResidualBlock, _find_attr
)


class SignedShellFusion(nn.Module):
    """Bounded signed residual stack with prequential source reliability."""
    def __init__(self, width=192, fast_decay=0.80, slow_decay=0.98):
        super().__init__()
        if width < 64 or not 0 < fast_decay < slow_decay < 1:
            raise ValueError("invalid controller configuration")
        self.fast_decay, self.slow_decay = float(fast_decay), float(slow_decay)
        self.input = nn.Sequential(nn.Linear(FEATURES, width), nn.SiLU())
        self.blocks = nn.Sequential(ResidualBlock(width), ResidualBlock(width), ResidualBlock(width))
        self.output = nn.Linear(width, SOURCES + len(PAIR_I))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.last_coefficients = None
        self.last_interaction = None

    def initial_state(self, batch, device):
        return {
            "global": torch.zeros(batch, SOURCES, 2, device=device),
            "context": torch.zeros(batch, 256, SOURCES, 2, device=device),
            "counts": torch.zeros(batch, 256, device=device),
            "code": torch.zeros(batch, device=device, dtype=torch.long),
        }

    def forward(self, base, transport, legacy, repaired, targets=None, state=None,
                trusted=True, return_diagnostics=False):
        if base.shape != transport.shape or base.ndim != 3 or base.shape[-1] != 2:
            raise ValueError("base and transport must both be [B,T,2]")
        bsz, steps = base.shape[:2]
        if targets is not None and targets.shape != (bsz, steps):
            raise ValueError("target shape mismatch")
        if state is None:
            state = self.initial_state(bsz, base.device)
        gs = state["global"].to(base.device).clone()
        cs = state["context"].to(base.device).clone()
        counts = state["counts"].to(base.device).clone()
        code = state["code"].to(base.device).clone()
        batch_ids = torch.arange(bsz, device=base.device)
        bo, to = _odds(base), _odds(transport)
        legacy_odds = legacy[..., 0].float().clamp(-16, 16)
        repaired_odds = repaired[..., 0].float().clamp(-16, 16)
        candidates = torch.cat((to.unsqueeze(-1), legacy_odds, repaired_odds), -1)
        support_counts = torch.expm1(
            (torch.cat((legacy[..., 1], repaired[..., 1]), -1).float() * 16).clamp(0, 20)
        ).clamp_min(0)
        outputs, all_coeff, all_interaction = [], [], []
        for i in range(steps):
            local = cs[batch_ids, code]
            local_count = counts[batch_ids, code]
            feat, _, _ = make_features(base[:, i:i+1], transport[:, i:i+1],
                                       legacy[:, i:i+1], repaired[:, i:i+1],
                                       gs, local, local_count)
            raw = self.output(self.blocks(self.input(feat[:, 0])))
            trust_g = torch.sigmoid((.65*gs[..., 0] + .35*gs[..., 1])/.25)
            trust_l = torch.sigmoid((.65*local[..., 0] + .35*local[..., 1])/.25)
            confidence = local_count[:, None] / (local_count[:, None] + 4)
            trust = trust_g * (.5 + .5*confidence*trust_l)
            lane_support = support_counts[:, i]
            source_support = torch.cat((lane_support.sum(-1, keepdim=True), lane_support), -1)
            support_conf = torch.ones_like(source_support)
            support_conf[:, 1:] = source_support[:, 1:] / (source_support[:, 1:] + 2)
            trust = trust * (.25 + .75*support_conf)
            delta = candidates[:, i] - bo[:, i, None]
            # Signed, independently gated corrections: evidence may be
            # anti-correlated and must be suppressible or subtractable.
            coeff = .20 * torch.tanh(raw[:, :SOURCES]) * trust
            source_correction = (coeff * delta).sum(-1)
            pair_delta = (delta[:, list(PAIR_I)]/8) * (delta[:, list(PAIR_J)]/8)
            pair_trust = (trust[:, list(PAIR_I)] * trust[:, list(PAIR_J)]).clamp_min(0).sqrt()
            pair_coeff = .05 * torch.tanh(raw[:, SOURCES:]) * pair_trust
            interaction = (pair_coeff * pair_delta).sum(-1)
            correction = (source_correction + interaction).clamp(-4, 4)
            logit = bo[:, i] + correction
            outputs.append(torch.stack((torch.zeros_like(logit), logit), -1).log_softmax(-1))
            all_coeff.append(coeff)
            all_interaction.append(interaction)
            if trusted and targets is not None:
                y = targets[:, i].long()
                base_lp = base[:, i].float().gather(-1, y[:, None]).squeeze(-1)
                candidate_laws = torch.stack((F.logsigmoid(-candidates[:, i]),
                                              F.logsigmoid(candidates[:, i])), -1)
                candidate_lp = candidate_laws.gather(
                    -1, y[:, None, None].expand(-1, SOURCES, 1)
                ).squeeze(-1)
                improvement = (candidate_lp - base_lp[:, None]).clamp(-4, 4)
                fast = self.fast_decay*gs[..., 0] + (1-self.fast_decay)*improvement
                slow = self.slow_decay*gs[..., 1] + (1-self.slow_decay)*improvement
                gs = torch.stack((fast, slow), -1)
                local_fast = self.fast_decay*local[..., 0] + (1-self.fast_decay)*improvement
                local_slow = self.slow_decay*local[..., 1] + (1-self.slow_decay)*improvement
                cs[batch_ids, code] = torch.stack((local_fast, local_slow), -1)
                counts[batch_ids, code] += 1
                code = ((code << 1) | y) & 255
        out = torch.stack(outputs, 1) if outputs else base.new_empty((bsz, 0, 2))
        self.last_coefficients = torch.stack(all_coeff, 1) if all_coeff else base.new_empty((bsz, 0, SOURCES))
        self.last_interaction = torch.stack(all_interaction, 1) if all_interaction else base.new_empty((bsz, 0))
        next_state = {"global": gs, "context": cs, "counts": counts, "code": code}
        if return_diagnostics:
            return out, next_state, self.last_coefficients, self.last_interaction
        return out, next_state


def _odds(law):
    return (law[..., 1] - law[..., 0]).float().clamp(-20, 20)


class SignedShellPredictor(nn.Module):
    """Outer sidecar; requires the identity-preserving parallel transport view."""
    def __init__(self, base, fusion=None, anchor_mode="symbiotic378"):
        super().__init__()
        available = set(getattr(base, "names", ()))
        if anchor_mode not in available or "transport365" not in available:
            raise ValueError("v3.80 requires symbiotic378 and transport365 anchor laws")
        self.base, self.anchor_mode = base, anchor_mode
        self.fusion = fusion or SignedShellFusion()
        self.names = tuple(base.names) + ("symbiotic380",)
        self.mode, self.generated = "symbiotic380", False
        self.last_laws = {}

    @torch.no_grad()
    def forward(self, x, state=None):
        base_state, fusion_state = (None, None) if state is None else state
        self.base.generated = self.generated
        self.base.mode = self.anchor_mode
        _, next_base = self.base(x, base_state)
        laws = self.base.last_laws
        if _find_attr(self.base, "last_transport_parallel_safe") is not True:
            raise RuntimeError("v3.80 requires the identity-preserving parallel transport view")
        legacy = _find_attr(self.base, "last_legacy_transport_features")
        repaired = _find_attr(self.base, "last_repaired_transport_features")
        if legacy is None or repaired is None:
            raise RuntimeError("v3.80 requires both raw legacy and repaired shell features")
        fused, next_fusion = self.fusion(
            laws[self.anchor_mode], laws["transport365"], legacy.to(x.device),
            repaired.to(x.device), targets=x, state=fusion_state,
            trusted=not self.generated)
        self.last_laws = dict(laws)
        self.last_laws["symbiotic380"] = fused
        return self.last_laws[self.mode], (next_base, next_fusion)


def fit_signed_shell(rows, steps=1200, lr=0.0005, seed=38001,
                     unroll=128, warmup=256, device="cpu"):
    """Fit on an independent, causal, training-only calibration sequence."""
    device = torch.device(device)
    base, transport, legacy, repaired, targets = (v.to(device) for v in rows)
    if base.shape != transport.shape or base.shape[:2] != targets.shape:
        raise ValueError("calibration law/target shapes disagree")
    expected = (*targets.shape, 3, 3)
    if legacy.shape != expected or repaired.shape != expected:
        raise ValueError("calibration retrieval shape mismatch")
    if base.shape[0] != 1 or base.shape[1] <= unroll:
        raise ValueError("need one contiguous calibration sequence longer than unroll")
    torch.manual_seed(seed)
    model = SignedShellFusion().to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed + 1)
    total = base.shape[1]
    for _ in range(steps):
        start = int(torch.randint(0, total-unroll, (1,), generator=generator))
        warm_start = max(0, start-warmup)
        state = None
        if start > warm_start:
            with torch.no_grad():
                _, state = model(base[:, warm_start:start], transport[:, warm_start:start],
                                 legacy[:, warm_start:start], repaired[:, warm_start:start],
                                 targets[:, warm_start:start], state)
        pred, _, coeff, interaction = model(
            base[:, start:start+unroll], transport[:, start:start+unroll],
            legacy[:, start:start+unroll], repaired[:, start:start+unroll],
            targets[:, start:start+unroll], state, return_diagnostics=True)
        y = targets[:, start:start+unroll].long()
        nll = F.nll_loss(pred.reshape(-1, 2), y.reshape(-1))
        sparse = coeff.abs().mean()
        smooth = (coeff[:, 1:] - coeff[:, :-1]).abs().mean() if unroll > 1 else coeff.new_zeros(())
        loss = nll + 0.0005*sparse + 0.0005*smooth + 0.0005*interaction.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    model.eval().requires_grad_(False)
    return model.cpu()


def operator_check():
    torch.manual_seed(38001)
    b, t = 2, 97
    base = torch.randn(b, t, 2).log_softmax(-1)
    transport = torch.randn(b, t, 2).log_softmax(-1)
    legacy = torch.randn(b, t, 3, 3)
    repaired = torch.randn(b, t, 3, 3)
    targets = torch.randint(0, 2, (b, t))
    model = SignedShellFusion()
    out, state, coeff, interaction = model(base, transport, legacy, repaired,
                                            targets, return_diagnostics=True)
    assert torch.allclose(out, base, atol=2e-6, rtol=0)
    assert torch.equal(coeff, torch.zeros_like(coeff))
    assert torch.equal(interaction, torch.zeros_like(interaction))
    a, sa = model(base[:, :31], transport[:, :31], legacy[:, :31], repaired[:, :31], targets[:, :31])
    z, sz = model(base[:, 31:], transport[:, 31:], legacy[:, 31:], repaired[:, 31:], targets[:, 31:], sa)
    assert torch.equal(out, torch.cat((a, z), 1))
    assert all(torch.equal(state[k], sz[k]) for k in state)
    changed = targets.clone(); changed[:, 50:] ^= 1
    other, _ = model(base, transport, legacy, repaired, changed)
    assert torch.equal(out[:, :50], other[:, :50])
    train = SignedShellFusion().train()
    pred, _, _, _ = train(base, transport, legacy, repaired, targets, return_diagnostics=True)
    loss = F.nll_loss(pred.reshape(-1, 2), targets.reshape(-1))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in train.parameters())
    print("SYMBIOTIC380_SIGNED_SHELL_PREFLIGHT_PASS", flush=True)


if __name__ == "__main__":
    operator_check()
