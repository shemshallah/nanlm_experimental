"""v3.79: shell-resolved symbiotic transport arbitration.

Extends the highest incumbent symbiotic law with six separately scored
retrieval candidates: three raw legacy lanes and repaired 8-11 / 12-15 /
16-byte shells, while retaining the incumbent fused law as candidate zero.
Requires parallel repaired retrieval; pooled compatibility-adapter features
are rejected so the incumbent Fusion and anchor remain untouched.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

SOURCES = 7  # incumbent fused law + three legacy lanes + three repaired shells
SHELLS = 6
FEATURES = 95
PAIR_I = (0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4, 5)
PAIR_J = (1, 2, 3, 4, 5, 6, 2, 3, 4, 5, 6, 3, 4, 5, 6, 4, 5, 6, 5, 6, 6)


def _odds(law):
    return (law[..., 1] - law[..., 0]).float().clamp(-20.0, 20.0)


def _find_attr(root, name):
    seen, stack = set(), [root]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        value = getattr(obj, name, None)
        if value is not None:
            return value
        child = getattr(obj, "base", None)
        if child is not None:
            stack.append(child)
    return None


def make_features(base, transport, legacy, repaired, global_rel, local_rel, count):
    """Build relational features for all seven competing predictive laws."""
    b, t = _odds(base), _odds(transport)
    if legacy.shape != (*b.shape, 3, 3) or repaired.shape != (*b.shape, 3, 3):
        raise ValueError("legacy and repaired features must both be [B,T,3,3]")
    retrieval = torch.cat((legacy.detach().float(), repaired.detach().float()), -2)
    raw_odds = retrieval[..., 0].clamp(-16, 16)
    # Retrieval stores log1p(support)/16. Decode counts before compression.
    support_counts = torch.expm1((retrieval[..., 1] * 16.0).clamp(0.0, 20.0))
    support_counts = support_counts.clamp_min(0.0)
    support = torch.log1p(support_counts) / 8.0
    mass = retrieval[..., 2].clamp(-12, 12) / 8.0
    candidates = torch.cat((t.unsqueeze(-1), raw_odds), -1)
    scaled = candidates / 8.0
    # Fixed pair ordering keeps the seven-way relation map vectorized.
    left, right = scaled[..., list(PAIR_I)], scaled[..., list(PAIR_J)]
    pair_delta = left - right
    pair_agreement = left * right
    disagreement = scaled.std(-1, unbiased=False, keepdim=True)
    gr = global_rel[:, None].expand(-1, b.shape[1], -1, -1).flatten(-2)
    lr = local_rel[:, None].expand(-1, b.shape[1], -1, -1).flatten(-2)
    cf = (torch.log1p(count.clamp_min(0.0)) / 8.0)[:, None, None].expand(-1, b.shape[1], 1)
    core = torch.stack((b / 8.0, t / 8.0, (t-b) / 8.0, (t-b).abs() / 8.0), -1)
    features = torch.cat((core, scaled, support, mass, disagreement,
                          pair_delta, pair_agreement, gr, lr, cf), -1)
    if features.shape[-1] != FEATURES:
        raise RuntimeError(f"symbiotic379 feature schema mismatch: {features.shape[-1]} != {FEATURES}")
    return features, retrieval, support_counts


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, width)
        self.down = nn.Linear(width, width)
        self.scale = nn.Parameter(torch.tensor(0.10))

    def forward(self, x):
        h = self.down(F.silu(self.up(self.norm(x))))
        return x + self.scale * h


class ShellSymbioticFusion(nn.Module):
    """192-wide, three-block controller with per-source prequential trust."""
    def __init__(self, width=192, fast_decay=0.80, slow_decay=0.98):
        super().__init__()
        if width < 64 or not 0 < fast_decay < slow_decay < 1:
            raise ValueError("invalid controller configuration")
        self.fast_decay, self.slow_decay = float(fast_decay), float(slow_decay)
        self.input = nn.Sequential(nn.Linear(FEATURES, width), nn.SiLU())
        self.blocks = nn.Sequential(ResidualBlock(width), ResidualBlock(width), ResidualBlock(width))
        # Seven source logits + residual gate + 21 pair-interaction
        # coefficients + bounded interaction gate.
        self.output = nn.Linear(width, SOURCES + 2 + len(PAIR_I))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.last_interaction = None

    def initial_state(self, batch, device):
        return {
            "global": torch.zeros(batch, SOURCES, 2, device=device),
            "context": torch.zeros(batch, 256, SOURCES, 2, device=device),
            "counts": torch.zeros(batch, 256, device=device),
            "code": torch.zeros(batch, device=device, dtype=torch.long),
        }

    def forward(self, base, transport, legacy, repaired, targets=None, state=None,
                trusted=True, outer_cap=None, return_diagnostics=False):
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
        if gs.shape != (bsz, SOURCES, 2) or cs.shape != (bsz, 256, SOURCES, 2):
            raise ValueError("reliability state schema mismatch")
        if outer_cap is None:
            outer_cap = torch.ones(bsz, device=base.device)
        batch_ids = torch.arange(bsz, device=base.device)
        bo, to = _odds(base), _odds(transport)
        # Candidate 0 is the incumbent fused law; 1-3 are legacy lanes;
        # 4-6 are repaired disjoint shells. Keep each law independently visible.
        legacy_odds = legacy[..., 0].float().clamp(-16, 16)
        repaired_odds = repaired[..., 0].float().clamp(-16, 16)
        candidates = torch.cat((to.unsqueeze(-1), legacy_odds, repaired_odds), -1)
        support_counts = torch.expm1(
            (torch.cat((legacy[..., 1], repaired[..., 1]), -1).float() * 16.0)
            .clamp(0.0, 20.0)
        ).clamp_min(0.0)
        outputs, all_alpha, all_weights, all_interaction = [], [], [], []
        for i in range(steps):
            slot = code
            local = cs[batch_ids, slot]
            local_count = counts[batch_ids, slot]
            feat, _, _ = make_features(base[:, i:i+1], transport[:, i:i+1],
                                    legacy[:, i:i+1], repaired[:, i:i+1],
                                    gs, local, local_count)
            h = self.blocks(self.input(feat[:, 0]))
            raw = self.output(h)
            trust_g = torch.sigmoid((0.65 * gs[..., 0] + 0.35 * gs[..., 1]) / 0.25)
            trust_l = torch.sigmoid((0.65 * local[..., 0] + 0.35 * local[..., 1]) / 0.25)
            confidence = local_count[:, None] / (local_count[:, None] + 4.0)
            trust = trust_g * (0.5 + 0.5 * confidence * trust_l)
            lane_support = support_counts[:, i]
            source_support = torch.cat((lane_support.sum(-1, keepdim=True), lane_support), -1)
            support_confidence = torch.ones_like(source_support)
            support_confidence[:, 1:] = source_support[:, 1:] / (source_support[:, 1:] + 2.0)
            trust = trust * (0.25 + 0.75 * support_confidence)
            weights = torch.softmax(raw[:, :SOURCES], -1) * trust
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
            alpha = (2.0 * (torch.sigmoid(raw[:, SOURCES]) - 0.5)).clamp(0.0, 1.0)
            alpha = alpha * (weights * trust).sum(-1) * outer_cap.to(base.device)
            delta = candidates[:, i] - bo[:, i, None]
            # Explicit second-order symbiosis: learn which pairs of sources
            # become useful together (or cancel each other), beyond a simple
            # seven-way weighted average. Pair coefficients start at zero;
            # the interaction gate is nonzero but sees an exactly zero signal,
            # so the entire controller remains an exact identity at init.
            pair_delta = (delta[:, list(PAIR_I)] / 8.0) * (delta[:, list(PAIR_J)] / 8.0)
            pair_coeff = torch.tanh(raw[:, SOURCES + 1:SOURCES + 1 + len(PAIR_I)])
            pair_trust = (
                trust[:, list(PAIR_I)] * trust[:, list(PAIR_J)]
            ).clamp_min(0.0).sqrt()
            pair_signal = torch.tanh(
                (pair_coeff * pair_delta * pair_trust).sum(-1) / len(PAIR_I)
            )
            interaction_gate = 0.5 * torch.sigmoid(raw[:, -1])
            interaction = interaction_gate * pair_signal
            logit = bo[:, i] + alpha * (weights * delta).sum(-1) + interaction
            outputs.append(torch.stack((torch.zeros_like(logit), logit), -1).log_softmax(-1))
            all_alpha.append(alpha)
            all_weights.append(weights)
            all_interaction.append(interaction)
            # Strictly prequential: current target updates reliability only
            # after this position's prediction has been emitted.
            if trusted and targets is not None:
                y = targets[:, i].long()
                base_lp = base[:, i].float().gather(-1, y[:, None]).squeeze(-1)
                candidate_laws = torch.stack((
                    F.logsigmoid(-candidates[:, i]),
                    F.logsigmoid(candidates[:, i]),
                ), -1)
                candidate_lp = candidate_laws.gather(
                    -1, y[:, None, None].expand(-1, SOURCES, 1)
                ).squeeze(-1)
                improvement = (candidate_lp - base_lp[:, None]).clamp(-4.0, 4.0)
                fast = self.fast_decay * gs[..., 0] + (1-self.fast_decay) * improvement
                slow = self.slow_decay * gs[..., 1] + (1-self.slow_decay) * improvement
                gs = torch.stack((fast, slow), -1)
                local_fast = self.fast_decay * local[..., 0] + (1-self.fast_decay) * improvement
                local_slow = self.slow_decay * local[..., 1] + (1-self.slow_decay) * improvement
                cs[batch_ids, slot] = torch.stack((local_fast, local_slow), -1)
                counts[batch_ids, slot] += 1.0
                code = ((code << 1) | y) & 255
        out = torch.stack(outputs, 1) if outputs else base.new_empty((bsz, 0, 2))
        self.last_interaction = (
            torch.stack(all_interaction, 1) if all_interaction
            else base.new_empty((bsz, 0))
        )
        next_state = {"global": gs, "context": cs, "counts": counts, "code": code}
        if return_diagnostics:
            return out, next_state, torch.stack(all_alpha, 1), torch.stack(all_weights, 1)
        return out, next_state


class ShellSymbioticPredictor(nn.Module):
    """Add shell arbitration above the highest available incumbent law."""
    def __init__(self, base, fusion=None, anchor_mode=None):
        super().__init__()
        available = set(getattr(base, "names", ()))
        if anchor_mode is None:
            anchor_mode = "symbiotic378" if "symbiotic378" in available else "symbiotic371"
        if anchor_mode not in available or "transport365" not in available:
            raise ValueError("v3.79 requires its anchor law and transport365")
        self.base = base
        self.anchor_mode = str(anchor_mode)
        self.fusion = (fusion or ShellSymbioticFusion()).eval()
        self.names = tuple(base.names) + ("symbiotic379",)
        self.mode, self.generated = "symbiotic379", False
        self.last_laws, self.last_alpha, self.last_weights = {}, None, None

    @torch.no_grad()
    def forward(self, x, state=None):
        base_state, fusion_state = (None, None) if state is None else state
        self.base.generated = self.generated
        # If v3.78 is present, anchor to its complete residual law rather than
        # silently bypassing it for its v3.71 parent.
        self.base.mode = self.anchor_mode
        _, next_base = self.base(x, base_state)
        laws = self.base.last_laws
        if self.anchor_mode not in laws or "transport365" not in laws:
            raise RuntimeError("v3.79 anchor/transport law missing from incumbent stack")
        # Prefer the raw, unmodified legacy tensor. A diagnostic pooled
        # compatibility adapter may also expose last_transport_features, but
        # that is not a valid independent legacy candidate or incumbent input.
        parallel_safe = _find_attr(self.base, "last_transport_parallel_safe")
        if parallel_safe is not True:
            raise RuntimeError(
                "v3.79 requires HybridParallelDisjointTransportView; "
                "pooled compatibility transport changes the incumbent law"
            )
        legacy = _find_attr(self.base, "last_legacy_transport_features")
        repaired = _find_attr(self.base, "last_repaired_transport_features")
        if legacy is None or repaired is None:
            raise RuntimeError("v3.79 requires raw legacy features and parallel repaired shells")
        # Source-specific prequential trust is maintained by this controller.
        # Do not reinterpret a nested wrapper's final state as another router.
        fused, next_fusion, alpha, weights = self.fusion(
            laws[self.anchor_mode], laws["transport365"], legacy.to(x.device),
            repaired.to(x.device), targets=x, state=fusion_state,
            trusted=not self.generated, outer_cap=None, return_diagnostics=True)
        self.last_laws = dict(laws)
        self.last_laws["symbiotic379"] = fused
        self.last_alpha, self.last_weights = alpha, weights
        return self.last_laws[self.mode], (next_base, next_fusion)


def operator_check():
    torch.manual_seed(37901)
    b, t = 2, 97
    base = torch.randn(b, t, 2).log_softmax(-1)
    transport = torch.randn(b, t, 2).log_softmax(-1)
    legacy = torch.randn(b, t, 3, 3)
    repaired = torch.randn(b, t, 3, 3)
    targets = torch.randint(0, 2, (b, t))
    model = ShellSymbioticFusion()
    out, state, alpha, weights = model(base, transport, legacy, repaired,
                                       targets, return_diagnostics=True)
    assert torch.equal(alpha, torch.zeros_like(alpha))
    assert torch.allclose(out, base, atol=2e-6, rtol=0)
    assert torch.isfinite(weights).all()
    left, sl = model(base[:, :31], transport[:, :31], legacy[:, :31],
                     repaired[:, :31], targets[:, :31])
    right, sr = model(base[:, 31:], transport[:, 31:], legacy[:, 31:],
                      repaired[:, 31:], targets[:, 31:], sl)
    assert torch.equal(out, torch.cat((left, right), 1))
    assert all(torch.equal(state[k], sr[k]) for k in state)
    changed = targets.clone()
    changed[:, 50:] ^= 1
    other, _ = model(base, transport, legacy, repaired, changed)
    assert torch.equal(out[:, :50], other[:, :50])
    # Repaired shell features must influence the learned gate after it is opened.
    with torch.no_grad():
        model.output.bias[-1] = 1.0
    a, _, _, wa = model(base, transport, legacy, repaired,
                        targets, return_diagnostics=True)
    altered = repaired.clone()
    altered[..., 0] *= -1
    z, _, _, wz = model(base, transport, legacy, altered,
                        targets, return_diagnostics=True)
    assert not torch.allclose(a, z) or not torch.allclose(wa, wz)
    train = ShellSymbioticFusion().train()
    pred, _, _, _ = train(base, transport, legacy, repaired, targets,
                          return_diagnostics=True)
    loss = F.nll_loss(pred.reshape(-1, 2), targets.reshape(-1))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in train.parameters())
    print("SYMBIOTIC379_SHELL_FUSION_PREFLIGHT_PASS", flush=True)


if __name__ == "__main__":
    operator_check()


def fit_shell_fusion(rows, steps=1200, lr=0.0005, seed=37901,
                     unroll=128, warmup=256, device="cpu"):
    """Fit only the new arbitration controller on causal training-only rows.

    rows = (anchor_law, transport365, legacy_features,
            repaired_shell_features, targets). Validation/test rows must never
    be supplied. Warmup reconstructs the recurrent reliability state without
    gradients before each truncated-BPTT update. Set device="cuda" to fit on
    an available accelerator; the frozen sidecar is returned on CPU.
    """
    device = torch.device(device)
    base, transport, legacy, repaired, targets = (value.to(device) for value in rows)
    if base.shape != transport.shape or base.shape[:2] != targets.shape:
        raise ValueError("calibration law/target shapes disagree")
    expected = (*targets.shape, 3, 3)
    if legacy.shape != expected or repaired.shape != expected:
        raise ValueError("calibration retrieval shape mismatch")
    if base.shape[0] != 1 or base.shape[1] <= unroll:
        raise ValueError("need one contiguous training-only calibration sequence")
    if steps <= 0 or unroll <= 0 or warmup < 0:
        raise ValueError("invalid optimization schedule")
    torch.manual_seed(seed)
    model = ShellSymbioticFusion().to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed + 1)
    total = base.shape[1]
    for _ in range(steps):
        start = int(torch.randint(0, total-unroll, (1,), generator=generator))
        warm_start = max(0, start-warmup)
        state = None
        if start > warm_start:
            with torch.no_grad():
                _, state = model(base[:, warm_start:start],
                                 transport[:, warm_start:start],
                                 legacy[:, warm_start:start],
                                 repaired[:, warm_start:start],
                                 targets[:, warm_start:start], state)
        pred, _, alpha, weights = model(
            base[:, start:start+unroll],
            transport[:, start:start+unroll],
            legacy[:, start:start+unroll],
            repaired[:, start:start+unroll],
            targets[:, start:start+unroll], state,
            return_diagnostics=True)
        y = targets[:, start:start+unroll].long()
        nll = F.nll_loss(pred.reshape(-1, 2), y.reshape(-1))
        sparse = alpha.square().mean()
        smooth = (alpha[:, 1:] - alpha[:, :-1]).abs().mean() if unroll > 1 else alpha.new_zeros(())
        # Avoid forcing equal traffic across heterogeneous evidence sources.
        interaction_penalty = model.last_interaction.square().mean()
        loss = nll + 0.001 * sparse + 0.001 * smooth + 0.001 * interaction_penalty
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                       error_if_nonfinite=True)
        optimizer.step()
    # The incumbent hybrid's outer laws are CPU-resident. Keep the fitted
    # sidecar portable and return it to CPU after optional accelerator training.
    model.eval().requires_grad_(False)
    return model.cpu()


@torch.no_grad()
def collect_shell_calibration(model, bits, chunk, index_is_strict_prefix=False):
    """Collect causal training-only rows for fit_shell_fusion.

    Safe modes are deliberately narrow:
    1. Use before_start only when index positions preserve source-corpus byte
       offsets, so the strict-past cutoff uses the same coordinate system.
    2. With before_start=None, explicitly attest index_is_strict_prefix=True:
       the index must contain only bytes before this calibration stream and
       must end at its start. Merely excluding calibration bytes is NOT enough;
       an index containing a later suffix leaks future evidence.
    """
    if bits.ndim != 2 or bits.shape[0] != 1 or chunk <= 0:
        raise ValueError("bits must be [1,T] and chunk must be positive")
    view = _find_attr(model.base, "transport")
    if view is None or getattr(view, "preserves_incumbent", False) is not True:
        raise RuntimeError("calibration requires incumbent-preserving parallel transport")
    if getattr(view, "before_start", None) is None and not index_is_strict_prefix:
        raise ValueError(
            "set an exact source-coordinate before_start or explicitly attest "
            "index_is_strict_prefix=True; disjointness alone does not prove "
            "that all indexed bytes are historical"
        )
    if getattr(view, "before_start", None) is not None and not getattr(
        view, "positions_are_source_offsets", False
    ):
        raise ValueError("before_start requires source-coordinate index positions")
    model.generated = False
    model.mode = "symbiotic379"
    state = None
    rows = [[] for _ in range(5)]
    for block in bits.split(chunk, dim=1):
        _, state = model(block, state)
        laws = model.last_laws
        parallel_safe = _find_attr(model.base, "last_transport_parallel_safe")
        if parallel_safe is not True:
            raise RuntimeError("calibration requires incumbent-preserving parallel transport")
        legacy = _find_attr(model.base, "last_legacy_transport_features")
        repaired = _find_attr(model.base, "last_repaired_transport_features")
        if legacy is None or repaired is None:
            raise RuntimeError("calibration requires raw legacy features and parallel repaired shells")
        values = (laws[model.anchor_mode], laws["transport365"],
                  legacy, repaired, block)
        for bucket, value in zip(rows, values):
            bucket.append(value.detach().cpu())
    return tuple(torch.cat(bucket, 1) for bucket in rows)
