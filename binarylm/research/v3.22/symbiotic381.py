"""v3.81: full-stack, source-resolved symbiotic arbitration.

The previous shell controllers saw only the final symbiotic anchor and
transport features. This controller retains every upstream predictive law
(native/contextual/calibrated/robust/symbiotic), plus all three repaired
transport shells, and learns a signed, context-conditioned correction.
The anchor is included as a zero-delta fallback. All correction heads start
at exact zero, preserving the incumbent.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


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


def _support(features):
    return torch.expm1((features[..., 1].float() * 16.0).clamp(0.0, 20.0)).clamp_min(0.0)


def build_multiview_candidates(laws, expert_names, legacy, repaired):
    """Preserve every upstream law and append three raw repaired-shell laws."""
    if legacy.ndim != 4 or repaired.shape != legacy.shape or legacy.shape[-2:] != (3, 3):
        raise ValueError("legacy/repaired features must both be [B,T,3,3]")
    missing = [name for name in expert_names if name not in laws]
    if missing:
        raise RuntimeError("missing upstream expert laws: " + ",".join(missing))
    values = [laws[name] for name in expert_names]
    if not values:
        raise ValueError("at least one upstream expert is required")
    shape = values[0].shape
    if any(v.shape != shape for v in values):
        raise ValueError("upstream expert law shapes disagree")
    legacy_support = _support(legacy)
    repaired_support = _support(repaired)
    supports = []
    for name in expert_names:
        if name == "transport_short":
            supports.append(legacy_support[..., 0])
        elif name == "transport_mid":
            supports.append(legacy_support[..., 1])
        elif name == "transport_long":
            supports.append(legacy_support[..., 2])
        elif name == "transport365":
            supports.append(legacy_support.sum(-1))
        else:
            supports.append(torch.zeros_like(legacy_support[..., 0]))
    candidate_laws = torch.stack(values, dim=-2)
    shell_odds = repaired[..., 0].float().clamp(-16.0, 16.0)
    shell_laws = torch.stack((F.logsigmoid(-shell_odds),
                              F.logsigmoid(shell_odds)), -1)
    candidate_laws = torch.cat((candidate_laws, shell_laws), dim=-2)
    candidate_support = torch.cat((torch.stack(supports, -1),
                                   repaired_support), dim=-1)
    return candidate_laws, candidate_support


class MultiViewFusion(nn.Module):
    """Shared source encoder, context reliability, attention, and signed correction."""
    def __init__(self, sources, width=128, embedding=16,
                 fast_decay=0.80, slow_decay=0.98):
        super().__init__()
        if sources < 2 or width < 64 or not 0 < fast_decay < slow_decay < 1:
            raise ValueError("invalid multi-view controller configuration")
        self.sources = int(sources) + 1  # include the anchor fallback
        self.fast_decay, self.slow_decay = float(fast_decay), float(slow_decay)
        self.source_embedding = nn.Embedding(self.sources, embedding)
        self.encoder = nn.Sequential(
            nn.Linear(10 + embedding, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
        )
        self.score = nn.Linear(width, 1)
        self.signed = nn.Linear(width, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)
        nn.init.zeros_(self.signed.weight)
        nn.init.zeros_(self.signed.bias)
        self.last_attention = None
        self.last_coefficients = None

    def initial_state(self, batch, device):
        return {
            "global": torch.zeros(batch, self.sources, 2, device=device),
            "context": torch.zeros(batch, 256, self.sources, 2, device=device),
            "counts": torch.zeros(batch, 256, device=device),
            "code": torch.zeros(batch, device=device, dtype=torch.long),
        }

    def forward(self, anchor, candidates, support, targets=None, state=None,
                trusted=True, return_diagnostics=False):
        if anchor.ndim != 3 or anchor.shape[-1] != 2:
            raise ValueError("anchor must be [B,T,2]")
        bsz, steps = anchor.shape[:2]
        if candidates.shape != (bsz, steps, self.sources - 1, 2):
            raise ValueError("candidate law shape does not match configured sources")
        if support.shape != (bsz, steps, self.sources - 1):
            raise ValueError("candidate support shape mismatch")
        if targets is not None and targets.shape != (bsz, steps):
            raise ValueError("target shape mismatch")
        if state is None:
            state = self.initial_state(bsz, anchor.device)
        gs = state["global"].to(anchor.device).clone()
        cs = state["context"].to(anchor.device).clone()
        counts = state["counts"].to(anchor.device).clone()
        code = state["code"].to(anchor.device).clone()
        batch_ids = torch.arange(bsz, device=anchor.device)
        anchor_odds = _odds(anchor)
        candidate_odds = _odds(candidates)
        all_odds = torch.cat((anchor_odds.unsqueeze(-1), candidate_odds), -1)
        all_support = torch.cat((torch.zeros_like(support[..., :1]), support.float()), -1)
        source_ids = torch.arange(self.sources, device=anchor.device)
        embeddings = self.source_embedding(source_ids)[None].expand(bsz, -1, -1)
        outputs, all_attention, all_coeff = [], [], []
        for i in range(steps):
            local = cs[batch_ids, code]
            local_count = counts[batch_ids, code]
            delta = all_odds[:, i] - anchor_odds[:, i, None]
            global_trust = torch.sigmoid((0.65 * gs[..., 0] + 0.35 * gs[..., 1]) / 0.25)
            local_trust = torch.sigmoid((0.65 * local[..., 0] + 0.35 * local[..., 1]) / 0.25)
            confidence = local_count[:, None] / (local_count[:, None] + 4.0)
            trust = global_trust * (0.5 + 0.5 * confidence * local_trust)
            support_conf = all_support[:, i] / (all_support[:, i] + 2.0)
            trust = trust * (0.25 + 0.75 * support_conf)
            trust[:, 0] = 1.0  # exact incumbent fallback is never reliability-gated
            features = torch.stack((
                all_odds[:, i] / 8.0,
                anchor_odds[:, i, None].expand(-1, self.sources) / 8.0,
                delta / 8.0,
                delta.abs() / 8.0,
                torch.log1p(all_support[:, i]) / 8.0,
                gs[..., 0], gs[..., 1],
                local[..., 0], local[..., 1],
                torch.log1p(local_count[:, None].expand(-1, self.sources)) / 8.0,
            ), -1)
            encoded = self.encoder(torch.cat((features, embeddings), -1))
            score = self.score(encoded).squeeze(-1) + torch.log(trust.clamp_min(1e-6))
            attention = torch.softmax(score, -1)
            coeff = 0.25 * torch.tanh(self.signed(encoded).squeeze(-1)) * trust
            correction = (attention * coeff * delta).sum(-1).clamp(-4.0, 4.0)
            logit = anchor_odds[:, i] + correction
            outputs.append(torch.stack((torch.zeros_like(logit), logit), -1).log_softmax(-1))
            all_attention.append(attention)
            all_coeff.append(coeff)
            if trusted and targets is not None:
                y = targets[:, i].long()
                sign = (2.0 * y.float() - 1.0)[:, None]
                anchor_lp = F.logsigmoid(sign[:, 0] * anchor_odds[:, i])
                candidate_lp = F.logsigmoid(sign * all_odds[:, i])
                improvement = (candidate_lp - anchor_lp[:, None]).clamp(-4.0, 4.0)
                fast = self.fast_decay * gs[..., 0] + (1.0 - self.fast_decay) * improvement
                slow = self.slow_decay * gs[..., 1] + (1.0 - self.slow_decay) * improvement
                gs = torch.stack((fast, slow), -1)
                local_fast = self.fast_decay * local[..., 0] + (1.0 - self.fast_decay) * improvement
                local_slow = self.slow_decay * local[..., 1] + (1.0 - self.slow_decay) * improvement
                cs[batch_ids, code] = torch.stack((local_fast, local_slow), -1)
                counts[batch_ids, code] += 1.0
                code = ((code << 1) | y) & 255
        out = torch.stack(outputs, 1) if outputs else anchor.new_empty((bsz, 0, 2))
        self.last_attention = torch.stack(all_attention, 1) if all_attention else anchor.new_empty((bsz, 0, self.sources))
        self.last_coefficients = torch.stack(all_coeff, 1) if all_coeff else anchor.new_empty((bsz, 0, self.sources))
        next_state = {"global": gs, "context": cs, "counts": counts, "code": code}
        if return_diagnostics:
            return out, next_state, self.last_attention, self.last_coefficients
        return out, next_state


class MultiViewPredictor(nn.Module):
    """Outer sidecar retaining the complete upstream predictive ensemble."""
    def __init__(self, base, anchor_mode="symbiotic378", fusion=None):
        super().__init__()
        available = tuple(getattr(base, "names", ()))
        if anchor_mode not in available or "transport365" not in available:
            raise ValueError("v3.81 requires symbiotic378 anchor and transport365")
        self.base = base
        self.anchor_mode = anchor_mode
        self.expert_names = tuple(name for name in available if name != anchor_mode)
        self.fusion = fusion or MultiViewFusion(len(self.expert_names) + 3)
        self.names = available + ("symbiotic381",)
        self.mode, self.generated = "symbiotic381", False
        self.last_laws = {}

    @torch.no_grad()
    def forward(self, x, state=None):
        base_state, fusion_state = (None, None) if state is None else state
        self.base.generated = self.generated
        self.base.mode = self.anchor_mode
        _, next_base = self.base(x, base_state)
        laws = self.base.last_laws
        if _find_attr(self.base, "last_transport_parallel_safe") is not True:
            raise RuntimeError("v3.81 requires identity-preserving parallel transport")
        legacy = _find_attr(self.base, "last_legacy_transport_features")
        repaired = _find_attr(self.base, "last_repaired_transport_features")
        if legacy is None or repaired is None:
            raise RuntimeError("v3.81 requires raw legacy and repaired transport features")
        candidates, support = build_multiview_candidates(
            laws, self.expert_names, legacy.to(x.device), repaired.to(x.device)
        )
        fused, next_fusion = self.fusion(
            laws[self.anchor_mode], candidates.to(x.device), support.to(x.device),
            targets=x, state=fusion_state, trusted=not self.generated
        )
        self.last_laws = dict(laws)
        self.last_laws["symbiotic381"] = fused
        return self.last_laws[self.mode], (next_base, next_fusion)


@torch.no_grad()
def collect_multiview_calibration(model, bits, chunk):
    if bits.ndim != 2 or bits.shape[0] != 1 or chunk <= 0:
        raise ValueError("bits must be [1,T] and chunk positive")
    view = _find_attr(model, "transport")
    if view is None or getattr(view, "preserves_incumbent", False) is not True:
        raise RuntimeError("calibration requires identity-preserving parallel transport")
    if getattr(view, "before_start", None) is None and not getattr(view, "seed_history", False):
        # Prefix-only views must seed their final historical bytes into the query.
        raise RuntimeError("prefix-only calibration requires seed_history=True")
    model.generated = False
    model.mode = "symbiotic378"
    state = None
    rows = [[] for _ in range(4)]
    expert_names = tuple(name for name in model.names if name != "symbiotic378")
    for block in bits.split(chunk, dim=1):
        _, state = model(block, state)
        laws = model.last_laws
        legacy = _find_attr(model, "last_legacy_transport_features")
        repaired = _find_attr(model, "last_repaired_transport_features")
        if legacy is None or repaired is None:
            raise RuntimeError("missing parallel retrieval feature families")
        candidates, support = build_multiview_candidates(laws, expert_names, legacy, repaired)
        values = (laws["symbiotic378"], candidates, support, block)
        for bucket, value in zip(rows, values):
            bucket.append(value.detach().cpu())
    return tuple(torch.cat(bucket, 1) for bucket in rows), expert_names


def multiview_oracle_diagnostics(rows, expert_names):
    """Measure whether the exposed source set contains any conditional headroom.

    This is a deliberately non-deployable per-position oracle: it sees the
    target only to establish an upper bound. It separates missing information
    from a controller that fails to route information already present.
    """
    anchor, candidates, support, targets = rows
    y = targets.long()
    anchor_lp = anchor.gather(-1, y[..., None]).squeeze(-1)
    candidate_lp = candidates.gather(
        -1, y[..., None, None].expand(-1, -1, candidates.shape[-2], 1)
    ).squeeze(-1)
    all_lp = torch.cat((anchor_lp.unsqueeze(-1), candidate_lp), -1)
    best_lp, winner = all_lp.max(-1)
    gain = (candidate_lp - anchor_lp.unsqueeze(-1)) * (8.0 / 0.6931471805599453)
    oracle_gain = (best_lp - anchor_lp).mean() * (8.0 / 0.6931471805599453)
    names = ["symbiotic378", *expert_names,
             "repaired_8_11", "repaired_12_15", "repaired_16_plus"]
    winner_share = torch.bincount(winner.reshape(-1), minlength=len(names)).float()
    winner_share /= max(1, winner.numel())
    return {
        "candidate_count_excluding_anchor": int(candidates.shape[-2]),
        "oracle_best_gain_bpb": float(oracle_gain),
        "fraction_any_source_beats_anchor": float((candidate_lp > anchor_lp.unsqueeze(-1)).any(-1).float().mean()),
        "anchor_winner_fraction": float(winner_share[0]),
        "winner_share": {name: float(winner_share[i]) for i, name in enumerate(names)},
        "mean_source_gain_bpb": {
            name: float(gain[..., i].mean()) for i, name in enumerate(names[1:])
        },
    }


def fit_multiview(rows, steps=1200, lr=0.0005, seed=38101,
                  unroll=128, warmup=256, device="cpu", teacher_weight=0.025):
    if steps <= 0 or unroll <= 0 or warmup < 0 or teacher_weight < 0:
        raise ValueError("invalid multi-view optimization schedule")
    device = torch.device(device)
    anchor, candidates, support, targets = (v.to(device) for v in rows)
    if anchor.shape[:2] != targets.shape or candidates.shape[:2] != targets.shape:
        raise ValueError("multiview calibration shape mismatch")
    if candidates.shape[-1] != 2 or support.shape != candidates.shape[:-1]:
        raise ValueError("multiview candidate/support shape mismatch")
    if anchor.shape[0] != 1 or anchor.shape[1] <= unroll:
        raise ValueError("need one contiguous calibration sequence longer than unroll")
    torch.manual_seed(seed)
    model = MultiViewFusion(candidates.shape[-2]).to(device).train()
    initial_parameters = torch.cat([p.detach().reshape(-1).clone() for p in model.parameters()])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed + 1)
    total = anchor.shape[1]
    train_total = int(total * 0.8)
    if train_total <= unroll + warmup or total - train_total <= 128:
        raise ValueError("multi-view calibration needs 80/20 train/holdout spans")
    first_nll = last_nll = last_kl = None
    for step in range(steps):
        start = int(torch.randint(0, train_total - unroll, (1,), generator=generator))
        warm_start = max(0, start - warmup)
        state = None
        if start > warm_start:
            with torch.no_grad():
                _, state = model(anchor[:, warm_start:start], candidates[:, warm_start:start],
                                 support[:, warm_start:start], targets[:, warm_start:start], state)
        pred, _, attention, _ = model(
            anchor[:, start:start+unroll], candidates[:, start:start+unroll],
            support[:, start:start+unroll], targets[:, start:start+unroll],
            state, return_diagnostics=True)
        y = targets[:, start:start+unroll].long()
        nll = F.nll_loss(pred.reshape(-1, 2), y.reshape(-1))
        candidate_laws = torch.cat((anchor[:, start:start+unroll, None, :],
                                    candidates[:, start:start+unroll]), dim=-2)
        teacher_lp = candidate_laws.gather(
            -1, y[:, :, None, None].expand(-1, -1, candidate_laws.shape[-2], 1)
        ).squeeze(-1)
        teacher = torch.softmax(
            (teacher_lp - teacher_lp[..., :1]) / 0.5, dim=-1
        ).detach()
        kl = (teacher * (teacher.clamp_min(1e-8).log()
                         - attention.clamp_min(1e-8).log())).sum(-1).mean()
        loss = nll + teacher_weight * kl
        if first_nll is None:
            first_nll = float(nll.detach())
        last_nll, last_kl = float(nll.detach()), float(kl.detach())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    model.eval().requires_grad_(False)
    trained_parameters = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
    parameter_delta = float(torch.linalg.vector_norm(trained_parameters - initial_parameters))
    holdout_anchor = anchor[:, train_total:]
    holdout_candidates = candidates[:, train_total:]
    holdout_support = support[:, train_total:]
    holdout_targets = targets[:, train_total:]
    probe_length = holdout_anchor.shape[1]
    with torch.no_grad():
        probe, _, attention, coefficients = model(
            holdout_anchor, holdout_candidates, holdout_support,
            holdout_targets, state=None, trusted=True, return_diagnostics=True
        )
        anchor_probe = holdout_anchor
        y_probe = holdout_targets.long()
        anchor_nll = F.nll_loss(anchor_probe.reshape(-1, 2), y_probe.reshape(-1))
        fitted_nll = F.nll_loss(probe.reshape(-1, 2), y_probe.reshape(-1))
        entropy = -(attention.clamp_min(1e-8) * attention.clamp_min(1e-8).log()).sum(-1)
        correction = _odds(probe) - _odds(anchor_probe)
    model.fit_summary = {
        "steps": int(steps),
        "first_sample_nll": first_nll,
        "last_sample_nll": last_nll,
        "last_sample_teacher_kl": last_kl,
        "parameter_delta_l2": parameter_delta,
        "probe_bits": int(probe_length),
        "training_bits": int(train_total),
        "holdout_fraction": float(probe_length / total),
        "probe_anchor_nll": float(anchor_nll),
        "probe_fitted_nll": float(fitted_nll),
        "probe_gain_bpb": float((anchor_nll - fitted_nll) * (8.0 / 0.6931471805599453)),
        "mean_abs_correction_logit": float(correction.abs().mean()),
        "max_abs_correction_logit": float(correction.abs().max()),
        "mean_attention_entropy": float(entropy.mean()),
        "mean_abs_signed_coefficient": float(coefficients.abs().mean()),
    }
    return model.cpu()


def operator_check():
    torch.manual_seed(38101)
    b, t, n = 2, 101, 9
    anchor = torch.randn(b, t, 2).log_softmax(-1)
    candidates = torch.randn(b, t, n, 2).log_softmax(-1)
    support = torch.rand(b, t, n) * 8.0
    targets = torch.randint(0, 2, (b, t))
    model = MultiViewFusion(n)
    out, state, attn, coeff = model(anchor, candidates, support, targets,
                                    return_diagnostics=True)
    assert torch.allclose(out, anchor, atol=2e-6, rtol=0)
    assert torch.allclose(attn.sum(-1), torch.ones(b, t), atol=2e-6)
    assert torch.count_nonzero(coeff) == 0
    left, sl = model(anchor[:, :37], candidates[:, :37], support[:, :37], targets[:, :37])
    right, sr = model(anchor[:, 37:], candidates[:, 37:], support[:, 37:], targets[:, 37:], sl)
    assert torch.equal(out, torch.cat((left, right), 1))
    assert all(torch.equal(state[k], sr[k]) for k in state)
    changed = targets.clone()
    changed[:, 60:] ^= 1
    other, _ = model(anchor, candidates, support, changed)
    assert torch.equal(out[:, :60], other[:, :60])
    train = MultiViewFusion(n).train()
    pred, _, _, _ = train(anchor, candidates, support, targets, return_diagnostics=True)
    loss = F.nll_loss(pred.reshape(-1, 2), targets.reshape(-1))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in train.parameters())
    print("SYMBIOTIC381_MULTIVIEW_PREFLIGHT_PASS", flush=True)


if __name__ == "__main__":
    operator_check()
