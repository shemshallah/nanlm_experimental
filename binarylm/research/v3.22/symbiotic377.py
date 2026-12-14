"""v3.77: multi-timescale predictive-state symbiosis.

This outer continuation preserves the complete v3.74/v3.75 symbiotic stack:
native, contextual3, transport365, robust367, symbiotic370, and symbiotic371.
A causal recurrent state coordinates all six laws with bounded residual
corrections. The complete nested state is preserved.

No target is consumed by inference. Targets are used only by the offline,
training-only calibration routine.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

EXPERTS = ("native", "contextual3", "transport365", "robust367", "symbiotic370", "symbiotic371")
N_EXPERTS = len(EXPERTS)
FEATURES = 2 * N_EXPERTS + (N_EXPERTS * (N_EXPERTS - 1)) // 2 + 4


def fusion_features(laws: torch.Tensor,
                    transport_features: torch.Tensor) -> torch.Tensor:
    """Prediction-time features from [B,T,N_EXPERTS,2] laws and transport."""
    if laws.ndim != 4 or laws.shape[-2:] != (N_EXPERTS, 2):
        raise ValueError("laws must be [batch,time,N_EXPERTS,2]")
    if transport_features.shape != (*laws.shape[:2], 3, 3):
        raise ValueError("transport_features must be [batch,time,3,3]")
    lp = laws.detach().float()
    p = lp.exp().clamp_min(1e-8)
    odds = (lp[..., 1] - lp[..., 0]).clamp(-16, 16) / 8.0
    entropy = (-(p * lp).sum(-1)).clamp_min(0.0) / math.log(2.0)
    pairs = [(i, j) for i in range(N_EXPERTS) for j in range(i + 1, N_EXPERTS)]
    disagreement = torch.stack(
        [(odds[..., i] - odds[..., j]).abs() for i, j in pairs], -1
    ).clamp(0, 16) / 8.0
    tf = transport_features.detach().float()
    support = torch.sigmoid(3.0 * tf[..., 1].clamp(-8, 8))
    retrieval_odds = tf[..., 0].clamp(-16, 16)
    agreement = torch.exp(
        -(retrieval_odds - retrieval_odds.mean(-1, keepdim=True)).abs().mean(-1) / 4.0
    )
    return torch.cat((odds, entropy, disagreement, support,
                      agreement.unsqueeze(-1)), -1)


class PredictiveStateFusion(nn.Module):
    """Fast/medium/slow recurrent state with reciprocal state exchange."""
    def __init__(self, hidden: int = 16, weight_floor: float = 0.03,
                 residual_bound: float = 0.5):
        super().__init__()
        if hidden < 4:
            raise ValueError("hidden must be at least 4")
        if not 0.0 <= weight_floor < 1.0 / N_EXPERTS:
            raise ValueError("weight_floor must be in [0,1/N_EXPERTS)")
        if not 0.0 <= residual_bound <= 2.0:
            raise ValueError("residual_bound must be in [0,2]")
        self.hidden = int(hidden)
        self.weight_floor = float(weight_floor)
        self.residual_bound = float(residual_bound)
        self.state_update = nn.Linear(FEATURES + 3 * hidden, hidden)
        self.gate = nn.Sequential(
            nn.Linear(FEATURES + 3 * hidden, 64), nn.SiLU(),
            nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, N_EXPERTS),
        )
        self.residual = nn.Sequential(
            nn.Linear(FEATURES + 3 * hidden, 32), nn.SiLU(),
            nn.Linear(32, N_EXPERTS),
        )
        # Fast, medium and slow state half-lives. These are learned.
        targets = torch.tensor([0.50, 0.95, 0.995]).clamp(1e-4, 0.998)
        self.decay_logits = nn.Parameter(torch.logit(targets / 0.999))
        nn.init.zeros_(self.gate[-1].weight)
        with torch.no_grad():
            self.gate[-1].bias.copy_(torch.tensor([-0.20, 0.30, -0.20, 0.10, 0.10, 0.20]))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def initial_state(self, batch: int, device, dtype=torch.float32):
        return torch.zeros(batch, 3, self.hidden, device=device, dtype=dtype)

    def forward(self, laws: torch.Tensor, transport_features: torch.Tensor,
                state: torch.Tensor | None = None, return_weights: bool = False):
        if laws.ndim != 4 or laws.shape[-2:] != (N_EXPERTS, 2):
            raise ValueError("laws must be [batch,time,3,2]")
        f = fusion_features(laws, transport_features)
        bsz, steps, _ = f.shape
        if state is None:
            state = self.initial_state(bsz, f.device, f.dtype)
        if state.shape != (bsz, 3, self.hidden):
            raise ValueError("predictive state shape mismatch")
        state = state.to(device=f.device, dtype=f.dtype)
        decay = 0.999 * self.decay_logits.sigmoid()
        outputs, all_weights = [], []
        for t in range(steps):
            ft = f[:, t]
            joint = torch.cat((ft, state.flatten(1)), -1)
            candidate = torch.tanh(self.state_update(joint))
            state = decay[None, :, None] * state + (1.0 - decay)[None, :, None] * candidate[:, None, :]
            joint = torch.cat((ft, state.flatten(1)), -1)
            weights = self.gate(joint).softmax(-1)
            weights = (1.0 - N_EXPERTS * self.weight_floor) * weights + self.weight_floor
            expert_odds = (laws[:, t, :, 1] - laws[:, t, :, 0]).float()
            base_odds = (weights * expert_odds).sum(-1)
            correction = self.residual(joint).tanh()
            correction = self.residual_bound * (weights * correction).sum(-1)
            logit = base_odds + correction
            outputs.append(torch.stack((torch.zeros_like(logit), logit), -1).log_softmax(-1))
            all_weights.append(weights)
        out = torch.stack(outputs, 1) if outputs else laws.new_empty((bsz, 0, 2))
        weights = torch.stack(all_weights, 1) if all_weights else laws.new_empty((bsz, 0, N_EXPERTS))
        if return_weights:
            return out, state, weights
        return out, state


def find_transport_features(root):
    """Find the live transport feature tensor through nested preserved wrappers."""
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


class StatefulSymbioticPredictor(nn.Module):
    """Wrap the complete preserved v3.74/v3.75 stack without replacing experts."""
    def __init__(self, robust, fusion: PredictiveStateFusion):
        super().__init__()
        self.base = robust
        self.fusion = fusion.eval()
        self.names = tuple(robust.names) + ("symbiotic377",)
        self.mode = "symbiotic377"
        self.generated = False
        self.last_laws = {}
        self.last_weights = None
        self.last_router = None

    @torch.no_grad()
    def forward(self, x, state=None):
        base_state, fusion_state = (None, None) if state is None else state
        self.base.generated = self.generated
        # Preserve and execute the complete existing v3.74/v3.75 stack.
        self.base.mode = "symbiotic371"
        _, next_base = self.base(x, base_state)
        laws = self.base.last_laws
        missing = [name for name in EXPERTS if name not in laws]
        if missing:
            raise RuntimeError("missing symbiotic experts: " + ",".join(missing))
        stacked = torch.stack([laws[name] for name in EXPERTS], -2)
        tf = find_transport_features(self.base)
        if tf is None:
            tf = torch.zeros((*x.shape, 3, 3), dtype=torch.float32, device=x.device)
        fused, next_fusion, weights = self.fusion(
            stacked, tf.to(stacked.device), fusion_state, return_weights=True
        )
        self.last_laws = dict(laws)
        self.last_laws["symbiotic377"] = fused
        self.last_weights = weights
        self.last_router = self.base.last_router
        if self.mode not in self.last_laws:
            raise KeyError("unknown evidence mode: " + str(self.mode))
        return self.last_laws[self.mode], (next_base, next_fusion)


@torch.no_grad()
def collect_calibration(model, bits: torch.Tensor, chunk: int):
    """Collect causal prediction laws/features on a training-only span."""
    if bits.ndim != 2 or bits.shape[0] != 1 or chunk <= 0:
        raise ValueError("bits must be [1,T] and chunk must be positive")
    model.generated = False
    state = None
    law_rows, feature_rows, target_rows = [], [], []
    for block in bits.split(chunk, dim=1):
        _, state = model(block, state)
        law_rows.append(torch.stack([model.last_laws[k] for k in EXPERTS], -2).cpu())
        tf = find_transport_features(model)
        if tf is None:
            tf = torch.zeros((*block.shape, 3, 3), dtype=torch.float32)
        feature_rows.append(tf.cpu())
        target_rows.append(block.cpu())
    return torch.cat(law_rows, 1), torch.cat(feature_rows, 1), torch.cat(target_rows, 1)


def fit_stateful(rows, steps: int = 1200, lr: float = 0.0007,
                 seed: int = 37701, unroll: int = 128, warmup: int = 512):
    """Train recurrent fusion on causal training-only rows with truncated BPTT.

    Each sampled segment is preceded by a no-gradient warmup through the same
    causal inputs. No validation or test targets are accepted by this API.
    """
    laws, tf, targets = rows
    if laws.shape[:2] != targets.shape or tf.shape[:2] != targets.shape:
        raise ValueError("calibration row shapes do not agree")
    if laws.shape[0] != 1 or laws.shape[1] < unroll + 1:
        raise ValueError("need one contiguous sequence longer than unroll")
    if steps <= 0 or unroll <= 0 or warmup < 0:
        raise ValueError("invalid optimization schedule")
    torch.manual_seed(seed)
    model = PredictiveStateFusion().train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = laws.shape[1]
    generator = torch.Generator().manual_seed(seed + 1)
    for _ in range(steps):
        start = int(torch.randint(0, total - unroll, (1,), generator=generator))
        warm_start = max(0, start - warmup)
        state = None
        if start > warm_start:
            with torch.no_grad():
                _, state = model(laws[:, warm_start:start],
                                 tf[:, warm_start:start], state)
        pred, _, _ = model(laws[:, start:start + unroll],
                           tf[:, start:start + unroll], state,
                           return_weights=True)
        target = targets[:, start:start + unroll].long()
        loss = F.nll_loss(pred.reshape(-1, 2), target.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                       error_if_nonfinite=True)
        opt.step()
    model.eval().requires_grad_(False)
    return model


def operator_check():
    torch.manual_seed(37701)
    b, t = 2, 389
    laws = torch.randn(b, t, N_EXPERTS, 2).log_softmax(-1)
    tf = torch.zeros(b, t, 3, 3)
    tf[..., 1] = 0.2
    model = PredictiveStateFusion()
    whole, sw, weights = model(laws, tf, return_weights=True)
    left, sl = model(laws[:, :137], tf[:, :137])
    right, sr = model(laws[:, 137:], tf[:, 137:], sl)
    assert torch.equal(whole, torch.cat((left, right), 1))
    assert torch.equal(sw, sr)
    assert torch.isfinite(whole).all() and torch.isfinite(weights).all()
    assert torch.allclose(whole.exp().sum(-1), torch.ones(b, t), atol=2e-6)
    assert torch.allclose(weights.sum(-1), torch.ones(b, t), atol=2e-6)
    assert (weights >= model.weight_floor - 1e-7).all()
    changed = laws.clone()
    changed[:, 200:] = changed[:, 200:].flip(-1)
    altered, _ = model(changed, tf)
    assert torch.equal(whole[:, :200], altered[:, :200])
    # All six specialists participate; residual path is initially neutral.
    for i in range(N_EXPERTS):
        probe = laws.clone()
        probe[..., i, :] = probe[..., i, :].flip(-1)
        assert not torch.allclose(model(probe, tf)[0], whole)
    # Exercise the actual wrapper contract with a deterministic six-law core.
    class ProbeIntegrated(nn.Module):
        def __init__(self):
            super().__init__()
            self.last_transport_features = None
    class ProbeRobust(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = ProbeIntegrated()
            self.names = EXPERTS
            self.last_laws = {}
            self.last_router = {"probe": True}
            self.generated = False
            self.mode = "robust367"
        def forward(self, x, state=None):
            q = x.float() * 0.8 - 0.4
            laws = []
            for scale in (1.0, -0.7, 0.4, 0.2, -0.3, 0.6):
                odds = q * scale
                laws.append(torch.stack((-odds, odds), -1).log_softmax(-1))
            self.last_laws = dict(zip(EXPERTS, laws))
            self.base.last_transport_features = torch.zeros(
                (*x.shape, 3, 3), dtype=torch.float32, device=x.device)
            return self.last_laws["robust367"], 0 if state is None else state + 1
    core = ProbeRobust()
    wrapped = StatefulSymbioticPredictor(core, PredictiveStateFusion())
    probe_bits = torch.randint(0, 2, (1, 257))
    whole, whole_state = wrapped(probe_bits)
    left, left_state = wrapped(probe_bits[:, :113])
    right, right_state = wrapped(probe_bits[:, 113:], left_state)
    assert torch.allclose(whole, torch.cat((left, right), 1), atol=0, rtol=0)
    assert torch.equal(whole_state[1], right_state[1])
    assert set(EXPERTS).issubset(wrapped.last_laws)
    assert wrapped.last_laws["symbiotic377"].shape == (1, 144, 2)
    wrapped.mode = "symbiotic371"
    raw_law, _ = wrapped(probe_bits, None)
    assert torch.equal(raw_law, core.last_laws["symbiotic371"])
    trainable = PredictiveStateFusion().train()
    pred, _, _ = trainable(laws[:, :64], tf[:, :64], return_weights=True)
    loss = F.nll_loss(pred.reshape(-1, 2), torch.randint(0, 2, (b * 64,)))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in trainable.parameters())
    print("SYMBIOTIC377_STATEFUL_PREFLIGHT_PASS", flush=True)


if __name__ == "__main__":
    operator_check()
