"""v3.70 transport-primary three-way symbiotic fusion.

The final predictor combines the gated native law, contextual3 law, and
transport365 law in a context-dependent logarithmic opinion pool. Fusion
weights are trained only on a reserved training calibration split. Inputs
are prediction-time laws and retrieval features; targets are used only by
the offline calibration loss.
"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

EXPERTS = ("native", "contextual3", "transport365")


def fusion_features(laws: torch.Tensor, transport_features: torch.Tensor) -> torch.Tensor:
    """Build per-position features from [B,T,3,2] laws and [B,T,3,3] retrieval."""
    if laws.ndim != 4 or laws.shape[-2:] != (3, 2):
        raise ValueError("laws must be [batch,time,3,2] in native/contextual3/transport365 order")
    if transport_features.shape != (*laws.shape[:2], 3, 3):
        raise ValueError("transport_features must be [batch,time,3,3]")
    p = laws.detach().float().exp().clamp_min(1e-8)
    odds = (laws[..., 1] - laws[..., 0]).clamp(-16, 16) / 8.0
    entropy = (-(p * laws.detach().float()).sum(-1)).clamp_min(0.0) / math.log(2.0)
    disagreement = torch.stack((
        (odds[..., 0] - odds[..., 1]).abs(),
        (odds[..., 0] - odds[..., 2]).abs(),
        (odds[..., 1] - odds[..., 2]).abs(),
    ), -1).clamp(0, 16) / 8.0
    tf = transport_features.detach().float()
    support = torch.sigmoid(3.0 * tf[..., 1].clamp(-8, 8))
    retrieval_odds = tf[..., 0].clamp(-16, 16)
    retrieval_agreement = torch.exp(
        -(retrieval_odds - retrieval_odds.mean(-1, keepdim=True)).abs().mean(-1) / 4.0
    )
    return torch.cat((odds, entropy, disagreement, support,
                      retrieval_agreement.unsqueeze(-1)), -1)


class SymbioticFusion(nn.Module):
    """Small learned gate + logarithmic opinion pool over three predictive laws."""
    def __init__(self, hidden: int = 32, weight_floor: float = 0.02):
        super().__init__()
        if not 0.0 <= weight_floor < 1.0 / 3.0:
            raise ValueError("weight_floor must be in [0,1/3)")
        self.weight_floor = float(weight_floor)
        self.gate = nn.Sequential(
            nn.Linear(13, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 3),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        # Transport365 is primary because it led clean BPB. Native and
        # contextual3 remain active corrective partners.
        with torch.no_grad():
            self.gate[-1].bias.copy_(torch.log(torch.tensor([0.12, 0.18, 0.70])))
        self.register_buffer("prior_weights", torch.tensor([0.12, 0.18, 0.70]))

    def weights(self, features: torch.Tensor) -> torch.Tensor:
        raw = self.gate(features)
        p = raw.softmax(-1)
        return (1.0 - 3.0 * self.weight_floor) * p + self.weight_floor

    def forward(self, laws: torch.Tensor, transport_features: torch.Tensor,
                return_weights: bool = False):
        f = fusion_features(laws, transport_features)
        weights = self.weights(f)
        # Genuine logarithmic opinion pool: every source contributes to
        # the same binary predictive distribution before normalization.
        pooled = (weights.unsqueeze(-1) * laws.float()).sum(-2)
        out = pooled.log_softmax(-1)
        if return_weights:
            return out, weights
        return out


class SymbioticPredictor(nn.Module):
    """Wrap RobustEvidence without changing its causal state contract."""
    def __init__(self, base, fusion: SymbioticFusion):
        super().__init__()
        self.base = base
        self.fusion = fusion.eval()
        self.names = tuple(base.names) + ("symbiotic370",)
        self.mode = "symbiotic370"
        self.generated = False
        self.last_laws = {}
        self.last_weights = None
        self.last_router = None

    @torch.no_grad()
    def forward(self, x, state=None):
        self.base.generated = self.generated
        self.base.mode = "robust367"
        _, next_state = self.base(x, state)
        laws = self.base.last_laws
        required = ("native", "contextual3", "transport365")
        missing = [name for name in required if name not in laws]
        if missing:
            raise RuntimeError("three-way fusion missing laws: " + ",".join(missing))
        stacked = torch.stack([laws[k] for k in required], dim=-2)
        integrated = getattr(self.base, "base", None)
        transport_features = getattr(integrated, "last_transport_features", None)
        if transport_features is None:
            transport_features = torch.zeros((*x.shape, 3, 3), dtype=torch.float32)
        transport_features = transport_features.to(stacked.device)
        fused, weights = self.fusion(stacked, transport_features, return_weights=True)
        self.last_laws = dict(laws)
        self.last_laws["symbiotic370"] = fused
        self.last_weights = weights
        self.last_router = self.base.last_router
        selected = self.last_laws.get(self.mode)
        if selected is None:
            raise KeyError("unknown symbiotic evidence mode: " + str(self.mode))
        return selected, next_state


@torch.no_grad()
def collect_calibration(model, bits: torch.Tensor, chunk: int):
    """Causal prequential collection; each target is observed only after its law."""
    if bits.ndim != 2 or bits.shape[0] != 1 or chunk <= 0:
        raise ValueError("bits must be [1,T] and chunk must be positive")
    model.generated = False
    model.mode = "robust367"
    state = None
    laws_rows, feature_rows, target_rows = [], [], []
    for block in bits.split(chunk, dim=1):
        _, state = model(block, state)
        required = ("native", "contextual3", "transport365")
        laws_rows.append(torch.stack([model.last_laws[k] for k in required], -2).cpu())
        integrated = getattr(model.base, "base", None)
        tf = getattr(integrated, "last_transport_features", None)
        if tf is None:
            tf = torch.zeros((*block.shape, 3, 3), dtype=torch.float32)
        feature_rows.append(tf.cpu())
        target_rows.append(block.cpu())
    return (torch.cat(laws_rows, 1), torch.cat(feature_rows, 1),
            torch.cat(target_rows, 1))


def fit_symbiotic(rows, steps: int = 400, lr: float = 0.001, seed: int = 37001):
    """Fit the fusion gate on training-only causal predictions."""
    laws, features, targets = rows
    if laws.shape[:2] != targets.shape or features.shape[:2] != targets.shape:
        raise ValueError("calibration row shapes do not agree")
    torch.manual_seed(seed)
    model = SymbioticFusion().cpu()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    x = fusion_features(laws, features).reshape(-1, 13)
    lp = laws.reshape(-1, 3, 2).float()
    y = targets.reshape(-1).long()
    if len(y) < 32:
        raise ValueError("at least 32 causal calibration positions are required")
    generator = torch.Generator().manual_seed(seed + 1)
    batch = min(2048, len(y))
    for _ in range(steps):
        ids = torch.randint(len(y), (batch,), generator=generator)
        w = model.weights(x[ids])
        pooled = (w.unsqueeze(-1) * lp[ids]).sum(-2).log_softmax(-1)
        predictive = F.nll_loss(pooled, y[ids])
        prior = model.prior_weights.unsqueeze(0).expand_as(w)
        trust_regularizer = F.kl_div(w.clamp_min(1e-8).log(), prior, reduction="batchmean")
        loss = predictive + 0.025 * trust_regularizer
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    model.eval().requires_grad_(False)
    return model


def operator_check():
    torch.manual_seed(36901)
    b, t = 2, 257
    laws = torch.randn(b, t, 3, 2).log_softmax(-1)
    features = torch.zeros(b, t, 3, 3)
    features[..., 1] = 0.2
    model = SymbioticFusion()
    out, weights = model(laws, features, return_weights=True)
    assert out.shape == (b, t, 2)
    assert torch.isfinite(out).all() and torch.isfinite(weights).all()
    assert torch.allclose(out.exp().sum(-1), torch.ones(b, t), atol=2e-6)
    assert torch.allclose(weights.sum(-1), torch.ones(b, t), atol=2e-6)
    assert (weights >= model.weight_floor - 1e-7).all()
    # Every expert must have a nonzero contribution and change the output.
    baseline = out.clone()
    for i in range(3):
        changed = laws.clone()
        changed[..., i, :] = changed[..., i, :].flip(-1)
        assert not torch.allclose(model(changed, features), baseline)
    # Wrapper contract: preserve the underlying causal state and expose the
    # fused law alongside all original expert laws.
    class ProbeCore(nn.Module):
        def __init__(self):
            super().__init__()
            self.last_transport_features = None
        def forward(self, x, state=None):
            self.last_transport_features = torch.zeros((*x.shape, 3, 3))
    class ProbeRobust(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = ProbeCore()
            self.names = ("native", "contextual3", "transport365", "robust367")
            self.last_laws = {}
            self.last_router = {"probe": True}
            self.generated = False
            self.mode = "robust367"
        def forward(self, x, state=None):
            count = 0 if state is None else state
            q = x.float() * 0.8 - 0.4
            native = torch.stack((-q, q), -1).log_softmax(-1)
            contextual = torch.stack((q * 0.7, -q * 0.7), -1).log_softmax(-1)
            transport = torch.stack((-q * 0.4, q * 0.4), -1).log_softmax(-1)
            self.last_laws = {"native": native, "contextual3": contextual,
                              "transport365": transport, "robust367": contextual}
            self.base(x, state)
            return contextual, count + 1
    core = ProbeRobust()
    wrapped = SymbioticPredictor(core, model)
    bits = torch.randint(0, 2, (1, 257))
    whole, sw = wrapped(bits)
    left, sl = wrapped(bits[:, :113])
    right, sr = wrapped(bits[:, 113:], sl)
    assert torch.allclose(whole, torch.cat((left, right), 1), atol=1e-7, rtol=0)
    assert sw == 1 and sr == 2
    assert "symbiotic370" in wrapped.last_laws
    assert torch.allclose(whole.exp().sum(-1), torch.ones_like(bits, dtype=torch.float32), atol=2e-6)
    # Training smoke test: causal rows only, finite gradients, normalized
    # output, and transport remains the largest mean contributor.
    train_laws = torch.randn(1, 256, 3, 2).log_softmax(-1)
    train_features = torch.zeros(1, 256, 3, 3)
    train_features[..., 1] = 0.3
    train_targets = train_laws[..., 2, :].argmax(-1)
    trained = fit_symbiotic((train_laws, train_features, train_targets), steps=8)
    _, trained_weights = trained(train_laws, train_features, return_weights=True)
    assert torch.isfinite(trained_weights).all()
    assert torch.allclose(trained(train_laws, train_features).exp().sum(-1),
                          torch.ones(1, 256), atol=2e-6)
    assert trained_weights[..., 2].mean() > trained_weights[..., 0].mean()
    assert trained_weights[..., 2].mean() > trained_weights[..., 1].mean()
    print("SYMBIOTIC370_TRANSPORT_PRIMARY_FUSION_PASS", flush=True)


if __name__ == "__main__":
    operator_check()
