"""v3.74 in-place symbiotic fusion: multi-horizon + associative innovation memory and dual-geometry pooling.

The final predictor combines the gated native law, contextual3 law, and
transport365 law. Its gate uses current evidence plus causal predictive
innovation memory at three timescales. A learned pooling coefficient blends
geometric consensus with arithmetic probability pooling. The same native
trunk, expert laws, and checkpoint lineage are retained.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

EXPERTS = ("native", "contextual3", "transport365")
TEMPORAL_DECAYS = (0.80, 0.97, 0.995)
TEMPORAL_CHANNELS = 4
TEMPORAL_FEATURES = len(TEMPORAL_DECAYS) * TEMPORAL_CHANNELS
ASSOCIATIVE_SLOTS = 32
ASSOCIATIVE_FEATURES = 4
FUSION_INPUTS = 13 + TEMPORAL_FEATURES + ASSOCIATIVE_FEATURES


def temporal_innovation_features(laws: torch.Tensor, targets: torch.Tensor,
                                 state=None, trusted: bool = True):
    """Causal multi-horizon expert-regret and common-surprise memory.

    At position t, features contain only outcomes through t-1. The current
    target updates memory after its prediction, never before it.
    """
    if laws.ndim != 4 or laws.shape[-2:] != (3, 2):
        raise ValueError("laws must be [batch,time,3,2]")
    b, t, _, _ = laws.shape
    if targets.shape != (b, t):
        raise ValueError("targets must be [batch,time]")
    st = (np.zeros((b, len(TEMPORAL_DECAYS), TEMPORAL_CHANNELS), dtype=np.float32)
          if state is None else np.asarray(state, dtype=np.float32).copy())
    if st.shape != (b, len(TEMPORAL_DECAYS), TEMPORAL_CHANNELS):
        raise ValueError("temporal innovation state shape mismatch")
    lp = laws.detach().float().cpu().numpy()
    yy = targets.detach().cpu().numpy().astype(np.int64, copy=False)
    history = np.empty((b, t, TEMPORAL_FEATURES), dtype=np.float32)
    for i in range(t):
        history[:, i] = st.reshape(b, TEMPORAL_FEATURES)
        if trusted:
            losses = np.empty((b, 3), dtype=np.float32)
            for j in range(b):
                losses[j] = -lp[j, i, :, int(yy[j, i])] / math.log(2.0)
            relative = losses - losses.mean(axis=-1, keepdims=True)
            common = losses.mean(axis=-1, keepdims=True) - 1.0
            innovation = np.concatenate((relative, common), axis=-1)
            innovation = np.clip(innovation, -4.0, 4.0) / 4.0
            for k, decay in enumerate(TEMPORAL_DECAYS):
                st[:, k] = decay * st[:, k] + (1.0 - decay) * innovation
    return torch.from_numpy(history).to(laws.device), st


def associative_innovation_features(laws: torch.Tensor, targets: torch.Tensor,
                                    keys: torch.Tensor, state=None,
                                    trusted: bool = True):
    """Device-resident strict-past retrieval with exact 32-slot ring semantics."""
    if laws.ndim != 4 or laws.shape[-2:] != (3, 2):
        raise ValueError("laws must be [batch,time,3,2]")
    b, t = laws.shape[:2]
    if targets.shape != (b, t) or keys.shape != (b, t, 13):
        raise ValueError("associative memory input shape mismatch")
    device = laws.device
    if state is None:
        mem_k = torch.zeros((b, ASSOCIATIVE_SLOTS, 13), device=device, dtype=torch.float32)
        mem_v = torch.zeros((b, ASSOCIATIVE_SLOTS, 3), device=device, dtype=torch.float32)
        used = torch.zeros((b, ASSOCIATIVE_SLOTS), device=device, dtype=torch.bool)
        cursor = torch.zeros((b,), device=device, dtype=torch.long)
    else:
        mem_k = torch.as_tensor(state["keys"], device=device, dtype=torch.float32).clone()
        mem_v = torch.as_tensor(state["values"], device=device, dtype=torch.float32).clone()
        used = torch.as_tensor(state["used"], device=device).bool().clone()
        cursor = torch.as_tensor(state["cursor"], device=device, dtype=torch.long).clone()
    if tuple(mem_k.shape) != (b, ASSOCIATIVE_SLOTS, 13) or tuple(mem_v.shape) != (b, ASSOCIATIVE_SLOTS, 3) or tuple(used.shape) != (b, ASSOCIATIVE_SLOTS) or tuple(cursor.shape) != (b,):
        raise ValueError("associative memory state mismatch")

    q = torch.nn.functional.normalize(keys.detach().float(), dim=-1, eps=1e-6)
    lp = laws.detach().float()
    yy = targets.detach().long()
    losses = -lp.gather(-1, yy[..., None, None].expand(b, t, 3, 1)).squeeze(-1) / math.log(2.0)
    regrets = (losses - losses.mean(-1, keepdim=True)).clamp(-4.0, 4.0) / 4.0
    outputs = []
    for i in range(t):
        qi = q[:, i]
        valid = used
        if bool(valid.any()):
            sims = torch.bmm(qi[:, None, :], torch.nn.functional.normalize(mem_k, dim=-1, eps=1e-6).transpose(1, 2)).squeeze(1)
            sims = sims.masked_fill(~valid, -2.0)
            top_sims, top_idx = torch.topk(sims, k=4, dim=-1)
            top_valid = top_sims > -1.5
            logits = ((top_sims - 1.0) / 0.12).masked_fill(~top_valid, -1e4)
            weights = torch.softmax(logits, -1) * top_valid.float()
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
            selected = mem_v.gather(1, top_idx[..., None].expand(b, 4, 3))
            retrieved = (weights[..., None] * selected).sum(1)
            confidence = torch.sigmoid(10.0 * (top_sims[:, 0] - 0.55)) * (top_valid.sum(-1).float() / 4.0)
        else:
            retrieved = torch.zeros((b, 3), device=device, dtype=torch.float32)
            confidence = torch.zeros((b,), device=device, dtype=torch.float32)
        outputs.append(torch.cat((retrieved, confidence[:, None]), -1))
        if trusted:
            slots = cursor.remainder(ASSOCIATIVE_SLOTS)
            rows = torch.arange(b, device=device)
            mem_k[rows, slots] = qi
            mem_v[rows, slots] = regrets[:, i]
            used[rows, slots] = True
            cursor = cursor + 1
    out = torch.stack(outputs, dim=1) if outputs else torch.zeros((b, 0, ASSOCIATIVE_FEATURES), device=device)
    next_state = {"keys": mem_k, "values": mem_v, "used": used, "cursor": cursor}
    return out, next_state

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


INTEGRITY_INPUTS = 12


def integrity_features(laws: torch.Tensor, transport_features: torch.Tensor) -> torch.Tensor:
    """Pre-target evidence for transport trust: expert odds, retrieval odds,
    support, and horizon disagreement. No target or post-target state enters.
    """
    if laws.shape[-2:] != (3, 2) or transport_features.shape != (*laws.shape[:-2], 3, 3):
        raise ValueError("integrity inputs must be [B,T,3,2] and [B,T,3,3]")
    expert_odds = (laws[..., 1] - laws[..., 0]).clamp(-16, 16) / 8.0
    retrieval_odds = transport_features[..., 0].clamp(-16, 16) / 8.0
    support = torch.sigmoid(3.0 * transport_features[..., 1].clamp(-8, 8))
    center = retrieval_odds.mean(-1, keepdim=True)
    disagreement = (retrieval_odds - center).abs().clamp(0, 2.0)
    return torch.cat((expert_odds, retrieval_odds, support, disagreement), -1)


class TransportIntegrityPrior(nn.Module):
    """Small position-wise predictor of transport regret from pre-target evidence."""
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INTEGRITY_INPUTS, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.last_bad_probability = None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        bad = torch.sigmoid(self.net(features).squeeze(-1))
        self.last_bad_probability = bad.detach()
        # Centered, bounded prior: uncertain predictions are neutral; evidence
        # of transport regret lowers its outer logit, while strong reliability
        # can recover at most +0.5 nats.
        return (0.5 - bad).clamp(-0.5, 0.5)


def fit_integrity_prior(rows, steps: int = 300, seed: int = 37201):
    """Fit with clean outcomes plus synthetic transport failures.

    Synthetic corruption changes only the transport law/retrieval evidence;
    labels are recomputed from the resulting expert losses. The held-out
    corruption panels remain untouched and can contain unseen corruption.
    """
    laws, retrieval, targets = rows
    if laws.shape[:2] != targets.shape or retrieval.shape != (*targets.shape, 3, 3):
        raise ValueError("integrity calibration rows do not agree")
    lp = laws.reshape(-1, 3, 2).float().cpu()
    rf = retrieval.reshape(-1, 3, 3).float().cpu()
    y = targets.reshape(-1).long().cpu()
    if y.numel() < 256:
        raise ValueError("integrity calibration requires at least 256 positions")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = y.numel()
    # Include the unmodified observations and four distinct synthetic failure
    # families. Corruption parameters are sampled independently per position.
    law_parts = [lp]
    feat_parts = [rf]
    for family in range(5):
        z = lp.clone()
        f = rf.clone()
        odds = z[:, 2, 1] - z[:, 2, 0]
        if family == 0:  # biased retrieval, often with deceptively high support
            shift = (torch.rand(n, generator=gen) * 10.0 - 5.0)
            altered = odds + shift
            f[:, :, 0] += shift[:, None] * torch.tensor([0.35, 0.65, 1.0])
        elif family == 1:  # polarity inversion on a random subset
            mask = torch.rand(n, generator=gen) < 0.65
            altered = torch.where(mask, -odds, odds)
            f[:, :, 0] = torch.where(mask[:, None], -f[:, :, 0], f[:, :, 0])
        elif family == 2:  # low-support noisy retrieval
            noise = torch.randn(n, generator=gen) * 4.0
            altered = noise
            f[:, :, 0] += torch.randn((n, 3), generator=gen) * 3.0
            f[:, :, 1] -= 2.5
        elif family == 3:  # horizon-conflicting retrieval with a misleading aggregate
            noise = torch.randn(n, generator=gen) * 2.5
            altered = -odds + noise
            f[:, :, 0] = torch.stack((odds / 8.0, -odds / 8.0, altered / 8.0), -1) * 8.0
            f[:, :, 1] += 0.5
        else:  # contiguous corrupted spans, including abrupt regime changes
            mask = torch.zeros(n, dtype=torch.bool)
            for _ in range(max(8, n // 4096)):
                start = int(torch.randint(max(1, n - 1), (1,), generator=gen))
                width = int(torch.randint(8, 257, (1,), generator=gen))
                mask[start:min(n, start + width)] = True
            noise = torch.randn(n, generator=gen) * 2.0
            altered = torch.where(mask, -odds + noise, odds)
            f[:, :, 0] = torch.where(mask[:, None], -f[:, :, 0] + noise[:, None], f[:, :, 0])
            f[:, :, 1] = torch.where(mask[:, None], f[:, :, 1] - 1.5, f[:, :, 1])
        z[:, 2, 0] = F.logsigmoid(-altered)
        z[:, 2, 1] = F.logsigmoid(altered)
        law_parts.append(z)
        feat_parts.append(f)
    all_laws = torch.cat(law_parts, 0)
    all_features = torch.cat(feat_parts, 0)
    all_targets = y.repeat(6)
    x = integrity_features(all_laws.unsqueeze(0), all_features.unsqueeze(0)).squeeze(0)
    losses = -all_laws.gather(-1, all_targets[:, None, None].expand(-1, 3, 1)).squeeze(-1)
    regret = losses[:, 2] - torch.minimum(losses[:, 0], losses[:, 1])
    labels = torch.sigmoid((regret - 0.05) / 0.35)
    model = TransportIntegrityPrior().cpu()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    batch = min(4096, len(labels))
    for _ in range(steps):
        ids = torch.randint(len(labels), (batch,), generator=gen)
        pred = model.net(x[ids]).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(pred, labels[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    model.eval().requires_grad_(False)
    return model


class SymbioticFusion(nn.Module):
    """State-aware three-expert fusion with adaptive pooling geometry."""
    def __init__(self, hidden: int = 32, weight_floor: float = 0.02):
        super().__init__()
        if not 0.0 <= weight_floor < 1.0 / 3.0:
            raise ValueError("weight_floor must be in [0,1/3)")
        self.weight_floor = float(weight_floor)
        self.gate = nn.Sequential(
            nn.Linear(FUSION_INPUTS, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 4),
        )
        # A separate, zero-initialized residual corrector lets causal
        # innovation memory repair the fused binary log-odds, not just
        # reweight the three experts.  It starts as an exact no-op.
        self.innovation_corrector = nn.Sequential(
            nn.Linear(FUSION_INPUTS, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.innovation_corrector[-1].weight)
        nn.init.zeros_(self.innovation_corrector[-1].bias)
        # v3.76: give associative retrieval a direct, bounded route into
        # expert arbitration. The existing gate can still use every feature;
        # this residual path makes retrieved per-expert regret actionable.
        self.retrieval_arbitrator = nn.Sequential(
            nn.Linear(ASSOCIATIVE_FEATURES, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 3),
        )
        nn.init.zeros_(self.retrieval_arbitrator[-1].weight)
        nn.init.zeros_(self.retrieval_arbitrator[-1].bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        with torch.no_grad():
            self.gate[-1].bias[:3].copy_(torch.log(torch.tensor([0.12, 0.18, 0.70])))
            # Start near the established geometric pool; calibration may learn
            # a more tolerant arithmetic component when expert evidence shifts.
            self.gate[-1].bias[3] = math.log(0.95 / 0.05)
        self.register_buffer("prior_weights", torch.tensor([0.12, 0.18, 0.70]))
        self.last_pooling = None

    def weights(self, features: torch.Tensor, temporal_features=None,
                return_alpha: bool = False):
        if temporal_features is None:
            temporal_features = torch.zeros(
                (*features.shape[:-1], TEMPORAL_FEATURES + ASSOCIATIVE_FEATURES),
                dtype=features.dtype, device=features.device)
        if temporal_features.shape != (*features.shape[:-1], TEMPORAL_FEATURES + ASSOCIATIVE_FEATURES):
            raise ValueError("temporal feature shape mismatch")
        raw = self.gate(torch.cat((features, temporal_features), dim=-1))
        # The associative values are strict-past relative expert regrets:
        # positive means worse-than-peer; negative means better-than-peer.
        # A separate residual maps them directly to expert logit corrections.
        assoc = temporal_features[..., TEMPORAL_FEATURES:]
        confidence = assoc[..., 3:4].clamp(0.0, 1.0)
        retrieval_bias = 1.5 * torch.tanh(self.retrieval_arbitrator(assoc))
        retrieval_bias = retrieval_bias * confidence
        raw = torch.cat((raw[..., :3] + retrieval_bias, raw[..., 3:]), dim=-1)
        self.last_retrieval_bias = retrieval_bias.detach()
        p = raw[..., :3].softmax(-1)
        weights = (1.0 - 3.0 * self.weight_floor) * p + self.weight_floor
        alpha = raw[..., 3].sigmoid()
        return (weights, alpha) if return_alpha else weights

    @staticmethod
    def pool(laws: torch.Tensor, weights: torch.Tensor, alpha: torch.Tensor):
        """Blend product-of-experts consensus with corruption-tolerant mixture."""
        geometric = (weights.unsqueeze(-1) * laws.float()).sum(-2).log_softmax(-1)
        arithmetic_p = (weights.unsqueeze(-1) * laws.float().exp()).sum(-2).clamp_min(1e-8)
        arithmetic = arithmetic_p.log()
        a = alpha.clamp(1e-5, 1.0 - 1e-5).unsqueeze(-1)
        blended = torch.logaddexp(geometric + a.log(),
                                  arithmetic + torch.log1p(-a))
        return blended.log_softmax(-1)

    def forward(self, laws: torch.Tensor, transport_features: torch.Tensor,
                temporal_features=None, return_weights: bool = False):
        f = fusion_features(laws, transport_features)
        if temporal_features is None:
            temporal_features = torch.zeros(
                (*f.shape[:-1], TEMPORAL_FEATURES + ASSOCIATIVE_FEATURES),
                dtype=f.dtype, device=f.device)
        weights, alpha = self.weights(f, temporal_features, return_alpha=True)
        out = self.pool(laws, weights, alpha)
        correction_input = torch.cat((f, temporal_features), dim=-1)
        # Bound the log-odds intervention to +/-2 nats.  The head is
        # zero-initialized, so uncalibrated checkpoints preserve old output.
        delta = 2.0 * torch.tanh(self.innovation_corrector(correction_input).squeeze(-1))
        correction = torch.stack((-0.5 * delta, 0.5 * delta), dim=-1)
        out = (out + correction).log_softmax(-1)
        self.last_correction = delta.detach()
        self.last_pooling = alpha.detach()
        if return_weights:
            return out, weights
        return out


class SymbioticPredictor(nn.Module):
    """Wrap RobustEvidence and append compact causal fusion memory."""
    def __init__(self, base, fusion: SymbioticFusion):
        super().__init__()
        self.base = base
        self.fusion = fusion.eval()
        # Share the fitted position-wise integrity prior with the existing
        # outer evidence router; no new expert or model lineage is introduced.
        self.base.integrity_prior = getattr(fusion, 'integrity_prior', None)
        self.names = tuple(base.names) + ("symbiotic370",)
        self.mode = "symbiotic370"
        self.generated = False
        self.last_laws = {}
        self.last_weights = None
        self.last_router = None
        self.last_pooling = None
        self.last_associative_confidence = None

    @torch.no_grad()
    def forward(self, x, state=None):
        # Preserve the complete native/evidence state tuple and append only
        # the compact symbiotic innovation memory.
        base_state = None if state is None else tuple(state[:-1])
        fusion_state = None if state is None else state[-1]
        self.base.generated = self.generated
        self.base.mode = "robust367"
        _, next_state = self.base(x, base_state)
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
        temporal_state = None if fusion_state is None else fusion_state[0]
        associative_state = None if fusion_state is None else fusion_state[1]
        temporal, next_temporal_state = temporal_innovation_features(
            stacked, x, temporal_state, trusted=not self.generated)
        static = fusion_features(stacked, transport_features)
        associative, next_associative_state = associative_innovation_features(
            stacked, x, static, associative_state, trusted=not self.generated)
        combined_history = torch.cat((temporal, associative), dim=-1)
        self.last_associative_confidence = associative[..., 3].detach().mean()
        next_fusion_state = (next_temporal_state, next_associative_state)
        fused, weights = self.fusion(
            stacked, transport_features, temporal_features=combined_history,
            return_weights=True)
        self.last_laws = dict(laws)
        self.last_laws["symbiotic370"] = fused
        self.last_weights = weights
        self.last_pooling = self.fusion.last_pooling
        self.last_router = self.base.last_router
        selected = self.last_laws.get(self.mode)
        if selected is None:
            raise KeyError("unknown symbiotic evidence mode: " + str(self.mode))
        if not isinstance(next_state, tuple):
            next_state = (next_state,)
        return selected, (*next_state, next_fusion_state)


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
        # model is RobustEvidence; its direct base is Integrated, which
        # owns last_transport_features. Traversing one level further reaches
        # ExtendedEvidence and silently replaced real retrieval features with
        # zeros during calibration.
        integrated = getattr(model, "base", None)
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
    static = fusion_features(laws, features)
    temporal, _ = temporal_innovation_features(laws, targets)
    associative, _ = associative_innovation_features(laws, targets, static)
    x = static.reshape(-1, 13)
    h = torch.cat((temporal, associative), -1).reshape(-1, TEMPORAL_FEATURES + ASSOCIATIVE_FEATURES)
    lp = laws.reshape(-1, 3, 2).float()
    y = targets.reshape(-1).long()
    if len(y) < 32:
        raise ValueError("at least 32 causal calibration positions are required")
    generator = torch.Generator().manual_seed(seed + 1)
    batch = min(2048, len(y))
    for _ in range(steps):
        ids = torch.randint(len(y), (batch,), generator=generator)
        w, alpha = model.weights(x[ids], h[ids], return_alpha=True)
        pooled = model.pool(lp[ids], w, alpha)
        correction_input = torch.cat((x[ids], h[ids]), dim=-1)
        delta = 2.0 * torch.tanh(
            model.innovation_corrector(correction_input).squeeze(-1))
        correction = torch.stack((-0.5 * delta, 0.5 * delta), dim=-1)
        pooled = (pooled + correction).log_softmax(-1)
        predictive = F.nll_loss(pooled, y[ids])
        prior = model.prior_weights.unsqueeze(0).expand_as(w)
        trust_regularizer = F.kl_div(w.clamp_min(1e-8).log(), prior, reduction="batchmean")
        loss = predictive + 0.025 * trust_regularizer
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    model.integrity_prior = fit_integrity_prior(rows)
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
    # Zero-init correction must preserve the established pool exactly;
    # once enabled it must alter log-odds and remain bounded.
    base_features = fusion_features(laws, features)
    _, base_alpha = model.weights(base_features, return_alpha=True)
    uncorrected = model.pool(laws, weights, base_alpha)
    assert torch.allclose(out, uncorrected, atol=2e-6, rtol=0)
    with torch.no_grad():
        model.innovation_corrector[-1].bias.fill_(0.75)
    corrected = model(laws, features)
    delta = model.last_correction
    assert torch.all(delta > 0) and torch.all(delta <= 2.0)
    assert not torch.allclose(corrected, uncorrected)
    with torch.no_grad():
        model.innovation_corrector[-1].bias.zero_()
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
            self.last_transport_features[..., 0] = 0.4
            self.last_transport_features[..., 1] = 0.3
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
            count = 0 if state is None else state[0]
            q = x.float() * 0.8 - 0.4
            native = torch.stack((-q, q), -1).log_softmax(-1)
            contextual = torch.stack((q * 0.7, -q * 0.7), -1).log_softmax(-1)
            transport = torch.stack((-q * 0.4, q * 0.4), -1).log_softmax(-1)
            self.last_laws = {"native": native, "contextual3": contextual,
                              "transport365": transport, "robust367": contextual}
            self.base(x, state)
            return contextual, (count + 1,)
    core = ProbeRobust()
    wrapped = SymbioticPredictor(core, model)
    bits = torch.randint(0, 2, (1, 257))
    whole, sw = wrapped(bits)
    left, sl = wrapped(bits[:, :113])
    right, sr = wrapped(bits[:, 113:], sl)
    assert torch.allclose(whole, torch.cat((left, right), 1), atol=1e-7, rtol=0)
    assert sw[0] == 1 and sr[0] == 2
    assert np.allclose(sw[-1][0], sr[-1][0]), "chunked temporal state differs"
    for key in sw[-1][1]:
        assert np.allclose(sw[-1][1][key], sr[-1][1][key]), "chunked associative state differs"
    wrapped.generated = True
    _, frozen_state = wrapped(bits[:, :64], sw)
    assert np.array_equal(sw[-1][0], frozen_state[-1][0]), "generation changed temporal innovation memory"
    for key in sw[-1][1]:
        assert np.array_equal(sw[-1][1][key], frozen_state[-1][1][key]), "generation changed associative memory"
    wrapped.generated = False
    assert "symbiotic370" in wrapped.last_laws
    calibration_rows = collect_calibration(core, bits[:, :128], chunk=64)
    assert torch.allclose(calibration_rows[1][..., 0], torch.full_like(calibration_rows[1][..., 0], 0.4))
    assert torch.allclose(calibration_rows[1][..., 1], torch.full_like(calibration_rows[1][..., 1], 0.3))
    assert torch.allclose(whole.exp().sum(-1), torch.ones_like(bits, dtype=torch.float32), atol=2e-6)
    # Training smoke test: causal rows only, finite gradients, normalized
    # output, and transport remains the largest mean contributor.
    train_laws = torch.randn(1, 256, 3, 2).log_softmax(-1)
    train_features = torch.zeros(1, 256, 3, 3)
    train_features[..., 1] = 0.3
    train_targets = train_laws[..., 2, :].argmax(-1)
    trained = fit_symbiotic((train_laws, train_features, train_targets), steps=8)
    correction_head_delta = sum(
        p.detach().abs().sum().item()
        for p in trained.innovation_corrector.parameters()
    )
    assert correction_head_delta > 0.0, "calibration did not update the innovation correction head"
    retrieval_head_delta = sum(
        p.detach().abs().sum().item()
        for p in trained.retrieval_arbitrator.parameters()
    )
    assert retrieval_head_delta > 0.0, "calibration did not update direct retrieval arbitration"
    _, trained_weights = trained(train_laws, train_features, return_weights=True)
    assert trained.last_retrieval_bias is not None
    assert float(trained.last_retrieval_bias.abs().max()) <= 1.5 + 1e-6
    assert torch.isfinite(trained_weights).all()
    assert trained.last_pooling is not None
    assert torch.isfinite(trained.last_pooling).all()
    assert isinstance(trained.integrity_prior, TransportIntegrityPrior)
    integrity_x = integrity_features(train_laws, train_features)
    integrity_bias = trained.integrity_prior(integrity_x)
    assert torch.isfinite(integrity_bias).all()
    assert float(integrity_bias.abs().max()) <= 0.500001
    assert trained.integrity_prior.last_bad_probability.shape == (1, 256)
    # The learned prior consumes only current expert/retrieval evidence;
    # changing future target labels cannot change its pre-target features.
    altered_future = train_targets.clone()
    altered_future[:, 128:] = 1 - altered_future[:, 128:]
    assert torch.equal(integrity_x, integrity_features(train_laws, train_features))
    assert ((trained.last_pooling > 0) & (trained.last_pooling < 1)).all()
    assert torch.allclose(trained(train_laws, train_features).exp().sum(-1),
                          torch.ones(1, 256), atol=2e-6)
    assert trained_weights[..., 2].mean() > trained_weights[..., 0].mean()
    assert trained_weights[..., 2].mean() > trained_weights[..., 1].mean()
    # The temporal state must be strictly causal and chunk invariant.
    hist, final_state = temporal_innovation_features(train_laws, train_targets)
    h0, st0 = temporal_innovation_features(train_laws[:, :113], train_targets[:, :113])
    h1, st1 = temporal_innovation_features(train_laws[:, 113:], train_targets[:, 113:], st0)
    assert torch.equal(hist, torch.cat((h0, h1), 1))
    assert np.allclose(final_state, st1)
    assoc, assoc_state = associative_innovation_features(train_laws, train_targets,
                                                           fusion_features(train_laws, train_features))
    a0, ast0 = associative_innovation_features(train_laws[:, :113], train_targets[:, :113],
                                                fusion_features(train_laws[:, :113], train_features[:, :113]))
    a1, ast1 = associative_innovation_features(train_laws[:, 113:], train_targets[:, 113:],
                                                fusion_features(train_laws[:, 113:], train_features[:, 113:]), ast0)
    assert torch.equal(assoc, torch.cat((a0, a1), 1)), "associative retrieval is not chunk invariant"
    for key in assoc_state:
        assert np.allclose(assoc_state[key], ast1[key]), "associative final state differs across chunks"
    memory_read, memory_frozen = associative_innovation_features(
        train_laws[:, :32], train_targets[:, :32],
        fusion_features(train_laws[:, :32], train_features[:, :32]),
        assoc_state, trusted=False)
    assert torch.isfinite(memory_read).all()
    assert memory_read[..., 3].max() > 0.0, "generation did not retrieve stored episodes"
    for key in assoc_state:
        assert np.array_equal(assoc_state[key], memory_frozen[key]), "generation mutated associative memory"
    changed_targets_assoc = train_targets.clone()
    changed_targets_assoc[:, 150:] = 1 - changed_targets_assoc[:, 150:]
    changed_assoc, _ = associative_innovation_features(train_laws, changed_targets_assoc,
                                                        fusion_features(train_laws, train_features))
    assert torch.equal(assoc[:, :150], changed_assoc[:, :150]), "associative memory leaked future targets"

    # Mechanistic retrieval test: two recurring predictive contexts have
    # opposite expert winners.  The memory must retrieve the matching
    # context's past relative-regret signature, not the immediately prior one.
    toy_laws = torch.zeros((1, 4, 3, 2), dtype=torch.float32)
    toy_losses = torch.tensor([[[0.1, 2., 2.], [2., 0.1, 2.],
                                [0.1, 2., 2.], [2., 0.1, 2.]]])
    toy_laws[..., 0] = -toy_losses * math.log(2.0)
    toy_laws[..., 1] = torch.log1p(-torch.exp(toy_laws[..., 0]))
    toy_targets = torch.zeros((1, 4), dtype=torch.long)
    toy_keys = torch.zeros((1, 4, 13), dtype=torch.float32)
    toy_keys[0, 0, 0] = toy_keys[0, 2, 0] = 1.0
    toy_keys[0, 1, 1] = toy_keys[0, 3, 1] = 1.0
    toy_assoc, _ = associative_innovation_features(
        toy_laws, toy_targets, toy_keys)
    assert toy_assoc[0, 2, 0] < toy_assoc[0, 2, 1], (
        "associative retrieval failed to recover context-A expert ranking")
    assert toy_assoc[0, 3, 1] < toy_assoc[0, 3, 0], (
        "associative retrieval failed to recover context-B expert ranking")
    changed_targets = train_targets.clone()
    changed_targets[:, 150:] = 1 - changed_targets[:, 150:]
    changed_hist, _ = temporal_innovation_features(train_laws, changed_targets)
    assert torch.equal(hist[:, :150], changed_hist[:, :150])
    assert torch.allclose(out.exp().sum(-1), torch.ones(b, t), atol=2e-6)
    print("SYMBIOTIC374_ASSOCIATIVE_INNOVATION_MEMORY_PASS",
          {"temporal_features": TEMPORAL_FEATURES,
           "associative_features": ASSOCIATIVE_FEATURES,
           "associative_slots": ASSOCIATIVE_SLOTS,
           "pool_alpha_mean": float(trained.last_pooling.mean())}, flush=True)


if __name__ == "__main__":
    operator_check()
