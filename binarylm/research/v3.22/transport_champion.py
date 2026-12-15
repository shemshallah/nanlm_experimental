"""Champion-anchored Transport-JEPA arbitration.

The historical Transport365 Integrated law is the immutable probability anchor.
Causal repaired transport and optional JEPA transition evidence enter only
through a zero-initialized bounded residual. The incumbent Fusion is untouched.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .transport365 import BASE
except ImportError:
    from transport365 import BASE


def _odds(logp):
    if logp.shape[-1] != 2:
        raise ValueError("binary log laws must end in two classes")
    return (logp[..., 1] - logp[..., 0]).float().clamp(-24.0, 24.0)


def _retrieval_features(value, batch, steps, name):
    if value.shape != (batch, steps, 3, 3):
        raise ValueError(f"{name} must have shape [B,T,3,3]")
    value = value.detach().float()
    odds = value[..., 0].clamp(-20.0, 20.0) / 8.0
    support = value[..., 1].clamp(-12.0, 12.0)
    mass = value[..., 2].clamp(-12.0, 12.0) / 8.0
    return torch.stack((odds, support, mass), -1).flatten(-2), odds


class ChampionAnchoredResidual(nn.Module):
    """Parallel evidence specialists gated around the exact incumbent law.

    Native-expert, repaired-transport, JEPA-transition, and cross-evidence
    heads are independent specialists. A learned softmax arbitrator combines
    them, then a bounded residual changes only the champion's log odds.
    Every specialist starts at exact zero, so the entire system is an exact
    identity at initialization.
    """
    def __init__(self, *, base_experts=len(BASE), jepa_dim=64, hidden=128, max_delta=2.5):
        super().__init__()
        if base_experts < 1 or jepa_dim < 0 or hidden < 8 or max_delta <= 0:
            raise ValueError("invalid champion residual dimensions")
        self.base_experts = int(base_experts)
        self.jepa_dim = int(jepa_dim)
        self.max_delta = float(max_delta)
        self.feature_dim = 1 + self.base_experts + 9 + 9 + 3 + self.jepa_dim + 1
        self.num_experts = 4 if self.jepa_dim else 3

        def head(width):
            module = nn.Sequential(
                nn.Linear(width, hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.SiLU(),
                nn.Linear(hidden, 1),
            )
            nn.init.zeros_(module[-1].weight)
            nn.init.zeros_(module[-1].bias)
            return module

        self.native_head = head(1 + self.base_experts)
        self.transport_head = head(1 + 9 + 9 + 3)
        self.jepa_head = head(1 + self.jepa_dim + 1) if self.jepa_dim else None
        self.cross_head = head(self.feature_dim)
        self.gate_net = nn.Sequential(
            nn.Linear(self.feature_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, self.num_experts),
        )
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

    def make_features(self, champion_logp, base_logp, legacy_features,
                      repaired_features, jepa_features=None, jepa_confidence=None):
        if champion_logp.ndim != 3 or champion_logp.shape[-1] != 2:
            raise ValueError("champion_logp must be [B,T,2]")
        bsz, steps = champion_logp.shape[:2]
        if base_logp.shape != (bsz, steps, self.base_experts, 2):
            raise ValueError("base_logp shape does not match configured experts")
        legacy, legacy_odds = _retrieval_features(legacy_features, bsz, steps, "legacy_features")
        repaired, repaired_odds = _retrieval_features(repaired_features, bsz, steps, "repaired_features")
        if jepa_features is None:
            jepa_features = champion_logp.new_zeros((bsz, steps, self.jepa_dim))
        if jepa_features.shape != (bsz, steps, self.jepa_dim):
            raise ValueError("jepa_features must be [B,T,jepa_dim]")
        if jepa_confidence is None:
            jepa_confidence = champion_logp.new_zeros((bsz, steps, 1))
        elif jepa_confidence.shape == (bsz, steps):
            jepa_confidence = jepa_confidence.unsqueeze(-1)
        if jepa_confidence.shape != (bsz, steps, 1):
            raise ValueError("jepa_confidence must be [B,T] or [B,T,1]")
        base_odds = _odds(base_logp).clamp(-16.0, 16.0) / 8.0
        champion_odds = _odds(champion_logp).clamp(-16.0, 16.0).unsqueeze(-1) / 8.0
        disagreement = (legacy_odds - repaired_odds).clamp(-16.0, 16.0) / 8.0
        jepa = jepa_features.detach().float().clamp(-8.0, 8.0)
        confidence = jepa_confidence.detach().float().clamp(0.0, 1.0)
        features = torch.cat((champion_odds, base_odds, legacy, repaired,
                              disagreement, jepa, confidence), dim=-1)
        if features.shape[-1] != self.feature_dim:
            raise RuntimeError("internal champion feature-width mismatch")
        return features

    def delta_from_features(self, features, *, return_diagnostics=False):
        if features.shape[-1] != self.feature_dim:
            raise ValueError("feature width does not match residual controller")
        cursor = 0
        champion = features[..., cursor:cursor + 1]; cursor += 1
        base = features[..., cursor:cursor + self.base_experts]; cursor += self.base_experts
        legacy = features[..., cursor:cursor + 9]; cursor += 9
        repaired = features[..., cursor:cursor + 9]; cursor += 9
        disagreement = features[..., cursor:cursor + 3]; cursor += 3
        jepa = features[..., cursor:cursor + self.jepa_dim]; cursor += self.jepa_dim
        confidence = features[..., cursor:cursor + 1]

        native_input = torch.cat((champion, base), dim=-1)
        transport_input = torch.cat((champion, legacy, repaired, disagreement), dim=-1)
        expert_values = [
            self.native_head(native_input).squeeze(-1),
            self.transport_head(transport_input).squeeze(-1),
        ]
        if self.jepa_head is not None:
            expert_values.append(
                self.jepa_head(torch.cat((champion, jepa, confidence), dim=-1)).squeeze(-1)
            )
        expert_values.append(self.cross_head(features).squeeze(-1))
        expert_values = torch.stack(expert_values, dim=-1)
        gates = self.gate_net(features).softmax(dim=-1)
        combined = (gates * expert_values).sum(dim=-1)
        delta = self.max_delta * torch.tanh(combined)
        if return_diagnostics:
            return delta, {
                "gate_weights": gates.detach(),
                "gate_mean": gates.detach().mean(dim=tuple(range(gates.ndim - 1))),
                "expert_values": expert_values.detach(),
                "delta_rms": delta.detach().square().mean().sqrt(),
                "delta_abs_max": delta.detach().abs().max(),
            }
        return delta

    def forward(self, champion_logp, base_logp, legacy_features, repaired_features,
                jepa_features=None, jepa_confidence=None, *, return_diagnostics=False):
        features = self.make_features(champion_logp, base_logp, legacy_features,
                                      repaired_features, jepa_features, jepa_confidence)
        return self.forward_from_features(champion_logp, features, return_diagnostics=return_diagnostics)

    def forward_from_features(self, champion_logp, features, *, return_diagnostics=False):
        anchor = _odds(champion_logp).detach()
        if return_diagnostics:
            delta, diagnostics = self.delta_from_features(features, return_diagnostics=True)
        else:
            delta = self.delta_from_features(features)
        corrected = anchor + delta
        canonical_anchor = torch.stack((F.logsigmoid(-anchor), F.logsigmoid(anchor)), -1)
        canonical_corrected = torch.stack((F.logsigmoid(-corrected), F.logsigmoid(corrected)), -1)
        # At delta=0 this difference is exactly zero, preserving the original
        # champion log-law tensor bit-for-bit.
        output = champion_logp.detach() + (canonical_corrected - canonical_anchor)
        if return_diagnostics:
            diagnostics.update({
                "delta": delta.detach(),
                "anchor_odds": anchor.detach(),
                "feature_rms": features.detach().square().mean().sqrt(),
            })
            return output, diagnostics
        return output

class ChampionAnchoredPredictor(nn.Module):
    """Wrap the original Integrated champion; add repaired/JEPA evidence only residually.

    An optional jepa_provider callback returns (features, confidence, next_state).
    The callback must obey the same strict-past retrieval contract.
    """
    def __init__(self, champion, repaired_transport, residual, jepa_provider=None):
        super().__init__()
        if not hasattr(champion, "fusion") or not hasattr(champion, "transport"):
            raise TypeError("champion must be the original transport365.Integrated")
        self.champion = champion
        self.repaired_transport = repaired_transport
        self.residual = residual
        self.jepa_provider = jepa_provider
        self.mode = "transport_champion_symbiotic"
        self.names = tuple(champion.names) + ("transport365_champion", self.mode)
        self.generated = False
        self.last_laws = {}
        self.last_diagnostics = None
        self.last_repaired_features = None
        self.last_jepa_features = None
        self.last_jepa_confidence = None
        self._stream_offsets = None
        self._freeze_cutoff = False
        self._seed_history = False
        self._prepared_stream = False

    def begin_training_chunk(self, byte_offsets, *, advance_cutoff=True, seed_history=False):
        import numpy as np
        offsets = np.asarray(byte_offsets, dtype=np.int64)
        if offsets.ndim != 1 or np.any(offsets < 0):
            raise ValueError("byte_offsets must be a nonnegative vector")
        self._stream_offsets = offsets.copy()
        self._freeze_cutoff = not bool(advance_cutoff)
        self._seed_history = bool(seed_history)
        self._prepared_stream = True
        if self.jepa_provider is not None and hasattr(self.jepa_provider, "begin_training_chunk"):
            self.jepa_provider.begin_training_chunk(offsets, advance_cutoff=advance_cutoff)

    def begin_external(self, batch_size):
        self._stream_offsets = None
        self._freeze_cutoff = False
        self._seed_history = False
        self._prepared_stream = True
        if self.jepa_provider is not None and hasattr(self.jepa_provider, "begin_external"):
            self.jepa_provider.begin_external(batch_size)

    def forward(self, x, state=None):
        if state is None and not self._prepared_stream:
            self.begin_external(x.shape[0])
        self._prepared_stream = False
        if state is None:
            champion_state = repaired_state = jepa_state = None
        else:
            if not isinstance(state, (tuple, list)) or len(state) != 3:
                raise ValueError("state must be (champion,repaired,jepa)")
            champion_state, repaired_state, jepa_state = state

        # Restore the sidecar's stream state before the native core invokes
        # its installed JEPA bank hook.
        if self.jepa_provider is not None and jepa_state is not None:
            loader = getattr(self.jepa_provider, "load_state_dict", None)
            if loader is not None:
                loader(jepa_state)

        # Preserve the original champion path exactly and keep it inference-only.
        self.champion.mode = "transport365"
        self.champion.generated = self.generated
        with torch.no_grad():
            champion_logp, next_champion_state = self.champion(x, champion_state)
            base_laws = self.champion.base.last_laws
            base_logp = torch.stack([base_laws[name] for name in BASE], dim=-2)
            legacy_features = self.champion.last_transport_features

        before = self._stream_offsets
        if before is not None and repaired_state is not None:
            # The scanner adds its checkpointed byte clock to the supplied
            # origin. Keep _stream_offsets as the desired absolute cutoff and
            # subtract the already-consumed bytes for BOTH advancing streams
            # and fixed-cutoff calibration streams. Otherwise the origin and
            # scanner clock double-count every completed chunk.
            import numpy as np
            clocks = np.asarray([int(row[-1]) for row in repaired_state], dtype=np.int64)
            before = before - clocks
        repaired_features, next_repaired_state = self.repaired_transport.read(
            x, repaired_state, before=before, seed_history=self._seed_history
        )
        repaired_features = repaired_features.to(device=champion_logp.device)
        self.last_repaired_features = repaired_features.detach()
        if self._stream_offsets is not None and not self._freeze_cutoff:
            self._stream_offsets = self._stream_offsets + (x.shape[1] // 8)

        next_jepa_state = jepa_state
        jepa_features = jepa_confidence = None
        if self.jepa_provider is not None:
            jepa_features, jepa_confidence, next_jepa_state = self.jepa_provider(
                x, base_logp.detach(), jepa_state
            )
            jepa_features = jepa_features.to(champion_logp.device)
            jepa_confidence = jepa_confidence.to(champion_logp.device)
        self.last_jepa_features = None if jepa_features is None else jepa_features.detach()
        self.last_jepa_confidence = None if jepa_confidence is None else jepa_confidence.detach()

        output, diagnostics = self.residual(
            champion_logp, base_logp, legacy_features.to(champion_logp.device),
            repaired_features, jepa_features, jepa_confidence, return_diagnostics=True,
        )
        self.last_laws = dict(self.champion.last_laws)
        self.last_laws["transport365_champion"] = champion_logp
        self.last_laws[self.mode] = output
        self.last_diagnostics = diagnostics
        return output, (next_champion_state, next_repaired_state, next_jepa_state)


def operator_check():
    torch.manual_seed(36591)
    b, t, e, j = 2, 19, len(BASE), 16
    probs = torch.rand(b, t, e, 2).clamp_min(0.05)
    base = probs / probs.sum(-1, keepdim=True)
    base_logp = base.log()
    champion_logp = torch.logsumexp(base_logp - torch.log(torch.tensor(float(e))), dim=-2)
    legacy, repaired = torch.randn(b, t, 3, 3), torch.randn(b, t, 3, 3)
    jepa, confidence = torch.randn(b, t, j), torch.rand(b, t)
    module = ChampionAnchoredResidual(base_experts=e, jepa_dim=j)
    initial = module(champion_logp, base_logp, legacy, repaired, jepa, confidence)
    assert torch.equal(initial, champion_logp), "zero-init must preserve champion output exactly"
    module.cross_head[-1].bias.data.fill_(20.0)
    changed, diag = module(champion_logp, base_logp, legacy, repaired, jepa, confidence,
                           return_diagnostics=True)
    assert torch.isfinite(changed).all()
    assert float(diag["delta_abs_max"]) <= module.max_delta + 1e-6
    assert torch.allclose(changed.exp().sum(-1), torch.ones(b, t), atol=1e-6)
    module.zero_grad(set_to_none=True)
    module.cross_head[-1].bias.data.zero_()
    loss = -module(champion_logp, base_logp, legacy, repaired, jepa, confidence)[..., 1].mean()
    loss.backward()
    assert module.cross_head[-1].weight.grad is not None
    assert torch.isfinite(module.cross_head[-1].weight.grad).all()
    assert torch.count_nonzero(module.cross_head[-1].weight.grad) > 0
    assert champion_logp.grad is None and base_logp.grad is None
    print("TRANSPORT_CHAMPION_RESIDUAL_PASS", flush=True)
    return True


if __name__ == "__main__":
    operator_check()



def fit_residual(residual, champion_logp, base_logp, legacy_features,
                 repaired_features, targets, jepa_features=None,
                 jepa_confidence=None, *, steps=500, batch_size=2048,
                 learning_rate=1e-3, seed=36592):
    """Fit only the residual controller on a caller-reserved training split.

    The caller is responsible for reserving this split outside the incumbent
    Transport365 Fusion fit and all evaluation panels. Other independent
    downstream calibrators may use their own separately evaluated views. The
    champion and all evidence tensors are detached before optimization.
    """
    if targets.shape != champion_logp.shape[:2]:
        raise ValueError("targets must match [B,T] calibration positions")
    if steps < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("invalid residual calibration controls")
    if residual.jepa_dim and (jepa_features is None or jepa_confidence is None):
        raise ValueError(
            "JEPA-enabled residual calibration requires the collected transition "
            "features and confidence; refusing to silently train on zero placeholders"
        )
    with torch.no_grad():
        features = residual.make_features(
            champion_logp, base_logp, legacy_features, repaired_features,
            jepa_features, jepa_confidence,
        ).reshape(-1, residual.feature_dim).detach()
        anchor = _odds(champion_logp).reshape(-1).detach()
        labels = targets.reshape(-1).float().detach()
    device = next(residual.parameters()).device
    features, anchor, labels = features.to(device), anchor.to(device), labels.to(device)
    optimizer = torch.optim.AdamW(residual.parameters(), lr=learning_rate, weight_decay=1e-3)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    def loss_for(ids):
        delta = residual.delta_from_features(features[ids]).reshape(-1)
        logits = anchor[ids] + delta
        return F.binary_cross_entropy_with_logits(logits, labels[ids])
    with torch.no_grad():
        before = float(F.binary_cross_entropy_with_logits(anchor, labels) * (8.0 / torch.log(torch.tensor(2.0))))
    n = labels.numel()
    residual.train()
    for _ in range(steps):
        # One optimizer update per requested step; sample with replacement so
        # a large calibration corpus does not turn "500 steps" into hundreds
        # of thousands of minibatch updates.
        ids = torch.randint(n, (min(batch_size, n),), generator=generator).to(device)
        loss = loss_for(ids)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(residual.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    residual.eval()
    with torch.no_grad():
        corrected = anchor + residual.delta_from_features(features).reshape(-1)
        after = float(F.binary_cross_entropy_with_logits(corrected, labels) * (8.0 / torch.log(torch.tensor(2.0))))
    report = {"calibration_before_bpb": before, "calibration_after_bpb": after,
              "positions": int(n), "steps": int(steps), "seed": int(seed)}
    if jepa_features is not None:
        report["jepa_feature_rms"] = float(jepa_features.detach().float().square().mean().sqrt())
        report["jepa_confidence_mean"] = float(jepa_confidence.detach().float().mean())
    with torch.no_grad():
        report["residual_delta_rms"] = float(
            residual.delta_from_features(features).square().mean().sqrt()
        )
    return report


@torch.no_grad()
def collect_calibration(predictor, bits, chunk, compressed_cutoff):
    """Collect champion/repaired evidence from a reserved, excluded train span.

    compressed_cutoff is the coordinate in the filtered Transport.raw index
    immediately before the omitted calibration span. It remains fixed while
    the calibration stream advances because the span itself is not indexed.
    """
    if bits.ndim != 2 or bits.shape[0] != 1 or chunk < 8 or chunk % 8:
        raise ValueError("bits must be [1,T] and chunk must be byte-aligned")
    predictor.eval()
    predictor.begin_training_chunk(
        [compressed_cutoff], advance_cutoff=False, seed_history=True
    )
    state = None
    champions, bases, legacies, repaired, jepas, confidences = [], [], [], [], [], []
    for block in bits.split(chunk, dim=1):
        candidate_logp, state = predictor(block, state)
        champion_logp = predictor.last_laws["transport365_champion"].detach()
        assert torch.equal(candidate_logp, champion_logp), "zero-initialized candidate changed champion output"
        champions.append(champion_logp)
        base_laws = predictor.champion.base.last_laws
        bases.append(torch.stack([base_laws[name] for name in BASE], dim=-2).detach())
        legacies.append(predictor.champion.last_transport_features.detach())
        repaired.append(predictor.last_repaired_features.detach())
        if predictor.last_jepa_features is not None:
            jepas.append(predictor.last_jepa_features.detach())
            confidences.append(predictor.last_jepa_confidence.detach())
    result = {
        "champion_logp": torch.cat(champions, dim=1),
        "base_logp": torch.cat(bases, dim=1),
        "legacy_features": torch.cat(legacies, dim=1),
        "repaired_features": torch.cat(repaired, dim=1),
        "targets": bits.detach(),
    }
    if jepas:
        result["jepa_features"] = torch.cat(jepas, dim=1)
        result["jepa_confidence"] = torch.cat(confidences, dim=1)
    return result


class TransportJEPAFeatureTap:
    """Expose the shared JEPA provider's byte trajectories to arbitration.

    Install the provider's native-bank hooks on the champion's existing core.
    During the champion forward, those hooks populate chronological byte-level
    transitions. This tap reshapes them to per-bit features for the residual
    controller; it does not perform a second lookup or build another index.
    """
    def __init__(self, provider):
        self.provider = provider
        self.feature_dim = (
            len(provider.memory.future_offsets) * provider.memory.latent_dim + 6
        )

    def begin_training_chunk(self, offsets, *, advance_cutoff=True):
        self.provider.begin_training_chunk(offsets, advance_offsets=advance_cutoff)

    def begin_external(self, batch_size):
        self.provider.begin_external(batch_size)

    def state_dict(self):
        return self.provider.state_dict()

    def load_state_dict(self, state):
        self.provider.load_state_dict(state)

    def __call__(self, x, base_logp, state):
        transitions = self.provider.last_transition_sequence
        confidence = self.provider.last_confidence_sequence
        support = self.provider.last_support_sequence
        ess = self.provider.last_ess_sequence
        horizon_counts = self.provider.last_horizon_counts_sequence
        if any(value is None for value in (transitions, confidence, support, ess, horizon_counts)):
            raise RuntimeError("JEPA hook did not emit complete transition diagnostics during champion forward")
        if transitions.shape[0] != x.shape[0] or transitions.shape[1] * 8 != x.shape[1]:
            raise ValueError("JEPA byte trajectories do not align with the current bit block")
        transition_flat = transitions.reshape(transitions.shape[0], transitions.shape[1], -1)
        horizon_disagreement = np.std(transitions, axis=2).mean(axis=-1)
        diagnostics = np.concatenate((
            np.log1p(support)[..., None] / 8.0,
            np.log1p(ess)[..., None] / 8.0,
            np.log1p(horizon_counts) / 8.0,
            horizon_disagreement[..., None],
        ), axis=-1)
        byte_features = np.concatenate((transition_flat, diagnostics), axis=-1)
        features = torch.from_numpy(byte_features).repeat_interleave(
            8, dim=1
        ).to(device=x.device, dtype=torch.float32)
        confidence = torch.from_numpy(confidence).repeat_interleave(
            8, dim=1
        ).to(device=x.device, dtype=torch.float32)
        return features, confidence, self.provider.state_dict()


def install_champion_jepa_hooks(champion, adapter, provider, *, bank_indices=(1,)):
    """Attach JEPA observation hooks without changing the immutable champion.

    The hook's adapter must remain at exact zero gain in this mode. It still
    computes the frozen query signature and retrieves trajectories, but does
    not perturb native bank inputs. A nonzero-gain bank-adapter experiment
    must be evaluated as a separate specialist, never as the champion anchor.
    """
    gain = float(adapter.gain_logit.detach().cpu())
    if gain != 0.0:
        raise ValueError("champion observation requires exact-zero JEPA bank gain")
    from collections import deque
    seen = set()
    queue = deque([champion.base])
    core = None
    while queue:
        obj = queue.popleft()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        if hasattr(obj, "banks") and hasattr(obj, "register_forward_pre_hook"):
            core = obj
            break
        for name in ("base", "parent", "residual", "trunk", "core"):
            child = getattr(obj, name, None)
            if child is not None:
                queue.append(child)
    if core is None:
        raise TypeError("could not locate the champion's existing native core/banks")
    from transport_jepa import install_bank_transition_hooks
    return install_bank_transition_hooks(
        core, adapter, provider, bank_indices=bank_indices
    )
