"""Transport-JEPA: shared causal occurrence memory for byte and latent transitions.

The byte index is the existing v3.79 MultiHorizonIndex. This module adds
future latent trajectories to the SAME occurrence positions; it does not build
a second independently sampled corpus index. Retrieval is read-only and
training/inference targets are never consulted at query time.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn

from transport_horizons379 import MultiHorizonIndex

DEFAULT_SUFFIX_HORIZONS = (8, 12, 16)
DEFAULT_FUTURE_OFFSETS = (1, 2, 4, 8)


@dataclass
class TransitionEvidence:
    transitions: np.ndarray       # [future_horizons, latent_dim]
    future_states: np.ndarray     # [future_horizons, latent_dim]
    confidence: float
    support: int
    effective_support: float
    horizon_counts: np.ndarray   # [len(DEFAULT_SUFFIX_HORIZONS)]
    candidate_positions: np.ndarray


class TransportJEPAIndex:
    """One occurrence index jointly retrieves byte continuations and latents.

    latent_by_byte[i] is the native latent at byte boundary i. A record at
    position p represents the context raw[p-context:p]. Its future trajectory
    is usable only when p + max(future_offsets) < before.
    """

    def __init__(
        self,
        raw: np.ndarray,
        latent_by_byte: np.ndarray,
        *,
        max_candidates: int = 1024,
        independence_gap: int = 4096,
        temperature: float = 0.12,
        suffix_horizons: Sequence[int] = DEFAULT_SUFFIX_HORIZONS,
        future_offsets: Sequence[int] = DEFAULT_FUTURE_OFFSETS,
        max_index_records: int = 5_000_000,
    ):
        self.raw = np.ascontiguousarray(raw, dtype=np.uint8)
        self.latents = np.ascontiguousarray(latent_by_byte, dtype=np.float32)
        self.suffix_horizons = tuple(int(x) for x in suffix_horizons)
        self.future_offsets = tuple(int(x) for x in future_offsets)
        if not self.suffix_horizons or min(self.suffix_horizons) < 2 or max(self.suffix_horizons) > 16:
            raise ValueError("suffix horizons must be within [2,16]")
        if not self.future_offsets or min(self.future_offsets) < 1:
            raise ValueError("future offsets must be positive")
        if self.latents.ndim != 2 or self.latents.shape[0] != len(self.raw) + 1:
            raise ValueError("latent_by_byte must have shape [len(raw)+1, latent_dim]")
        if self.latents.shape[1] < 1 or not np.isfinite(self.latents).all():
            raise ValueError("latent table must be finite and nonempty")
        if temperature <= 0 or independence_gap < 1:
            raise ValueError("invalid similarity or independence setting")
        self.temperature = float(temperature)
        self.independence_gap = int(independence_gap)
        self.index = MultiHorizonIndex(
            self.raw, max_candidates=max_candidates,
            independence_gap=independence_gap,
            max_index_records=max_index_records,
        )
        self.latent_dim = int(self.latents.shape[1])
        self.max_future = max(self.future_offsets)
        self.raw.flags.writeable = False
        self.latents.flags.writeable = False

    def retrieve(
        self,
        context: np.ndarray,
        query_latent: np.ndarray,
        *,
        before: int | None = None,
    ) -> TransitionEvidence:
        context = np.asarray(context, dtype=np.uint8)
        query = np.asarray(query_latent, dtype=np.float32).reshape(-1)
        if len(context) < max(self.suffix_horizons):
            raise ValueError("context is shorter than the longest suffix horizon")
        if query.shape != (self.latent_dim,) or not np.isfinite(query).all():
            raise ValueError("query_latent shape or values are invalid")
        before = len(self.raw) if before is None else int(before)
        if before < 0 or before > len(self.raw):
            raise ValueError("before must be a byte offset in the indexed corpus")

        # Deduplicate occurrences across nested suffix tiers. Each occurrence
        # contributes once, tagged with its longest exact matching suffix.
        best_horizon: dict[int, int] = {}
        horizon_counts = np.zeros(len(self.suffix_horizons), dtype=np.int64)
        for hi, n in enumerate(self.suffix_horizons):
            positions, _ = self.index._matches(context, n, before)
            eligible = positions[(positions + self.max_future) < before]
            horizon_counts[hi] = len(eligible)
            for p in eligible.tolist():
                best_horizon[int(p)] = max(n, best_horizon.get(int(p), 0))
        if not best_horizon:
            zeros = np.zeros((len(self.future_offsets), self.latent_dim), dtype=np.float32)
            return TransitionEvidence(
                zeros, zeros.copy(), 0.0, 0, 0.0, horizon_counts,
                np.empty(0, dtype=np.int64),
            )

        positions = np.asarray(sorted(best_horizon), dtype=np.int64)
        # Temporal-neighborhood thinning prevents duplicated passages from
        # masquerading as independent evidence.
        selected = []
        last = -self.independence_gap
        for p in positions:
            if int(p) - last >= self.independence_gap:
                selected.append(int(p))
                last = int(p)
        positions = np.asarray(selected, dtype=np.int64)
        if not len(positions):
            zeros = np.zeros((len(self.future_offsets), self.latent_dim), dtype=np.float32)
            return TransitionEvidence(zeros, zeros.copy(), 0.0, 0, 0.0,
                                      horizon_counts, positions)

        keys = self.latents[positions]
        qnorm = float(np.linalg.norm(query))
        knorm = np.linalg.norm(keys, axis=1)
        denom = np.maximum(qnorm * knorm, 1e-8)
        cosine = (keys @ query) / denom
        # A longer exact suffix is a small evidence bonus, not a second vote.
        depth = np.asarray([best_horizon[int(p)] for p in positions], dtype=np.float32)
        age = np.maximum(0, before - positions).astype(np.float32)
        recency = 1.0 / np.sqrt(1.0 + age / max(1.0, len(self.raw) * 0.05))
        logits = cosine / self.temperature + 0.04 * (depth - min(self.suffix_horizons))
        logits -= float(logits.max())
        weights = np.exp(np.clip(logits, -40.0, 0.0)) * recency
        weights /= max(float(weights.sum()), 1e-12)
        ess = float(weights.sum() ** 2 / max(float(np.square(weights).sum()), 1e-12))

        transitions = []
        future_states = []
        for offset in self.future_offsets:
            future = self.latents[positions + offset]
            origin = self.latents[positions]
            delta = future - origin
            transitions.append((weights[:, None] * delta).sum(0))
            future_states.append((weights[:, None] * future).sum(0))
        support = int(len(positions))
        confidence = float((ess / (ess + 8.0)) * min(1.0, support / 4.0))
        return TransitionEvidence(
            np.asarray(transitions, dtype=np.float32),
            np.asarray(future_states, dtype=np.float32),
            confidence, support, ess, horizon_counts, positions,
        )


class TransportJEPAAdapter(nn.Module):
    """Bounded transition-to-bank adapter; exact pass-through at initialization."""

    def __init__(self, latent_dim: int, max_gain: float = 0.20):
        super().__init__()
        if latent_dim < 1 or not 0.0 < max_gain <= 1.0:
            raise ValueError("invalid adapter dimensions or gain")
        self.latent_dim = int(latent_dim)
        self.max_gain = float(max_gain)
        self.horizon_logits = nn.Parameter(torch.zeros(len(DEFAULT_FUTURE_OFFSETS)))
        self.projection = nn.Linear(latent_dim, latent_dim, bias=False)
        nn.init.orthogonal_(self.projection.weight)
        self.gain_logit = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        bank_input: torch.Tensor,
        retrieved_transitions: torch.Tensor,
        confidence: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if bank_input.shape != retrieved_transitions.shape[:-2] + (self.latent_dim,):
            raise ValueError("bank input must match retrieved transition batch/time dimensions")
        if retrieved_transitions.shape[-2:] != (len(DEFAULT_FUTURE_OFFSETS), self.latent_dim):
            raise ValueError("retrieved transition shape mismatch")
        if confidence.shape != bank_input.shape[:-1]:
            raise ValueError("confidence shape mismatch")
        weights = self.horizon_logits.softmax(-1)
        delta = (retrieved_transitions * weights.view(*([1] * (retrieved_transitions.ndim - 2)), -1, 1)).sum(-2)
        projected = torch.tanh(self.projection(delta))
        rms = projected.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
        bounded = projected / rms
        gain = self.max_gain * self.gain_logit.tanh()
        scale = gain * confidence.to(bank_input.dtype).clamp(0.0, 1.0).unsqueeze(-1)
        update = scale * bounded
        return bank_input + update, {
            "gain": gain.detach(),
            "mean_confidence": confidence.detach().float().mean(),
            "update_rms": update.detach().float().square().mean().sqrt(),
            "horizon_weights": weights.detach(),
        }



def install_bank_transition_hooks(
    core: nn.Module,
    adapter: TransportJEPAAdapter,
    evidence_provider: Callable[[int, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    *,
    bank_indices: Sequence[int] = (1, 2, 3, 4, 5),
):
    """Install the adapter on existing native bank inputs without replacing banks.

    evidence_provider(bank_index, bank_input, raw_groups) returns
    (transitions[B,T,4,D], confidence[B,T]). It must perform causal lookup;
    this function deliberately does not invent stream offsets or hide a
    noncausal provider. The raw group IDs are captured from the existing core
    input, matching DelayedField's own input-hook contract.
    """
    banks = getattr(core, "banks", None)
    if banks is None:
        raise TypeError("core must expose the existing banks collection")
    if not bank_indices:
        raise ValueError("at least one bank index is required")
    if any(int(i) < 0 or int(i) >= len(banks) for i in bank_indices):
        raise IndexError("bank index outside the existing core")
    captured: dict[str, torch.Tensor] = {}

    def capture_groups(module, args):
        if not args or not torch.is_tensor(args[0]):
            raise RuntimeError("native core did not expose its raw group tensor")
        captured["groups"] = args[0]

    handles = [core.register_forward_pre_hook(capture_groups)]
    for bank_index in tuple(int(i) for i in bank_indices):
        def inject(module, args, index=bank_index):
            if not args or not torch.is_tensor(args[0]):
                raise RuntimeError("native bank input is not a tensor")
            groups = captured.get("groups")
            if groups is None:
                raise RuntimeError("raw groups were not captured before bank execution")
            bank_input = args[0]
            transitions, confidence = evidence_provider(index, bank_input, groups)
            updated, _ = adapter(bank_input, transitions, confidence)
            return (updated, *args[1:])
        handles.append(banks[bank_index].register_forward_pre_hook(inject))
    return handles


def operator_check() -> None:
    # Repeated byte contexts provide historical occurrences with known latent
    # transitions. All candidate trajectories must end strictly before query.
    motif = np.frombuffer(b"0123456789abcdef", dtype=np.uint8)
    raw = np.tile(np.concatenate((motif, np.frombuffer(b"X", dtype=np.uint8))), 80)
    latent = np.zeros((len(raw) + 1, 8), dtype=np.float32)
    direction = np.arange(1, 9, dtype=np.float32)
    latent[:, :] = np.arange(len(raw) + 1, dtype=np.float32)[:, None] * direction[None, :] * 1e-3
    memory = TransportJEPAIndex(
        raw, latent, max_candidates=128, independence_gap=16,
        future_offsets=DEFAULT_FUTURE_OFFSETS,
    )
    before = len(raw) - 2
    context = raw[before - 16:before]
    evidence = memory.retrieve(context, latent[before], before=before)
    assert evidence.support > 0
    assert evidence.transitions.shape == (4, 8)
    assert np.isfinite(evidence.transitions).all()
    assert np.all(evidence.candidate_positions + memory.max_future < before)
    # Future table mutations cannot affect a query whose retrieved futures
    # are all strictly in the past.
    altered = latent.copy()
    altered[before:] += 1000.0
    other = TransportJEPAIndex(
        raw, altered, max_candidates=128, independence_gap=16,
        future_offsets=DEFAULT_FUTURE_OFFSETS,
    ).retrieve(context, latent[before], before=before)
    assert np.allclose(evidence.transitions, other.transitions, atol=1e-7)
    # Adapter is an exact identity initially and its gate learns under AR loss.
    adapter = TransportJEPAAdapter(8)
    bank = torch.randn(2, 5, 8, requires_grad=True)
    transitions = torch.randn(2, 5, 4, 8)
    confidence = torch.ones(2, 5)
    out, _ = adapter(bank, transitions, confidence)
    assert torch.equal(out, bank)
    with torch.no_grad():
        adapter.gain_logit.fill_(0.25)
    out, diag = adapter(bank, transitions, confidence)
    loss = out.square().mean()
    loss.backward()
    assert adapter.gain_logit.grad is not None
    assert torch.isfinite(adapter.gain_logit.grad)
    assert adapter.projection.weight.grad is not None
    assert torch.isfinite(adapter.projection.weight.grad).all()
    assert bank.grad is not None and torch.isfinite(bank.grad).all()
    assert float(diag["update_rms"]) > 0.0

    # Exercise the actual bank pre-hook contract used by DelayedField.
    class TinyCore(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(256, 8)
            self.banks = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])
        def forward(self, groups):
            h = self.embedding(groups)
            for bank in self.banks:
                h = bank(h)
            return h

    core = TinyCore().eval()
    hook_adapter = TransportJEPAAdapter(8)
    groups = torch.randint(0, 256, (2, 7))
    calls = []
    def provider(bank_index, bank_input, raw_groups):
        calls.append((bank_index, tuple(raw_groups.shape)))
        return torch.ones(2, 7, 4, 8, device=bank_input.device), torch.ones(2, 7, device=bank_input.device)
    baseline = core(groups)
    handles = install_bank_transition_hooks(
        core, hook_adapter, provider, bank_indices=(1,)
    )
    hooked_identity = core(groups)
    assert torch.equal(baseline, hooked_identity)
    with torch.no_grad():
        hook_adapter.gain_logit.fill_(0.3)
    hooked_active = core(groups)
    assert not torch.equal(hooked_identity, hooked_active)
    assert calls and calls[-1] == (1, (2, 7))
    for handle in handles:
        handle.remove()
    print("TRANSPORT_JEPA_BANK_HOOK_PASS", flush=True)
    print("TRANSPORT_JEPA_OPERATOR_PASS", evidence.support, evidence.effective_support,
          evidence.confidence, flush=True)


if __name__ == "__main__":
    operator_check()
