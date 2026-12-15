"""Transport-JEPA: shared causal occurrence memory for byte and latent transitions.

The sole occurrence index is the existing transport365 8-byte index. Every
8-byte candidate is verified against raw corpus bytes for exact 9..16-byte
suffix agreement before latent transitions are attached to that occurrence.
No parallel sparse long-key index is built.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_FUTURE_OFFSETS = (1, 2, 4, 8)


def relative1_bits_to_bytes(innovation_bits: np.ndarray, previous_raw_bits: np.ndarray):
    """Vectorized inverse of z[t]=raw[t] XOR raw[t-1], then pack MSB-first bytes."""
    innovation_bits = np.asarray(innovation_bits, dtype=np.uint8)
    previous_raw_bits = np.asarray(previous_raw_bits, dtype=np.uint8)
    if innovation_bits.ndim != 2 or previous_raw_bits.shape != (innovation_bits.shape[0],):
        raise ValueError("relative1 inputs must be [batch,bits] and [batch]")
    if innovation_bits.shape[1] == 0:
        return np.empty((innovation_bits.shape[0], 0), dtype=np.uint8), previous_raw_bits.copy()
    if innovation_bits.shape[1] % 8:
        raise ValueError("relative1 byte packing requires complete bytes")
    if np.any(innovation_bits > 1) or np.any(previous_raw_bits > 1):
        raise ValueError("relative1 values must be binary")
    raw_bits = np.bitwise_xor.accumulate(innovation_bits, axis=1)
    raw_bits ^= previous_raw_bits[:, None]
    final_raw_bits = raw_bits[:, -1].copy()
    return np.packbits(raw_bits, axis=1, bitorder="big"), final_raw_bits


@dataclass
class SuffixVerification:
    positions: np.ndarray       # byte boundary immediately after the 8-byte key
    extra_bytes: np.ndarray     # exact preceding-byte agreement, in [0,8]
    horizon_counts: np.ndarray  # counts for >=8, >=12, 16-byte matches


@dataclass
class HierarchicalByteEvidence:
    probabilities: np.ndarray   # [8-shell, 12-shell, 16-shell, 256]
    counts: np.ndarray          # exact disjoint-shell counts in the full 8-byte bucket
    sampled_counts: np.ndarray  # candidates actually used per shell
    effective_support: np.ndarray
    fused: np.ndarray           # final normalized 256-way byte law


@dataclass
class TransitionEvidence:
    transitions: np.ndarray       # [future_horizons, latent_dim]
    future_states: np.ndarray     # [future_horizons, latent_dim]
    confidence: float
    support: int
    effective_support: float
    horizon_counts: np.ndarray
    candidate_positions: np.ndarray


class TransportJEPAIndex:
    """Attach future latent trajectories to the exact transport365 occurrences.

    transport is an already-built transport365.Transport object. Its 8-byte
    keys and occurrence positions are reused directly. latent_by_byte[i] is
    the native latent at byte boundary i and must have len(raw)+1 rows.
    """

    def __init__(
        self,
        transport,
        latent_by_byte: np.ndarray,
        *,
        max_candidates: int = 256,
        max_verify_candidates: int = 512,
        independence_gap: int = 4096,
        temperature: float = 0.12,
        future_offsets: Sequence[int] = DEFAULT_FUTURE_OFFSETS,
        latent_scale: float | np.ndarray = 1.0,
    ):
        if not all(hasattr(transport, name) for name in ("raw", "keys", "pos")):
            raise TypeError("transport must be an existing transport365.Transport index")
        self.transport = transport
        self.raw = transport.raw
        # Preserve memmaps and compact int8/float16 tables; never materialize
        # a corpus-sized float32 copy. A learned offline projection may write
        # int8 signatures with a per-dimension dequantization scale.
        self.latents = np.asarray(latent_by_byte)
        self.latent_scale = np.asarray(latent_scale, dtype=np.float32)
        self.future_offsets = tuple(int(x) for x in future_offsets)
        if not self.future_offsets or min(self.future_offsets) < 1:
            raise ValueError("future offsets must be positive")
        if self.latents.ndim != 2 or self.latents.shape[0] != len(self.raw) + 1:
            raise ValueError("latent_by_byte must have shape [len(raw)+1, latent_dim]")
        if self.latents.shape[1] < 1 or self.latents.dtype not in (
            np.dtype("int8"), np.dtype("uint8"), np.dtype("float16"), np.dtype("float32")
        ):
            raise ValueError("latent table must be nonempty int8/uint8/float16/float32")
        if self.latent_scale.ndim > 1 or (
            self.latent_scale.ndim == 1 and self.latent_scale.shape != (self.latents.shape[1],)
        ) or not np.isfinite(self.latent_scale).all() or np.any(self.latent_scale <= 0):
            raise ValueError("latent_scale must be positive scalar or [latent_dim]")
        if (max_candidates < 1 or max_verify_candidates < 1
                or independence_gap < 1 or temperature <= 0):
            raise ValueError("invalid retrieval controls")
        self.max_candidates = int(max_candidates)
        self.max_verify_candidates = int(max_verify_candidates)
        self.independence_gap = int(independence_gap)
        self.temperature = float(temperature)
        self.latent_dim = int(self.latents.shape[1])
        self.max_future = max(self.future_offsets)
        # Repeated contexts can share the exact suffix-verification work.
        # Keep this LRU strictly bounded; large occurrence buckets use the
        # ordinary rank-stratified path instead of being materialized.
        self._verification_cache = OrderedDict()
        self._verification_cache_bytes = 0
        self._verification_cache_limit_bytes = 32 * 1024 * 1024
        self._verification_cache_max_bucket = 8192
        self.latents.flags.writeable = False

    def _decode_latents(self, positions: np.ndarray) -> np.ndarray:
        values = np.asarray(self.latents[positions], dtype=np.float32)
        return values * self.latent_scale

    def verify_suffixes(
        self, context: np.ndarray, *, before: int | None = None
    ) -> SuffixVerification:
        """Bounded rank-stratified discovery followed by exact 9..16-byte checks.

        Small repeated-key buckets use a bounded LRU of exact suffix lengths.
        The cache stores *all* per-key suffix labels, then applies the strict
        causal cutoff and rank sample in the original order. Thus cache hits
        return exactly the same candidates/counts as uncached retrieval.
        """
        context = np.asarray(context, dtype=np.uint8)
        if len(context) < 8:
            raise ValueError("at least 8 context bytes required")
        before = len(self.raw) if before is None else int(before)
        if before < 0 or before > len(self.raw):
            raise ValueError("before must be a byte offset in the indexed corpus")
        key = np.uint64(0)
        for j in range(8):
            key |= np.uint64(context[-1 - j]) << np.uint64(56 - 8 * j)
        left = int(np.searchsorted(self.transport.keys, key, side="left"))
        right = int(np.searchsorted(self.transport.keys, key, side="right"))
        bucket_positions = self.transport.pos[left:right]
        bucket_size = right - left
        max_extra = min(8, len(context) - 8)
        cache_key = (min(len(context), 16), bytes(context[-16:]))
        cached = self._verification_cache.get(cache_key)

        if cached is not None:
            self._verification_cache.move_to_end(cache_key)
            all_starts, all_extra = cached
            eligible_count = int(np.searchsorted(
                all_starts, before - 8, side="left"
            ))
            starts = all_starts[:eligible_count]
            extra = all_extra[:eligible_count]
        elif (self._verification_cache_limit_bytes > 0
              and bucket_size <= self._verification_cache_max_bucket):
            # Compute exact suffix labels once for this context, before
            # applying causality. The cache is only a memo of byte comparisons:
            # every query still filters to strict-past candidates BEFORE
            # rank-stratified sampling, so future matches cannot crowd out
            # historical evidence.
            all_starts = np.asarray(bucket_positions, dtype=np.int64).copy()
            if len(all_starts) and max_extra:
                steps = np.arange(max_extra, dtype=np.int64)
                raw_at = np.maximum(all_starts[:, None] - 1 - steps[None, :], 0)
                valid = all_starts[:, None] > steps[None, :]
                matched = valid & (self.raw[raw_at] == context[-9 - steps][None, :])
                mismatch = ~matched
                has_mismatch = mismatch.any(axis=1)
                first_mismatch = mismatch.argmax(axis=1)
                all_extra = np.where(
                    has_mismatch, first_mismatch, max_extra
                ).astype(np.int16)
            else:
                all_extra = np.zeros(len(all_starts), dtype=np.int16)
            cache_bytes = int(all_starts.nbytes + all_extra.nbytes)
            if cache_bytes <= self._verification_cache_limit_bytes:
                while (self._verification_cache
                       and self._verification_cache_bytes + cache_bytes
                       > self._verification_cache_limit_bytes):
                    _, (old_starts, old_extra) = self._verification_cache.popitem(last=False)
                    self._verification_cache_bytes -= int(
                        old_starts.nbytes + old_extra.nbytes
                    )
                self._verification_cache[cache_key] = (all_starts, all_extra)
                self._verification_cache_bytes += cache_bytes
            eligible_count = int(np.searchsorted(
                all_starts, before - 8, side="left"
            ))
            starts = all_starts[:eligible_count]
            extra = all_extra[:eligible_count]
        else:
            # Large buckets retain a hard work bound: causal filtering first,
            # rank-stratified sampling second, exact verification last.
            eligible_count = int(np.searchsorted(
                bucket_positions, before - 8, side="left"
            ))
            starts = np.asarray(bucket_positions[:eligible_count], dtype=np.int64)
            if len(starts) > self.max_verify_candidates:
                n = len(starts)
                ranks = (
                    np.arange(self.max_verify_candidates, dtype=np.int64) * n
                ) // self.max_verify_candidates
                starts = starts[ranks]
            if len(starts) and max_extra:
                steps = np.arange(max_extra, dtype=np.int64)
                raw_at = np.maximum(starts[:, None] - 1 - steps[None, :], 0)
                valid = starts[:, None] > steps[None, :]
                matched = valid & (self.raw[raw_at] == context[-9 - steps][None, :])
                mismatch = ~matched
                has_mismatch = mismatch.any(axis=1)
                first_mismatch = mismatch.argmax(axis=1)
                extra = np.where(
                    has_mismatch, first_mismatch, max_extra
                ).astype(np.int16)
            else:
                extra = np.zeros(len(starts), dtype=np.int16)

        # Preserve the original cap after causal filtering. On cache hits the
        # exact suffix labels are already available; selecting the same ranks
        # here makes the result bit-for-bit equivalent to uncached retrieval.
        if len(starts) > self.max_verify_candidates:
            n = len(starts)
            ranks = (
                np.arange(self.max_verify_candidates, dtype=np.int64) * n
            ) // self.max_verify_candidates
            starts = starts[ranks]
            extra = extra[ranks]
        ends = starts + 8
        counts = np.asarray([
            len(ends),
            int(np.count_nonzero(extra >= 4)),
            int(np.count_nonzero(extra >= 8)),
        ], dtype=np.int64)
        return SuffixVerification(ends, extra, counts)

    def _sample(self, verification: SuffixVerification):
        positions = verification.positions
        extra = verification.extra_bytes
        if not len(positions):
            return positions, extra
        # The shared transport index is sorted by (key, raw_position), so
        # every exact-key bucket is already chronological. verify_suffixes
        # preserves that order while applying the causal cutoff. Do not sort
        # it again here: for highly repetitive keys this used to allocate and
        # sort millions of positions on every query.
        sorted_positions = positions
        sorted_extra = extra
        buckets = sorted_positions // self.independence_gap
        starts = np.r_[0, np.flatnonzero(buckets[1:] != buckets[:-1]) + 1]
        ends = np.r_[starts[1:], len(positions)]
        # Vectorized deepest-match selection. The old Python loop performed
        # one iteration per occupied 4096-byte bucket, which became a major
        # corpus-scale bottleneck for repetitive keys with huge occurrence
        # lists. reduceat + grouped ranks preserve the exact middle-deepest
        # representative without per-bucket Python dispatch.
        group_count = len(starts)
        deepest = np.maximum.reduceat(sorted_extra, starts)
        group_ids = np.repeat(np.arange(group_count, dtype=np.int64), ends - starts)
        deepest_mask = sorted_extra == deepest[group_ids]
        deepest_order = np.flatnonzero(deepest_mask)
        deepest_groups = group_ids[deepest_mask]
        deepest_counts = np.bincount(deepest_groups, minlength=group_count)
        deepest_starts = np.cumsum(deepest_counts, dtype=np.int64) - deepest_counts
        chosen = deepest_order[deepest_starts + deepest_counts // 2]
        selected = chosen.astype(np.int64, copy=False)
        if len(selected) > self.max_candidates:
            # Allocate the finite budget deep-first so rare 16-byte matches
            # cannot disappear behind a large population of shallow matches.
            chosen = []
            remaining = self.max_candidates
            for mask in (
                extra[selected] >= 8,
                (extra[selected] >= 4) & (extra[selected] < 8),
                extra[selected] < 4,
            ):
                ids = np.flatnonzero(mask)
                if not len(ids) or remaining <= 0:
                    continue
                take = min(len(ids), remaining)
                keep = ids if take == len(ids) else ids[
                    np.linspace(0, len(ids) - 1, take, dtype=np.int64)
                ]
                chosen.extend(keep.tolist())
                remaining -= len(keep)
            selected = selected[np.asarray(chosen, dtype=np.int64)]
        return positions[selected], extra[selected]

    def byte_evidence(
        self,
        context: np.ndarray,
        prior: np.ndarray | None = None,
        *,
        before: int | None = None,
        alpha: float = 8.0,
    ) -> HierarchicalByteEvidence:
        """Build a transport byte law from disjoint 8/12/16 evidence shells.

        The 8-byte bucket is partitioned into mutually exclusive groups:
        extra<4 (8..11-byte matches), 4<=extra<8 (12..15), and extra>=8
        (16-byte matches). Each occurrence is consumed exactly once. This
        avoids repeatedly updating a parent posterior with its own 12/16
        subsets, which would double-count nested observations.
        """
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        verification = self.verify_suffixes(context, before=before)
        positions, extra = self._sample(verification)
        p0 = (np.full(256, 1.0 / 256.0, dtype=np.float64)
              if prior is None else np.asarray(prior, dtype=np.float64))
        if (p0.shape != (256,) or not np.isfinite(p0).all()
                or np.any(p0 < 0) or p0.sum() <= 0):
            raise ValueError("prior must be a finite nonnegative 256-way law")
        parent = p0 / p0.sum()
        masks_full = (verification.extra_bytes < 4,
                      (verification.extra_bytes >= 4) & (verification.extra_bytes < 8),
                      verification.extra_bytes >= 8)
        masks_sampled = (extra < 4, (extra >= 4) & (extra < 8), extra >= 8)
        counts = np.asarray([int(mask.sum()) for mask in masks_full], dtype=np.int64)
        sampled_counts = np.zeros(3, dtype=np.int64)
        ess = np.zeros(3, dtype=np.float64)
        laws = np.empty((3, 256), dtype=np.float64)
        before_value = len(self.raw) if before is None else int(before)
        for tier, mask in enumerate(masks_sampled):
            selected = positions[mask]
            sampled_counts[tier] = len(selected)
            if len(selected):
                age = (before_value - selected).astype(np.float64)
                w = 1.0 / np.sqrt(1.0 + age / max(1.0, len(self.raw) * 0.05))
                ess[tier] = float(w.sum() ** 2 / max(float(np.square(w).sum()), 1e-12))
                observed = self.raw[selected]
                mass = np.bincount(observed, weights=w, minlength=256)
                q = mass / max(float(mass.sum()), 1e-12)
                parent = (ess[tier] * q + alpha * parent) / (ess[tier] + alpha)
                parent = np.maximum(parent, 1e-15)
                parent /= parent.sum()
            laws[tier] = parent
        return HierarchicalByteEvidence(laws, counts, sampled_counts, ess, parent.copy())

    def retrieve(
        self,
        context: np.ndarray,
        query_latent: np.ndarray,
        *,
        before: int | None = None,
    ) -> TransitionEvidence:
        context = np.asarray(context, dtype=np.uint8)
        query = np.asarray(query_latent, dtype=np.float32).reshape(-1)
        if len(context) < 8:
            raise ValueError("context is shorter than the 8-byte transport key")
        if query.shape != (self.latent_dim,) or not np.isfinite(query).all():
            raise ValueError("query_latent shape or values are invalid")
        before = len(self.raw) if before is None else int(before)
        verification = self.verify_suffixes(context, before=before)
        eligible = (verification.positions + self.max_future) < before
        future_verification = SuffixVerification(
            verification.positions[eligible],
            verification.extra_bytes[eligible],
            np.asarray([
                int(eligible.sum()),
                int(np.count_nonzero(eligible & (verification.extra_bytes >= 4))),
                int(np.count_nonzero(eligible & (verification.extra_bytes >= 8))),
            ], dtype=np.int64),
        )
        positions, extra = self._sample(future_verification)
        if not len(positions):
            zeros = np.zeros((len(self.future_offsets), self.latent_dim), dtype=np.float32)
            return TransitionEvidence(
                zeros, zeros.copy(), 0.0, 0, 0.0,
                future_verification.horizon_counts, np.empty(0, dtype=np.int64),
            )

        # The retrieved key latent is also the transition origin. Reuse
        # this decoded block instead of indexing/dequantizing the same memory
        # rows a second time (a large avoidable read on wide latent tables).
        origin = self._decode_latents(positions)
        qnorm = float(np.linalg.norm(query))
        knorm = np.linalg.norm(origin, axis=1)
        cosine = (origin @ query) / np.maximum(qnorm * knorm, 1e-8)
        age = np.maximum(0, before - positions).astype(np.float32)
        recency = 1.0 / np.sqrt(1.0 + age / max(1.0, len(self.raw) * 0.05))
        logits = cosine / self.temperature + 0.04 * extra.astype(np.float32)
        logits -= float(logits.max())
        weights = np.exp(np.clip(logits, -40.0, 0.0)) * recency
        weights /= max(float(weights.sum()), 1e-12)
        ess = float(weights.sum() ** 2 / max(float(np.square(weights).sum()), 1e-12))

        transitions, future_states = [], []
        for offset in self.future_offsets:
            future = self._decode_latents(positions + offset)
            transitions.append((weights[:, None] * (future - origin)).sum(0))
            future_states.append((weights[:, None] * future).sum(0))
        support = int(len(positions))
        confidence = float((ess / (ess + 8.0)) * min(1.0, support / 4.0))
        return TransitionEvidence(
            np.asarray(transitions, dtype=np.float32),
            np.asarray(future_states, dtype=np.float32),
            confidence, support, ess,
            future_verification.horizon_counts, positions,
        )


class TransportByteFusion(nn.Module):
    """Bounded native-logit fusion over the repaired disjoint transport laws.

    The three transport shells are the 8..11, 12..15 and 16-byte evidence
    tiers. Exact zero gain is the native model. Native AR loss learns whether
    and how strongly to trust the retrieved byte law.
    """

    def __init__(self, max_gain: float = 0.25):
        super().__init__()
        if not 0.0 < max_gain <= 1.0:
            raise ValueError("max_gain must be in (0,1]")
        self.max_gain = float(max_gain)
        self.shell_logits = nn.Parameter(torch.zeros(3))
        self.gain_logit = nn.Parameter(torch.zeros(()))

    def forward(self, native_logp: torch.Tensor, transport_features: torch.Tensor):
        if native_logp.shape[-1] != 2 or transport_features.shape != native_logp.shape[:-1] + (3, 3):
            raise ValueError("expected native [B,T,2] and transport [B,T,3,3]")
        native_logit = native_logp[..., 1] - native_logp[..., 0]
        retrieved_logits = transport_features[..., 0]
        support = torch.expm1((transport_features[..., 1] * 16.0).clamp(0.0, 20.0))
        weights = torch.softmax(
            self.shell_logits.view(*([1] * (support.ndim - 1)), 3)
            + torch.log1p(support), dim=-1
        )
        retrieved = (weights * retrieved_logits).sum(-1)
        confidence = 1.0 - torch.exp(-support.sum(-1) / 4.0)
        gain = self.max_gain * self.gain_logit.tanh()
        corrected = native_logit + gain * confidence * torch.tanh(retrieved - native_logit)
        # Express the change as a delta from the native log law. At zero gain,
        # both deltas are exactly zero, preserving bit-identical native output
        # while retaining a live gradient into gain_logit.
        out = native_logp + torch.stack((
            F.logsigmoid(-corrected) - F.logsigmoid(-native_logit),
            F.logsigmoid(corrected) - F.logsigmoid(native_logit),
        ), -1)
        return out, {
            "gain": gain.detach(),
            "mean_confidence": confidence.detach().mean(),
            "shell_weights": weights.detach().mean(tuple(range(weights.ndim - 1))),
        }


class TransportJEPAAdapter(nn.Module):
    """Bounded transition-to-bank adapter; exact pass-through at initialization."""

    def __init__(
        self, latent_dim: int, bank_dim: int | None = None,
        max_gain: float = 0.20, signature_seed: int = 38101,
    ):
        super().__init__()
        bank_dim = int(latent_dim if bank_dim is None else bank_dim)
        if latent_dim < 1 or bank_dim < 1 or not 0.0 < max_gain <= 1.0:
            raise ValueError("invalid adapter dimensions or gain")
        self.latent_dim = int(latent_dim)
        self.bank_dim = bank_dim
        self.max_gain = float(max_gain)
        # Fixed low-rank query codec: the memory builder and live query use
        # this exact frozen matrix. It avoids storing 1052-D bank states for
        # every corpus byte; int8 signatures can be memory-mapped.
        if bank_dim == latent_dim:
            signature = torch.eye(latent_dim)
        else:
            generator = torch.Generator().manual_seed(int(signature_seed))
            random = torch.randn(bank_dim, latent_dim, generator=generator)
            signature = torch.linalg.qr(random, mode="reduced").Q.T.contiguous()
        self.register_buffer("signature_weight", signature)
        self.horizon_logits = nn.Parameter(torch.zeros(len(DEFAULT_FUTURE_OFFSETS)))
        self.projection = nn.Linear(latent_dim, bank_dim, bias=False)
        nn.init.orthogonal_(self.projection.weight)
        self.gain_logit = nn.Parameter(torch.zeros(()))

    def query_signature(self, bank_input: torch.Tensor) -> torch.Tensor:
        if bank_input.shape[-1] != self.bank_dim:
            raise ValueError("bank input dimension does not match the frozen signature codec")
        signature = torch.nn.functional.linear(
            bank_input.float(), self.signature_weight.float()
        )
        return torch.nn.functional.normalize(signature, dim=-1, eps=1e-6)

    def forward(self, bank_input, retrieved_transitions, confidence):
        if bank_input.shape != retrieved_transitions.shape[:-2] + (self.bank_dim,):
            raise ValueError("bank input must match retrieved transition batch/time dimensions")
        if retrieved_transitions.shape[-2:] != (len(DEFAULT_FUTURE_OFFSETS), self.latent_dim):
            raise ValueError("retrieved transition shape mismatch")
        if confidence.shape != bank_input.shape[:-1]:
            raise ValueError("confidence shape mismatch")
        weights = self.horizon_logits.softmax(-1)
        view = (1,) * (retrieved_transitions.ndim - 2) + (-1, 1)
        delta = (retrieved_transitions * weights.view(*view)).sum(-2)
        projected = torch.tanh(self.projection(delta))
        # Add epsilon before sqrt: clamp-after-sqrt has an infinite derivative at exactly zero,
        # which can produce 0*inf=NaN in the projection gradient for a null forecast.
        rms = (projected.square().mean(-1, keepdim=True) + 1e-8).sqrt()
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
    bank_indices: Sequence[int] = (1,),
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
            # Frozen zero-gain observation mode is a strict identity hook:
            # retrieve and expose JEPA evidence, but do not even add a zero
            # tensor to the incumbent bank input.
            frozen_zero = (
                not any(parameter.requires_grad for parameter in adapter.parameters())
                and float(adapter.gain_logit.detach().cpu()) == 0.0
            )
            if frozen_zero:
                return args
            updated, _ = adapter(bank_input, transitions, confidence)
            return (updated, *args[1:])
        handles.append(banks[bank_index].register_forward_pre_hook(inject))
    return handles




class TransportJEPAEvidenceProvider:
    """Causal byte-boundary provider for the bit-level native core.

    Transport queries for a byte must be made before observing any of its
    eight bits. We therefore carry the previous byte-boundary signature,
    retrieve against the previous-byte context, and only then advance history
    and the boundary signature using the current byte's final bit state.
    Forecasts are repeated over the eight bit positions of the current byte.
    """

    def __init__(self, memory: TransportJEPAIndex, adapter: TransportJEPAAdapter):
        self.memory = memory
        self.adapter = adapter
        self.history = None
        self.last_signatures = None
        self.next_offsets = None
        self.offsets = None
        self.previous_raw_bits = None
        self.last_transition_sequence = None
        self.last_confidence_sequence = None
        self.last_support_sequence = None
        self.last_ess_sequence = None
        self.last_horizon_counts_sequence = None
        self.training = False
        self.advance_offsets = True

    def begin_training_chunk(self, offsets: Sequence[int], *, advance_offsets: bool = True) -> None:
        offsets = np.asarray(offsets, dtype=np.int64)
        if offsets.ndim != 1 or np.any(offsets < 0) or np.any(offsets > len(self.memory.raw)):
            raise ValueError("training offsets must be valid corpus byte coordinates")
        if self.next_offsets is None or not np.array_equal(offsets, self.next_offsets):
            self.history = [
                np.asarray(self.memory.raw[max(0, int(offset) - 16):int(offset)],
                           dtype=np.uint8).tolist()
                for offset in offsets
            ]
            self.last_signatures = self.memory._decode_latents(offsets)
            # Native SharedPhaseLattice starts a fresh stream with a zero
            # eight-bit raw tail when model state is None. The seeded corpus
            # context is retrieval history only, not the relative1 decoder seed.
            self.previous_raw_bits = np.zeros(len(offsets), dtype=np.uint8)
        if self.history is None or len(self.history) != len(offsets):
            raise RuntimeError("provider history batch mismatch")
        self.offsets = offsets
        self.advance_offsets = bool(advance_offsets)
        self.training = True

    def state_dict(self):
        return {
            "history": None if self.history is None else [list(row) for row in self.history],
            "last_signatures": None if self.last_signatures is None else self.last_signatures.copy(),
            "next_offsets": None if self.next_offsets is None else self.next_offsets.copy(),
            "offsets": None if self.offsets is None else self.offsets.copy(),
            "previous_raw_bits": None if self.previous_raw_bits is None else self.previous_raw_bits.copy(),
            "training": bool(self.training),
            "advance_offsets": bool(self.advance_offsets),
        }

    def load_state_dict(self, state) -> None:
        history = state.get("history")
        signatures = state.get("last_signatures")
        if history is None or signatures is None:
            raise ValueError("Transport-JEPA provider checkpoint is incomplete")
        signatures = np.asarray(signatures, dtype=np.float32)
        if signatures.ndim != 2 or signatures.shape[1] != self.memory.latent_dim:
            raise ValueError("Transport-JEPA provider signature state shape mismatch")
        if len(history) != signatures.shape[0]:
            raise ValueError("Transport-JEPA provider history batch mismatch")
        self.history = [list(map(int, row[-16:])) for row in history]
        self.last_signatures = signatures.copy()
        self.next_offsets = (
            None if state.get("next_offsets") is None
            else np.asarray(state["next_offsets"], dtype=np.int64).copy()
        )
        self.offsets = (
            None if state.get("offsets") is None
            else np.asarray(state["offsets"], dtype=np.int64).copy()
        )
        previous = state.get("previous_raw_bits")
        self.previous_raw_bits = (
            np.zeros(signatures.shape[0], dtype=np.uint8) if previous is None
            else np.asarray(previous, dtype=np.uint8).copy()
        )
        if self.previous_raw_bits.shape != (signatures.shape[0],):
            raise ValueError("Transport-JEPA relative-bit decoder state batch mismatch")
        self.training = bool(state.get("training", False))
        self.advance_offsets = bool(state.get("advance_offsets", True))

    def begin_external(self, batch_size: int) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.history = [[] for _ in range(batch_size)]
        # Frozen parent state at the end of the training corpus is the initial
        # boundary query; no validation/test bytes enter the memory.
        self.last_signatures = self.memory._decode_latents(
            np.asarray([len(self.memory.raw)], dtype=np.int64)
        ).repeat(batch_size, axis=0)
        self.offsets = None
        self.next_offsets = None
        self.previous_raw_bits = np.zeros(batch_size, dtype=np.uint8)
        self.training = False

    @torch.no_grad()
    def __call__(self, bank_index: int, bank_input: torch.Tensor,
                 raw_groups: torch.Tensor):
        if bank_input.ndim != 3 or raw_groups.shape != bank_input.shape[:2]:
            raise ValueError("bank input/raw groups must be [B*lanes,T/lanes,D] and [B*lanes,T/lanes]")
        lane_rows, lane_steps, width = bank_input.shape
        if self.history is None:
            if self.training:
                raise RuntimeError("call begin_training_chunk before training forward")
            raise RuntimeError("call begin_external before external inference")
        base_batch = len(self.history)
        if lane_rows % base_batch:
            raise ValueError("native phase lanes do not divide the provider batch")
        lanes = lane_rows // base_batch
        total_bits = lane_steps * lanes
        if total_bits % 8:
            raise ValueError("native hook chunks must cover complete raw bytes")
        # SharedPhaseLattice groups sliding 8-bit context codes by phase lane.
        # The low bit of each code is the newly observed bit at that position.
        # Interleave lanes back into chronological order before byte grouping.
        codes = raw_groups.detach().to("cpu").numpy().reshape(
            base_batch, lanes, lane_steps
        ).transpose(0, 2, 1).reshape(base_batch, total_bits)
        innovation_bits = (codes & 1).astype(np.uint8, copy=False)
        # The native RelationalLattice runs in relative1 coordinates:
        # z[t] = raw_bit[t] XOR raw_bit[t-1]. Invert that reversible transform
        # with the last raw bit from the causally seeded history.
        if self.previous_raw_bits is None or self.previous_raw_bits.shape != (base_batch,):
            raise RuntimeError("relative1 decoder state is not initialized")
        byte_groups, self.previous_raw_bits = relative1_bits_to_bytes(
            innovation_bits, self.previous_raw_bits
        )
        byte_steps = byte_groups.shape[1]
        if self.last_signatures.shape[0] != base_batch:
            raise ValueError("provider signature batch mismatch")
        transitions = np.zeros(
            (base_batch, byte_steps, len(DEFAULT_FUTURE_OFFSETS), self.memory.latent_dim),
            dtype=np.float32,
        )
        confidence = np.zeros((base_batch, byte_steps), dtype=np.float32)
        support_sequence = np.zeros((base_batch, byte_steps), dtype=np.float32)
        ess_sequence = np.zeros((base_batch, byte_steps), dtype=np.float32)
        horizon_counts_sequence = np.zeros((base_batch, byte_steps, 3), dtype=np.float32)
        boundary_signatures = self.last_signatures.copy()
        # Reassemble native bit-position bank inputs in chronological order.
        chronological_inputs = bank_input.reshape(
            base_batch, lanes, lane_steps, width
        ).permute(0, 2, 1, 3).reshape(base_batch, total_bits, width)
        last_bit_inputs = chronological_inputs.reshape(
            base_batch, byte_steps, 8, width
        )[:, :, -1, :]
        live_boundary_signatures = self.adapter.query_signature(
            last_bit_inputs
        ).detach().float().cpu().numpy()
        for b in range(base_batch):
            history = list(self.history[b])
            query_signature = boundary_signatures[b]
            for t in range(byte_steps):
                # Query using only completed bytes and the previous boundary
                # state. The current byte is appended only after retrieval.
                context = np.asarray(history[-16:], dtype=np.uint8)
                if len(context) >= 8:
                    before = (
                        int(self.offsets[b]) + (t if self.advance_offsets else 0)
                        if self.training else len(self.memory.raw)
                    )
                    evidence = self.memory.retrieve(
                        context, query_signature, before=before
                    )
                    transitions[b, t] = evidence.transitions
                    confidence[b, t] = evidence.confidence
                    support_sequence[b, t] = evidence.support
                    ess_sequence[b, t] = evidence.effective_support
                    horizon_counts_sequence[b, t] = evidence.horizon_counts
                history.append(int(byte_groups[b, t]))
                query_signature = live_boundary_signatures[b, t]
            self.history[b] = history[-16:]
            boundary_signatures[b] = query_signature
        self.last_signatures = boundary_signatures
        if self.training:
            if self.advance_offsets:
                # Advance the persistent absolute origin as well as the
                # within-chunk cursor. Without this, every new chunk restarts
                # its JEPA retrieval cutoff at the first chunk's origin.
                self.offsets = self.offsets + byte_steps
            self.next_offsets = self.offsets.copy()
        # Preserve a chronological byte-level view for the outer
        # champion-arbitration sidecar. The native bank adapter below still
        # receives the original phase-lane layout.
        self.last_transition_sequence = transitions.copy()
        self.last_confidence_sequence = confidence.copy()
        self.last_support_sequence = support_sequence.copy()
        self.last_ess_sequence = ess_sequence.copy()
        self.last_horizon_counts_sequence = horizon_counts_sequence.copy()
        bit_transitions = np.repeat(transitions, 8, axis=1)
        bit_confidence = np.repeat(confidence, 8, axis=1)
        # Return to the native phase-lane layout expected by the bank hook.
        lane_transitions = bit_transitions.reshape(
            base_batch, lane_steps, lanes, len(DEFAULT_FUTURE_OFFSETS),
            self.memory.latent_dim
        ).transpose(0, 2, 1, 3, 4).reshape(
            lane_rows, lane_steps, len(DEFAULT_FUTURE_OFFSETS), self.memory.latent_dim
        )
        lane_confidence = bit_confidence.reshape(
            base_batch, lane_steps, lanes
        ).transpose(0, 2, 1).reshape(lane_rows, lane_steps)
        return (
            torch.from_numpy(lane_transitions).to(device=bank_input.device, dtype=bank_input.dtype),
            torch.from_numpy(lane_confidence).to(device=bank_input.device, dtype=bank_input.dtype),
        )


def operator_check() -> None:
    # Repeated 17-byte records produce exact 8/12/16-byte matches.
    from transport365 import Transport

    motif = np.frombuffer(b"0123456789abcdef", dtype=np.uint8)
    raw = np.tile(np.concatenate((motif, np.frombuffer(b"X", dtype=np.uint8))), 80)
    transport = Transport(raw)
    latent = np.arange(len(raw) + 1, dtype=np.float32)[:, None] * (
        np.arange(1, 9, dtype=np.float32)[None, :] * 1e-3
    )
    memory = TransportJEPAIndex(
        transport, latent, max_candidates=128, independence_gap=16,
        future_offsets=DEFAULT_FUTURE_OFFSETS,
    )
    before = len(raw) - 2
    context = raw[before - 16:before]
    verified = memory.verify_suffixes(context, before=before)
    assert verified.horizon_counts[0] > 0
    assert verified.horizon_counts[2] > 0
    sampled_positions, sampled_extra = memory._sample(verified)
    assert len(sampled_positions) == len(np.unique(
        sampled_positions // memory.independence_gap
    ))
    assert sampled_extra.max() == verified.extra_bytes.max()
    byte_law = memory.byte_evidence(context, before=before)
    assert int(byte_law.counts.sum()) == len(verified.positions)
    assert np.all(byte_law.sampled_counts <= byte_law.counts)
    assert np.isfinite(byte_law.probabilities).all()
    assert np.allclose(byte_law.probabilities.sum(-1), 1.0, atol=1e-8)
    evidence = memory.retrieve(context, latent[before], before=before)
    assert evidence.support > 0
    assert evidence.support == len(np.unique(
        evidence.candidate_positions // memory.independence_gap
    ))
    assert evidence.transitions.shape == (4, 8)
    assert np.isfinite(evidence.transitions).all()
    assert np.all(evidence.candidate_positions + memory.max_future < before)
    # Future table mutations cannot affect a query whose retrieved futures
    # are all strictly in the past.
    altered = latent.copy()
    altered[before:] += 1000.0
    other = TransportJEPAIndex(
        transport, altered, max_candidates=128, independence_gap=16,
        future_offsets=DEFAULT_FUTURE_OFFSETS,
    ).retrieve(context, latent[before], before=before)
    assert np.allclose(evidence.transitions, other.transitions, atol=1e-7)
    unit_latent = latent / np.maximum(
        np.linalg.norm(latent, axis=1, keepdims=True), 1e-8
    )
    quantized = np.rint(np.clip(unit_latent, -1.0, 1.0) * 127.0).astype(np.int8)
    compact_memory = TransportJEPAIndex(
        transport, quantized, latent_scale=1.0 / 127.0,
        max_candidates=128, independence_gap=16,
    )
    compact_evidence = compact_memory.retrieve(
        context, unit_latent[before], before=before
    )
    assert compact_evidence.support > 0
    assert np.isfinite(compact_evidence.transitions).all()

    byte_fusion = TransportByteFusion()
    native_logp = torch.log_softmax(torch.randn(2, 5, 2), -1)
    transport_features = torch.randn(2, 5, 3, 3)
    transport_features[..., 1] = 0.2
    identity_logp, _ = byte_fusion(native_logp, transport_features)
    assert torch.equal(identity_logp, native_logp)
    with torch.no_grad():
        byte_fusion.gain_logit.fill_(0.2)
    fused_logp, fusion_diag = byte_fusion(native_logp, transport_features)
    (-fused_logp[..., 1].mean()).backward()
    assert byte_fusion.gain_logit.grad is not None
    assert torch.isfinite(byte_fusion.gain_logit.grad)
    assert float(fusion_diag["mean_confidence"]) > 0.0

    adapter = TransportJEPAAdapter(8)
    bank = torch.randn(2, 5, 8, requires_grad=True)
    transitions = torch.randn(2, 5, 4, 8)
    confidence = torch.ones(2, 5)
    out, _ = adapter(bank, transitions, confidence)
    assert torch.equal(out, bank)
    with torch.no_grad():
        adapter.gain_logit.fill_(0.25)
    out, diag = adapter(bank, transitions, confidence)
    out.square().mean().backward()
    assert adapter.gain_logit.grad is not None and torch.isfinite(adapter.gain_logit.grad)
    assert adapter.projection.weight.grad is not None
    assert torch.isfinite(adapter.projection.weight.grad).all()
    assert bank.grad is not None and torch.isfinite(bank.grad).all()
    assert float(diag["update_rms"]) > 0.0
    # A retrieved transition can be exactly zero (no useful forecast). The
    # bounded RMS path must remain differentiable and finite at that boundary.
    zero_adapter = TransportJEPAAdapter(8)
    with torch.no_grad():
        zero_adapter.gain_logit.fill_(0.25)
    zero_bank = torch.randn(2, 5, 8, requires_grad=True)
    zero_transitions = torch.zeros(2, 5, 4, 8)
    zero_out, _ = zero_adapter(zero_bank, zero_transitions, torch.ones(2, 5))
    zero_out.square().mean().backward()
    assert zero_adapter.projection.weight.grad is not None
    assert torch.isfinite(zero_adapter.projection.weight.grad).all()
    assert zero_adapter.gain_logit.grad is not None
    assert torch.isfinite(zero_adapter.gain_logit.grad)
    codec = TransportJEPAAdapter(4, bank_dim=8, signature_seed=38101)
    signature = codec.query_signature(torch.randn(2, 5, 8))
    assert signature.shape == (2, 5, 4)
    assert torch.allclose(signature.norm(dim=-1), torch.ones(2, 5), atol=2e-6)

    # Stateful provider must be invariant to chunk boundaries and future bytes.
    provider_adapter = TransportJEPAAdapter(8)
    provider_memory = TransportJEPAIndex(
        transport, unit_latent, max_candidates=128, independence_gap=16,
    )
    full_provider = TransportJEPAEvidenceProvider(provider_memory, provider_adapter)
    full_provider.begin_training_chunk([100])
    raw_bit_block = np.unpackbits(raw[100:116]).astype(np.uint8)
    relative_bit_block = raw_bit_block.copy()
    relative_bit_block[1:] ^= raw_bit_block[:-1]
    group_block = torch.from_numpy(relative_bit_block[None, :].astype(np.int64))
    latent_block = torch.from_numpy(unit_latent[101:117].copy())[None, :, :].repeat_interleave(8, dim=1)
    full_trans, full_conf = full_provider(1, latent_block, group_block)
    assert full_provider.history[0] == raw[100:116].tolist()
    assert int(full_provider.previous_raw_bits[0]) == (int(raw[115]) & 1)
    split_provider = TransportJEPAEvidenceProvider(provider_memory, provider_adapter)
    split_provider.begin_training_chunk([100])
    left_trans, left_conf = split_provider(
        1, latent_block[:, :64], group_block[:, :64]
    )
    # A checkpoint/resume must preserve both raw context and the live native
    # boundary signature, not reseed from the frozen parent memory.
    resumed_provider = TransportJEPAEvidenceProvider(provider_memory, provider_adapter)
    resumed_provider.load_state_dict(split_provider.state_dict())
    resumed_provider.begin_training_chunk([108])
    right_trans, right_conf = resumed_provider(
        1, latent_block[:, 64:], group_block[:, 64:]
    )
    assert torch.equal(full_trans, torch.cat((left_trans, right_trans), 1))
    assert torch.equal(full_conf, torch.cat((left_conf, right_conf), 1))
    altered_provider = TransportJEPAEvidenceProvider(provider_memory, provider_adapter)
    altered_provider.begin_training_chunk([100])
    altered_groups = group_block.clone()
    altered_groups[:, 80:] ^= 1
    altered_trans, altered_conf = altered_provider(
        1, latent_block, altered_groups
    )
    assert torch.equal(full_trans[:, :80], altered_trans[:, :80])
    assert torch.equal(full_conf[:, :80], altered_conf[:, :80])
    # Altering any bit inside the current byte must not alter that byte's
    # forecast: the query uses the previous byte boundary only.
    same_byte_provider = TransportJEPAEvidenceProvider(provider_memory, provider_adapter)
    same_byte_provider.begin_training_chunk([100])
    same_byte_groups = group_block.clone()
    same_byte_groups[:, :8] ^= 1
    same_byte_trans, _ = same_byte_provider(1, latent_block, same_byte_groups)
    assert torch.equal(full_trans[:, :8], same_byte_trans[:, :8])
    assert float(full_conf.max()) > 0.0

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
    handles = install_bank_transition_hooks(core, hook_adapter, provider, bank_indices=(1,))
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
          evidence.confidence, "HORIZON_COUNTS", verified.horizon_counts.tolist(), "BYTE_SHELL_COUNTS", byte_law.counts.tolist(),
          flush=True)


if __name__ == "__main__":
    operator_check()
