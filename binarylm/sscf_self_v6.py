"""SSCF v6 self-extension: persistent self-state, self-model, episodic memory and bounded online plasticity.

This module is a zero-initialized extension of the verified v5
``SSCFUnifiedExternalByteSystem``.  With the default initialization
(``self_gate == 0`` and zero fast plasticity) the v6 model reproduces the
v5 bit-first predictions *exactly*; all new pathways are gated so that
training from the promoted checkpoint can activate them without an
initial Wiki regression.

Design (A + C, zero-init extension):
  * self-state core      : causal recurrent workspace ``h_t`` over byte-level
                           summaries of the bit-first router and experts.
  * self-model head      : predicts its own next workspace state and
                           meta-cognitive confidence/error signals.
  * episodic memory      : persistent gated read/write memory slots stored in
                           the checkpoint and carried/committed across streams.
  * bounded plasticity   : low-norm fast-weight delta updated online from
                           observed bits (autonomous test-time adaptation).
  * self-conditioned head: additive per-bit logit modulation multiplied by a
                           learnable scalar gate initialized to 0.

The module deliberately avoids claiming sentience; "self" here means a
functional, checkpointed, causally-updated self-model and adaptive workspace.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_SELF_V6_CONFIG: Dict[str, Any] = {
    "version": 6,
    "enabled": True,
    "d_self": 128,
    "memory_slots": 64,
    "fast_rank": 4,
    "fast_lr": 0.05,
    "fast_decay": 0.995,
    "fast_max_norm": 8.0,
    "gate_init": 0.0,
    "write_gate_init": 0.0,
    "self_model_weight": 0.05,
    "read_temperature": 0.20,
    "expert_embed_dim": 16,
    "max_experts": 16,
    "memory2_slots": 32,
    "reliability_decay": 0.95,
    "reasoning_steps": 0,
}


def validate_self_v6_config(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = json.loads(json.dumps(DEFAULT_SELF_V6_CONFIG))
    if cfg:
        out.update({k: v for k, v in cfg.items() if k in DEFAULT_SELF_V6_CONFIG})
    out["version"] = 6
    out["enabled"] = bool(out["enabled"])
    out["d_self"] = int(out["d_self"])
    out["memory_slots"] = int(out["memory_slots"])
    out["fast_rank"] = int(out["fast_rank"])
    out["expert_embed_dim"] = int(out["expert_embed_dim"])
    out["max_experts"] = int(out["max_experts"])
    out["memory2_slots"] = int(out["memory2_slots"])
    out["reliability_decay"] = float(out["reliability_decay"])
    out["reasoning_steps"] = int(out["reasoning_steps"])
    if not (0 <= out["reasoning_steps"] <= 8):
        raise ValueError("reasoning_steps must be between 0 and 8")
    if not (0.0 < out["reliability_decay"] < 1.0):
        raise ValueError("reliability_decay must be in (0,1)")
    if (out["d_self"] <= 0 or out["memory_slots"] <= 0 or out["fast_rank"] <= 0
            or out["expert_embed_dim"] <= 0 or out["max_experts"] <= 0 or out["memory2_slots"] <= 0):
        raise ValueError("d_self, memory_slots, fast_rank, expert_embed_dim, max_experts and memory2_slots must be positive")
    if float(out["fast_lr"]) < 0 or float(out["fast_max_norm"]) <= 0:
        raise ValueError("invalid plasticity hyperparameters")
    if float(out["read_temperature"]) <= 0:
        raise ValueError("read_temperature must be positive")
    return out


class SelfStateCore(nn.Module):
    """Causal gated recurrent self-state with a self-model prediction head."""

    def __init__(self, feat_dim: int, d_self: int):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.d_self = int(d_self)
        self.feat_proj = nn.Linear(feat_dim, d_self)
        self.gru_cell = nn.GRUCell(d_self, d_self)
        self.update_gate = nn.Linear(d_self, d_self)
        self.self_model_state = nn.Sequential(
            nn.Linear(d_self, d_self),
            nn.Tanh(),
            nn.Linear(d_self, d_self),
        )
        self.self_model_meta = nn.Sequential(
            nn.Linear(d_self, d_self // 2 if d_self >= 2 else d_self),
            nn.Tanh(),
            nn.Linear(d_self // 2 if d_self >= 2 else d_self, 4),
        )

    def initial_state(self, batch: int, device: torch.device, dtype: torch.dtype,
                      seed_state: Optional[torch.Tensor] = None) -> torch.Tensor:
        if seed_state is None:
            return torch.zeros(batch, self.d_self, device=device, dtype=dtype)
        s = seed_state.to(device=device, dtype=dtype)
        if s.ndim == 1:
            s = s.unsqueeze(0)
        return s.expand(batch, -1).clone()

    def step(self, feat: torch.Tensor, h: torch.Tensor,
             extra_x: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance the causal self-state.

        Returns (h_next, predicted_h_next, meta) where ``predicted_h_next`` and
        ``meta`` are purely self-supervised predictions from the previous state.
        """
        pred_h = self.self_model_state(h)
        meta = self.self_model_meta(h)
        x = self.feat_proj(feat)
        if extra_x is not None:
            x = x + extra_x
        cand = torch.tanh(self.gru_cell(x, h))
        gate = torch.sigmoid(self.update_gate(x + h))
        h_next = h + gate * (cand - h)
        return h_next, pred_h, meta


class EpisodicMemory(nn.Module):
    """Small persistent episodic memory bank with gated causal read/write."""

    def __init__(self, num_slots: int, d_self: int, read_temperature: float = 0.2,
                 write_gate_init: float = 0.0):
        super().__init__()
        self.num_slots = int(num_slots)
        self.d_self = int(d_self)
        self.read_temperature = float(read_temperature)
        self.keys = nn.Parameter(torch.randn(num_slots, d_self) * 0.02)
        self.values = nn.Parameter(torch.randn(num_slots, d_self) * 0.02)

    def initial_slots(self, device: torch.device, dtype: torch.dtype,
                      seed_slots: Optional[torch.Tensor] = None,
                      batch: Optional[int] = None) -> torch.Tensor:
        if seed_slots is None:
            base = self.values.to(device=device, dtype=dtype).clone()
        else:
            base = seed_slots.to(device=device, dtype=dtype).clone()
        if batch is not None and int(batch) > 1 and base.ndim == 2:
            return base.unsqueeze(0).expand(int(batch), -1, -1).clone()
        return base

    def read(self, h: torch.Tensor, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Read memory for batch h [B,d]; slots are [K,d] shared or [B,K,d] per-example."""
        q = F.normalize(h, dim=-1)
        k = F.normalize(self.keys.to(dtype=h.dtype), dim=-1)
        logits = (q @ k.t()) / max(self.read_temperature, 1e-6)
        attn = torch.softmax(logits, dim=-1)                 # [B,K]
        if slots.ndim == 2:
            read = attn @ slots.to(dtype=h.dtype)
        else:
            read = torch.einsum("bk,bkd->bd", attn, slots.to(dtype=h.dtype))
        return read, attn

    def write(self, h: torch.Tensor, slots: torch.Tensor, error_score: torch.Tensor) -> torch.Tensor:
        """Causally write/update one memory slot after observing a byte."""
        q = F.normalize(h, dim=-1)
        k = F.normalize(self.keys.to(dtype=h.dtype), dim=-1)
        logits = (q @ k.t()) / max(self.read_temperature, 1e-6)
        attn = torch.softmax(logits, dim=-1)                 # [B,K]
        # strength rises with surprise/error; memory stores self-state snapshots
        strength = (0.05 + 0.95 * torch.clamp(error_score, 0.0, 2.0)).unsqueeze(-1)   # [B,1]
        value = h                                                # [B,d]
        if slots.ndim == 2:
            delta = torch.einsum("bk,bd->kd", attn, value * strength)
            norm = delta.norm()
            delta = delta * torch.clamp(1.0 / (norm + 1e-6), max=1.0)
            return slots + delta
        delta = attn.unsqueeze(-1) * (value * strength).unsqueeze(1)   # [B,K,d]
        norm = delta.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        delta = delta * torch.clamp(1.0 / norm, max=1.0)
        return slots + delta


class BoundedFastPlasticity(nn.Module):
    """Zero-initialized fast-weight state updated online from observed bit errors."""

    def __init__(self, feat_dim: int, bit_dim: int = 8, rank: int = 4,
                 lr: float = 0.05, decay: float = 0.995, max_norm: float = 8.0):
        super().__init__()
        self.feat_dim = int(feat_dim)
        self.bit_dim = int(bit_dim)
        self.rank = int(rank)
        self.lr = float(lr)
        self.decay = float(decay)
        self.max_norm = float(max_norm)
        # persistent base projection (slow); zero-init fast state lives in buffers/state
        self.slow_proj = nn.Linear(feat_dim, bit_dim)
        nn.init.zeros_(self.slow_proj.weight)
        nn.init.zeros_(self.slow_proj.bias)
        self.gain = nn.Parameter(torch.zeros(1))

    def initial_fast(self, batch: int, device: torch.device, dtype: torch.dtype,
                     seed_fast: Optional[torch.Tensor] = None) -> torch.Tensor:
        if seed_fast is None:
            return torch.zeros(batch, self.feat_dim, self.bit_dim, device=device, dtype=dtype)
        s = seed_fast.to(device=device, dtype=dtype)
        if s.ndim == 2:
            s = s.unsqueeze(0)
        return s.expand(batch, -1, -1).clone()

    def delta(self, feat: torch.Tensor, fast: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bf,bfk->bk", feat, fast)

    @torch.no_grad()
    def update_fast(self, fast: torch.Tensor, feat: torch.Tensor,
                    bit_error: torch.Tensor) -> torch.Tensor:
        """Bounded online update from observed (p - y) bit error."""
        # normalize/scale gently; keep rows bounded
        step = self.lr * torch.einsum("bf,bk->bfk", feat, bit_error)
        new_fast = self.decay * fast - step
        norm = new_fast.flatten(1).norm(dim=1).clamp_min(1e-8)
        scale = torch.clamp(self.max_norm / norm, max=1.0)
        return new_fast * scale[:, None, None]

    def modulation(self, feat: torch.Tensor, fast: torch.Tensor) -> torch.Tensor:
        slow = self.slow_proj(feat)
        if feat.ndim == 3:
            # feat [B, M, F]: each row M uses the shared prior-byte fast state.
            delta = torch.einsum("bmf,bfk->bmk", feat, fast)
        else:
            delta = self.delta(feat, fast)
        return self.gain * (slow + delta)


class CausalCountMemory:
    """Domain-agnostic causal suffix/n-gram count memory feeder (no corpus index).

    Works on any byte stream (Wiki, web, code, math, chat); tables are updated
    only after predicting each byte.  Returns bit logits [T,8] (MSB-first)
    computed from the longest matching suffix context, smoothed with beta.
    Can be kept across calls for an evolving in-stream memory or reset per chunk.
    """

    def __init__(self, orders=(0, 1, 2, 3, 4, 5, 6, 8), beta: float = 0.25,
                 reset_on_zero: bool = True, max_entries_per_order: int = 200000):
        self.orders = tuple(int(o) for o in orders)
        self.beta = float(beta)
        self.reset_on_zero = bool(reset_on_zero)
        self.max_entries_per_order = int(max_entries_per_order)
        self.reset()

    def reset(self):
        self.tables = {L: {} for L in self.orders}

    def _lookup(self, seg_arr, i):
        for L in sorted(self.orders, reverse=True):
            if L > i:
                continue
            key = b"" if L == 0 else seg_arr[i - L:i].tobytes()
            d = self.tables[L].get(key)
            if d:
                return L, key, d
        return None, None, None

    def _bit_logits_from_counts(self, counts: dict, y: int):
        hist = np.zeros(256, dtype=np.float64)
        for b, c in counts.items():
            hist[int(b)] = float(c)
        cum = np.zeros(257, dtype=np.float64)
        np.cumsum(hist, out=cum[1:])
        out = np.zeros(8, dtype=np.float32)
        prefix = 0
        beta = self.beta
        for bit in range(8):
            width = 1 << (8 - bit)
            lo = prefix * width
            mid = lo + (width >> 1)
            hi = lo + width
            m0 = cum[mid] - cum[lo]
            m1 = cum[hi] - cum[mid]
            p1 = min(1.0 - 1e-7, max(1e-7, (m1 + beta) / (m0 + m1 + 2.0 * beta)))
            out[bit] = float(np.clip(math.log(p1 / (1.0 - p1)), -8.0, 8.0))
            prefix = (prefix << 1) | ((int(y) >> (7 - bit)) & 1)
        return out

    def forward_bits(self, seg_bytes, update: bool = True) -> np.ndarray:
        seg = np.asarray(seg_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        out = np.zeros((T, 8), dtype=np.float32)
        for i in range(T):
            y = int(seg[i])
            if self.reset_on_zero and y == 0:
                if self.reset_on_zero:
                    self.reset()
                continue
            L, key, counts = self._lookup(seg, i)
            if counts:
                out[i] = self._bit_logits_from_counts(counts, y)
            if update:
                for order in self.orders:
                    if order > i:
                        continue
                    k = b"" if order == 0 else seg[i - order:i].tobytes()
                    tab = self.tables[order]
                    d = tab.get(k)
                    if d is None:
                        if len(tab) < self.max_entries_per_order:
                            tab[k] = {y: 1}
                    else:
                        if y in d:
                            d[y] += 1
                        elif len(d) < 256:
                            d[y] = 1
        return out


class AssociativeMemoryV2(nn.Module):
    """Learned differentiable associative memory (general-purpose episodic memory)."""

    def __init__(self, num_slots: int, d_self: int, read_temperature: float = 0.2):
        super().__init__()
        self.num_slots = int(num_slots)
        self.d_self = int(d_self)
        self.read_temperature = float(read_temperature)
        self.keys = nn.Parameter(torch.randn(num_slots, d_self) * 0.02)
        self.values = nn.Parameter(torch.randn(num_slots, d_self) * 0.02)
        self.q_proj = nn.Linear(d_self, d_self, bias=False)
        self.k_proj = nn.Linear(d_self, d_self, bias=False)
        self.v_proj = nn.Linear(d_self, d_self, bias=False)
        self.write_logit = nn.Parameter(torch.tensor(-1.0))

    def initial_slots(self, device: torch.device, dtype: torch.dtype,
                      seed_slots: Optional[torch.Tensor] = None,
                      batch: Optional[int] = None) -> torch.Tensor:
        if seed_slots is None:
            base = self.values.to(device=device, dtype=dtype).clone()
        else:
            base = seed_slots.to(device=device, dtype=dtype).clone()
        if batch is not None and int(batch) > 1 and base.ndim == 2:
            return base.unsqueeze(0).expand(int(batch), -1, -1).clone()
        return base

    def _similarity(self, q: torch.Tensor) -> torch.Tensor:
        qn = F.normalize(self.q_proj(q), dim=-1)
        kn = F.normalize(self.k_proj(self.keys.to(dtype=q.dtype)), dim=-1)
        return (qn @ kn.t()) / max(self.read_temperature, 1e-6)

    def read(self, q: torch.Tensor, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        attn = torch.softmax(self._similarity(q), dim=-1)
        if slots.ndim == 2:
            read = attn @ slots.to(dtype=q.dtype)
        else:
            read = torch.einsum("bk,bkd->bd", attn, slots.to(dtype=q.dtype))
        return read, attn

    def write(self, q: torch.Tensor, slots: torch.Tensor, error_score: torch.Tensor) -> torch.Tensor:
        attn = torch.softmax(self._similarity(q), dim=-1)
        value = self.v_proj(q)
        strength = torch.sigmoid(self.write_logit) * (0.05 + 0.95 * torch.clamp(error_score, 0.0, 2.0)).unsqueeze(-1)
        if slots.ndim == 2:
            delta = torch.einsum("bk,bd->kd", attn, value * strength)
            norm = delta.norm()
            delta = delta * torch.clamp(1.0 / (norm + 1e-6), max=1.0)
            return slots + delta
        delta = attn.unsqueeze(-1) * (value * strength).unsqueeze(1)
        norm = delta.norm(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        delta = delta * torch.clamp(1.0 / norm, max=1.0)
        return slots + delta


class SelfExtension(nn.Module):
    """Byte-level causal self-extension over bit-first v5 predictions.

    Inputs are bit logits already aligned as ``[batch, n_bytes, 8]`` where the
    last dimension is the MSB-first bit order.  The zero-initialized scalar
    ``self_gate`` multiplies the learned self-conditioned bit residual, so at
    initialization the module returns ``router_bits`` unchanged.
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.cfg = validate_self_v6_config(cfg)
        d = self.cfg["d_self"]
        # router bits (8) + expert mean (8) + expert std (8) + expert range (8) + summary (4)
        self.feat_dim = 8 * 4 + 4 + 8  # router/mean/std/range + scalar summaries + observed-bit features
        self.core = SelfStateCore(self.feat_dim, d)
        self.memory = EpisodicMemory(
            self.cfg["memory_slots"], d,
            read_temperature=float(self.cfg["read_temperature"]),
            write_gate_init=float(self.cfg["write_gate_init"]),
        )
        self.plasticity = BoundedFastPlasticity(
            self.feat_dim, bit_dim=8, rank=int(self.cfg["fast_rank"]),
            lr=float(self.cfg["fast_lr"]), decay=float(self.cfg["fast_decay"]),
            max_norm=float(self.cfg["fast_max_norm"]),
        )
        self.mod_head = nn.Sequential(
            nn.Linear(d * 2 + 8, d),
            nn.Tanh(),
            nn.Linear(d, 8),
        )
        # Optional latent reasoning/scratchpad recurrence: extra causal latent
        # steps per byte computed solely from the prior-byte summary before
        # emitting byte bits.  Default 0 keeps legacy forward unchanged.
        self.reasoning_steps = int(self.cfg["reasoning_steps"])
        self.scratch_in = nn.Linear(12, d)
        self.scratch_gru = nn.GRUCell(d, d)
        self.scratch_norm = nn.LayerNorm(d)
        # v6.1 richer expert-identity / learned associative-memory branch.
        # Every new output projection is zero-initialized so legacy v6 payloads
        # (missing these keys) still reproduce their outputs exactly.
        self.ed = int(self.cfg["expert_embed_dim"])
        self.max_experts = int(self.cfg["max_experts"])
        # base expert context (ed+24) + reliability-weighted bits (8) + 2 reliability scalars
        self.ctx_dim = self.ed + 34
        self.expert_encoder = nn.Sequential(
            nn.Linear(16, max(16, self.ed * 2)),
            nn.Tanh(),
            nn.Linear(max(16, self.ed * 2), self.ed),
        )
        self.expert_pos = nn.Parameter(torch.randn(self.max_experts, self.ed) * 0.02)
        self.expert_attn = nn.Linear(self.ed + 8, 1)
        self.v2_core = nn.Linear(self.ctx_dim, d)
        self.v2_h = nn.Linear(self.ctx_dim, d)
        self.v2_direct = nn.Linear(self.ctx_dim, 8)
        for lin in (self.v2_core, self.v2_h, self.v2_direct):
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
        self.memory2 = AssociativeMemoryV2(
            int(self.cfg["memory2_slots"]), d,
            read_temperature=float(self.cfg["read_temperature"]))
        self.v2_mem_mod = nn.Linear(d, 8)
        nn.init.zeros_(self.v2_mem_mod.weight); nn.init.zeros_(self.v2_mem_mod.bias)
        # Keep mod_head non-zero (small random init); self_gate=0 alone guarantees
        # exact v5 predictions at init while giving a non-zero gradient to the gate.
        self.self_gate = nn.Parameter(torch.tensor(float(self.cfg["gate_init"])))
        # persistent state buffers (saved in checkpoints)
        self.register_buffer("persistent_h", torch.zeros(d))
        self.register_buffer("persistent_memory", self.memory.values.detach().clone())
        self.register_buffer("persistent_memory2", self.memory2.values.detach().clone())
        self.register_buffer("persistent_rel", torch.zeros(self.max_experts, 8))
        self.register_buffer("persistent_fast", torch.zeros(self.feat_dim, 8))

    @torch.no_grad()
    def reset_persistent(self) -> None:
        self.persistent_h.zero_()
        self.persistent_memory.copy_(self.memory.values.detach())
        self.persistent_memory2.copy_(self.memory2.values.detach())
        self.persistent_rel.zero_()
        self.persistent_fast.zero_()

    @torch.no_grad()
    def sync_persistent_memory_from_parameters(self) -> None:
        """Seed persistent memory slots from current learned memory values (deployment-consistent)."""
        self.persistent_memory.copy_(self.memory.values.detach().to(self.persistent_memory.dtype))
        self.persistent_memory2.copy_(self.memory2.values.detach().to(self.persistent_memory2.dtype))

    def initial_state(self, batch: int, device: torch.device, dtype: torch.dtype,
                      use_persistent: bool = True) -> Dict[str, torch.Tensor]:
        h = self.core.initial_state(batch, device, dtype,
                                    seed_state=self.persistent_h if use_persistent else None)
        mem = self.memory.initial_slots(device, dtype,
                                        seed_slots=self.persistent_memory if use_persistent else None,
                                        batch=batch)
        mem2 = self.memory2.initial_slots(device, dtype,
                                          seed_slots=self.persistent_memory2 if use_persistent else None,
                                          batch=batch)
        rel = (self.persistent_rel.to(device=device, dtype=dtype).unsqueeze(0).expand(batch, -1, -1).clone()
               if use_persistent else torch.zeros(batch, self.max_experts, 8, device=device, dtype=dtype))
        fast = self.plasticity.initial_fast(batch, device, dtype,
                                            seed_fast=self.persistent_fast if use_persistent else None)
        return {"h": h, "memory": mem, "memory2": mem2, "rel": rel, "fast": fast}

    @torch.no_grad()
    def commit_persistent(self, state: Dict[str, torch.Tensor]) -> None:
        if state["h"].shape[0] > 0:
            self.persistent_h.copy_(state["h"][0].detach().to(self.persistent_h.dtype))
        mem = state["memory"].detach()
        if mem.ndim == 3:
            mem = mem[0]
        self.persistent_memory.copy_(mem.to(self.persistent_memory.dtype))
        if "memory2" in state:
            mem2 = state["memory2"].detach()
            if mem2.ndim == 3:
                mem2 = mem2[0]
            self.persistent_memory2.copy_(mem2.to(self.persistent_memory2.dtype))
        if "rel" in state:
            self.persistent_rel.copy_(state["rel"][0].detach().to(self.persistent_rel.dtype))
        if state["fast"].shape[0] > 0:
            self.persistent_fast.copy_(state["fast"][0].detach().to(self.persistent_fast.dtype))

    def _byte_features(self, router_bits: torch.Tensor, expert_bits: torch.Tensor,
                       last_obs: torch.Tensor) -> torch.Tensor:
        """Build causal per-byte feature vector [B,F] from current experts + prior observation summary."""
        e_mean = expert_bits.mean(dim=1)                  # [B,8]
        e_std = expert_bits.std(dim=1, unbiased=False)    # [B,8]
        e_range = expert_bits.amax(dim=1) - expert_bits.amin(dim=1)
        summary = torch.stack([
            last_obs[:, 0], last_obs[:, 1], last_obs[:, 2], last_obs[:, 3]
        ], dim=-1)                                        # [B,4] error/confidence summaries
        # last_obs[:, 4:12] are previous observed bits
        prev_bits = last_obs[:, 4:12]
        return torch.cat([router_bits, e_mean, e_std, e_range, summary, prev_bits], dim=-1)

    def _latent_reason(self, h: torch.Tensor, last_obs: torch.Tensor) -> torch.Tensor:
        """Strictly causal latent scratchpad steps over prior-byte summary."""
        if self.reasoning_steps <= 0:
            return h
        x = torch.tanh(self.scratch_in(last_obs.to(dtype=h.dtype)))
        for _ in range(self.reasoning_steps):
            h = h + self.scratch_norm(self.scratch_gru(x, h))
        return h

    def forward_bits(self, router_bits: torch.Tensor, expert_bits: torch.Tensor,
                     y_bits: Optional[torch.Tensor] = None,
                     state: Optional[Dict[str, torch.Tensor]] = None,
                     use_persistent: bool = True,
                     detach_every: int = 0,
                     materialize_scalars: bool = True) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Apply the strictly causal bit-wise self-extension to bit logits.

        Causality is enforced both across bytes and within each byte: for bit
        ``b`` of byte ``t``, every router/expert-derived feature is prefix-
        masked to bit positions ``<= b``, so conditional-bit logits for later
        bits (which depend on observed earlier prefix bits of the target byte)
        can never leak into earlier bit predictions.  Observed bits ``y_bits``
        only update state after the full byte has been predicted.

        Parameters
        ----------
        router_bits : [B,T,8] bit logits of the v5 router.
        expert_bits : [B,E,T,8] bit logits of frozen/previous experts.
        y_bits      : optional [B,T,8] observed bits in {0,1}, used only after
                      predicting each byte (strictly causal).
        state       : optional recurrent state from a previous call.
        """
        if router_bits.ndim != 3 or router_bits.shape[-1] != 8:
            raise ValueError("router_bits must have shape [B,T,8]")
        if expert_bits.ndim != 4 or expert_bits.shape[-1] != 8:
            raise ValueError("expert_bits must have shape [B,E,T,8]")
        B, T, _ = router_bits.shape
        if expert_bits.shape[0] != B or expert_bits.shape[2] != T:
            raise ValueError("expert_bits shape mismatch")
        dev, dtype = router_bits.device, router_bits.dtype
        if state is None:
            state = self.initial_state(B, dev, dtype, use_persistent=use_persistent)
        h, mem, fast = state["h"], state["memory"], state["fast"]
        mem2 = state.get("memory2")
        if mem2 is None:
            mem2 = self.memory2.initial_slots(dev, dtype, seed_slots=None, batch=B)
        rel = state.get("rel")
        if rel is None:
            rel = torch.zeros(B, self.max_experts, 8, device=dev, dtype=dtype)
        E_use = min(int(expert_bits.shape[1]), int(self.max_experts))
        eb_use = expert_bits[:, :E_use]
        # Prefix masks: row b permits only bit dimensions 0..b.  Every static
        # feature/context for output bit b is built from its own masked input.
        prefix_matrix = torch.tril(torch.ones(8, 8, device=dev, dtype=dtype))
        static_by_bit = []
        ctx_base_by_bit = []
        for b in range(8):
            mask = prefix_matrix[b].view(1, 1, 8)   # [1,1,8]
            rb_m = router_bits * mask              # [B,T,8]
            eb_m = eb_use * mask.view(1, 1, 1, 8)  # [B,E,T,8]
            e_mean = eb_m.mean(dim=1)
            e_std = eb_m.std(dim=1, unbiased=False)
            e_range = eb_m.amax(dim=1) - eb_m.amin(dim=1)
            static_by_bit.append(torch.cat([rb_m, e_mean, e_std, e_range], dim=-1))
            eb_diff = eb_m - rb_m.unsqueeze(1)
            enc_in = torch.cat([eb_m, eb_diff], dim=-1)
            emb = self.expert_encoder(enc_in) + self.expert_pos[:E_use].view(1, E_use, 1, self.ed)
            score = self.expert_attn(torch.cat([
                emb, rb_m.unsqueeze(1).expand(-1, E_use, -1, -1)
            ], dim=-1)).squeeze(-1)
            attn_e = torch.softmax(score, dim=1)
            pooled = (attn_e.unsqueeze(-1) * emb).sum(dim=1)
            e_max = eb_m.amax(dim=1)
            e_min = eb_m.amin(dim=1)
            e_absdiff = eb_diff.abs().mean(dim=1)
            ctx_base_by_bit.append(torch.cat([pooled, e_max, e_min, e_absdiff], dim=-1))
        static_feat = torch.stack(static_by_bit, dim=1)        # [B,8(bitpos),T,32]
        expert_ctx_base = torch.stack(ctx_base_by_bit, dim=1)  # [B,8,T,ed+24]
        rel_decay = float(self.cfg["reliability_decay"])
        # default observed summary: neutral zeros / previous bits unknown
        last_obs = torch.zeros(B, 12, device=dev, dtype=dtype)
        outs = []
        self_state_losses = []
        meta_losses = []
        mem_reads = []
        gate_val = self.self_gate
        diag_idx = torch.arange(8, device=dev)
        eight = 8
        for t in range(T):
            if self.reasoning_steps > 0:
                h = self._latent_reason(h, last_obs)
            rel_use = rel[:, :E_use, :]
            rel_mean = rel_use.mean(dim=-1)                  # [B,E] from prior bytes only
            rel_soft = torch.softmax(rel_mean, dim=1)
            rel_bits_all = (rel_soft.unsqueeze(-1) * eb_use[:, :, t, :]).sum(dim=1)  # [B,8]
            rel_bits_by_bit = rel_bits_all.unsqueeze(1) * prefix_matrix.unsqueeze(0)  # [B,8b,8]
            rel_max = rel_mean.amax(dim=1, keepdim=True)
            rel_wmax = rel_soft.amax(dim=1, keepdim=True)
            ctx_all = torch.cat([
                expert_ctx_base[:, :, t, :],
                rel_bits_by_bit,
                rel_max.unsqueeze(1).expand(-1, eight, -1),
                rel_wmax.unsqueeze(1).expand(-1, eight, -1),
            ], dim=-1)                                   # [B,8,ctx_dim]
            feat_all = torch.cat([
                static_feat[:, :, t, :],
                last_obs.unsqueeze(1).expand(-1, eight, -1),
            ], dim=-1)                                   # [B,8,44]
            feat_full = feat_all[:, 7, :]
            ctx_full = ctx_all[:, 7, :]
            # Self-model predicts from the state before this byte; h_next is used
            # only after the full byte has been predicted (for the next byte).
            h_next, pred_h, meta = self.core.step(feat_full, h, extra_x=self.v2_core(ctx_full))
            mem_read, attn = self.memory.read(h, mem)
            mem2_read, attn2 = self.memory2.read(h, mem2)
            h_mod_all = h.unsqueeze(1).expand(-1, eight, -1) + self.v2_h(ctx_all)
            mem_read_all = mem_read.unsqueeze(1).expand(-1, eight, -1)
            mod_all = self.mod_head(torch.cat([h_mod_all, mem_read_all, feat_all[:, :, -8:]], dim=-1))
            mod_all = mod_all + self.plasticity.modulation(feat_all, fast)
            mod_all = (mod_all + self.v2_direct(ctx_all) +
                       self.v2_mem_mod(mem2_read).unsqueeze(1).expand(-1, eight, -1))
            # Row b / output bit b of mod_all depends only on prefix bits 0..b.
            mod_byte = mod_all[:, diag_idx, diag_idx]    # [B,8]
            out_t = router_bits[:, t, :] + gate_val * mod_byte
            outs.append(out_t)
            # online observation update (causal: affects only t+1 onward)
            if y_bits is not None:
                y_t = y_bits[:, t, :].to(dtype=dtype)
                with torch.no_grad():
                    prob = torch.sigmoid(out_t.detach())
                    err = prob - y_t
                    bce_bits = -(y_t * torch.log(prob.clamp_min(1e-6)) +
                                 (1.0 - y_t) * torch.log((1.0 - prob).clamp_min(1e-6))) / math.log(2.0)
                    mean_err = err.abs().mean(dim=-1, keepdim=True)
                    mean_bce = bce_bits.mean(dim=-1, keepdim=True).clamp(0.0, 8.0) / 8.0
                    acc = (1.0 - mean_err).clamp(0.0, 1.0)
                    conf = prob.mean(dim=-1, keepdim=True)
                    fast = self.plasticity.update_fast(fast, feat_full.detach(), err)
                    err_score = mean_bce.squeeze(-1)
                    mem = self.memory.write(h.detach(), mem, err_score)
                    bce_e = F.binary_cross_entropy_with_logits(
                        eb_use[:, :, t, :].detach(), y_t.unsqueeze(1).expand(-1, E_use, -1),
                        reduction="none")
                    ll_e = -bce_e / math.log(2.0)
                    centered = ll_e - ll_e.mean(dim=1, keepdim=True)
                    rel_update = rel[:, :E_use, :] * rel_decay + (1.0 - rel_decay) * centered
                    if E_use < self.max_experts:
                        rel = torch.cat([rel_update, rel[:, E_use:, :]], dim=1)
                    else:
                        rel = rel_update
                    new_last = torch.cat([mean_err, mean_bce, acc, conf, y_t], dim=-1)
                # learned episodic memory write (differentiable projection path)
                mem2 = self.memory2.write(h, mem2, err_score.detach())
                last_obs = new_last
                self_state_losses.append(F.mse_loss(pred_h, h_next.detach()))
                meta_target = torch.cat([mean_err, mean_bce, acc, conf], dim=-1).detach()
                meta_losses.append(F.mse_loss(meta, meta_target))
            else:
                with torch.no_grad():
                    fast = self.plasticity.update_fast(fast, feat_full.detach(),
                                                       torch.zeros(B, 8, device=dev, dtype=dtype))
                last_obs = torch.zeros(B, 12, device=dev, dtype=dtype)
                mem2 = self.memory2.write(h, mem2, torch.zeros(B, device=dev, dtype=dtype))
            h = h_next
            mem = mem.detach() if not self.training else mem
            mem2 = mem2.detach() if not self.training else mem2
            h = h.detach() if (detach_every and (t + 1) % detach_every == 0) else h
            if detach_every and (t + 1) % detach_every == 0:
                mem2 = mem2.detach()
            fast = fast.detach()
            mem_reads.append(mem_read)
        out = torch.stack(outs, dim=1)
        info: Dict[str, Any] = {
            "state": {"h": h, "memory": mem, "memory2": mem2, "rel": rel, "fast": fast},
            "self_model_loss": (torch.stack(self_state_losses).mean() if self_state_losses else torch.zeros((), device=dev, dtype=dtype)),
            "meta_loss": (torch.stack(meta_losses).mean() if meta_losses else torch.zeros((), device=dev, dtype=dtype)),
            "gate": (float(self.self_gate.detach().item()) if materialize_scalars
                     else self.self_gate.detach()),
        }
        return out, info

    # ---- checkpoint helpers -------------------------------------------------
    def extension_payload(self) -> Dict[str, Any]:
        return {
            "config": self.cfg,
            "state_dict": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
            "persistent_state": {
                "h": self.persistent_h.detach().cpu().clone(),
                "memory": self.persistent_memory.detach().cpu().clone(),
                "memory2": self.persistent_memory2.detach().cpu().clone(),
                "rel": self.persistent_rel.detach().cpu().clone(),
                "fast": self.persistent_fast.detach().cpu().clone(),
            },
        }

    @classmethod
    def from_payload(cls, payload: Dict[str, Any]) -> "SelfExtension":
        cfg = validate_self_v6_config(payload.get("config"))
        ext = cls(cfg)
        sd = payload.get("state_dict") or {}
        missing, unexpected = ext.load_state_dict(sd, strict=False)
        if unexpected:
            raise ValueError(f"unexpected self-extension keys: {unexpected[:4]}")
        return ext


def attach_self_extension(checkpoint: Dict[str, Any], ext: SelfExtension,
                          meta_update: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return a copy of a v5 unified checkpoint dict with a v6 self extension embedded."""
    ck = json.loads(json.dumps(checkpoint, default=lambda x: x)) if False else dict(checkpoint)
    ck = {
        "format": checkpoint.get("format", "sscf-unified-external-byte-v1"),
        "config": json.loads(json.dumps(checkpoint.get("config", {}))),
        "weights": dict(checkpoint.get("weights", {})),
        "meta": dict(checkpoint.get("meta", {})),
    }
    ck["config"]["self_extension"] = validate_self_v6_config(ext.cfg)
    ck["weights"] = dict(ck["weights"])
    ck["weights"]["self_extension"] = ext.extension_payload()
    ck["meta"] = dict(ck["meta"])
    if meta_update:
        ck["meta"].update(meta_update)
    return ck


def build_self_v6_system_checkpoint(v5_checkpoint_path: str, out_path: str,
                                    ext: Optional[SelfExtension] = None,
                                    config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write a v6 checkpoint from a v5 checkpoint with a zero-init self extension."""
    ck = torch.load(v5_checkpoint_path, map_location="cpu", weights_only=False)
    if ext is None:
        ext = SelfExtension(config or {})
    out = attach_self_extension(ck, ext)
    torch.save(out, out_path)
    return out


def self_auxiliary_loss(info: Dict[str, Any], weight: Optional[float] = None) -> torch.Tensor:
    """Auxiliary self-model + metacognition loss from a forward_bits info dict."""
    if weight is None:
        weight = float(DEFAULT_SELF_V6_CONFIG["self_model_weight"])
    return float(weight) * (info["self_model_loss"] + info["meta_loss"])


def bit_bce_per_element(out: torch.Tensor, y_bits: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(out, y_bits, reduction="none")


def hardness_weights(router_bits: torch.Tensor, y_bits: torch.Tensor, power: float = 1.0,
                     max_weight: float = 8.0) -> torch.Tensor:
    """Per-bit curriculum weights emphasizing bits where the base router is uncertain/wrong."""
    with torch.no_grad():
        loss = bit_bce_per_element(router_bits.detach(), y_bits)
        mean = loss.mean().clamp_min(1e-6)
        w = (loss / mean).clamp(0.0, float(max_weight)) ** float(power)
        w = w / w.mean().clamp_min(1e-6)
    return w


def expert_decorrelation_loss(expert_bits: torch.Tensor, y_bits: torch.Tensor,
                             max_experts: int = 24) -> torch.Tensor:
    """Penalty on off-diagonal error correlation across experts [B,E,T,8]."""
    # error signed residual: sigmoid(z) - y, flattened per expert
    if expert_bits.ndim != 4:
        raise ValueError("expert_bits must be [B,E,T,8]")
    E = min(int(expert_bits.shape[1]), int(max_experts))
    if E < 2:
        return expert_bits.new_zeros(())
    z = expert_bits[:, :E].detach()
    y = y_bits.unsqueeze(1).expand_as(z)
    err = (torch.sigmoid(z) - y).reshape(-1, E, z.shape[2] * 8)  # [B, E, N]
    # merge batch into samples: [E, B*N]
    e = err.permute(1, 0, 2).reshape(E, -1)
    e = e - e.mean(dim=1, keepdim=True)
    denom = e.norm(dim=1, keepdim=True).clamp_min(1e-6)
    corr = (e @ e.t()) / (denom @ denom.t())
    off = corr - torch.diag(torch.diag(corr))
    return off.abs().sum() / float(E * (E - 1))


def self_training_loss(out: torch.Tensor, router_bits: torch.Tensor, y_bits: torch.Tensor,
                       info: Dict[str, Any], aux_weight: Optional[float] = None,
                       anchor_weight: float = 0.01, expert_bits: Optional[torch.Tensor] = None,
                       ortho_weight: float = 0.0, sample_weights: Optional[torch.Tensor] = None,
                       materialize_scalars: bool = True) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Joint v6 objective: bit CE (+hardness curriculum) + self aux + anchor MSE + expert decorrelation."""
    if sample_weights is not None:
        ce = (bit_bce_per_element(out, y_bits) * sample_weights).mean()
    else:
        ce = F.binary_cross_entropy_with_logits(out, y_bits)
    aux = self_auxiliary_loss(info, aux_weight)
    anchor = F.mse_loss(out, router_bits.detach()) if anchor_weight > 0 else out.new_zeros(())
    ortho = expert_decorrelation_loss(expert_bits, y_bits) if (expert_bits is not None and ortho_weight > 0) else out.new_zeros(())
    loss = ce + aux + float(anchor_weight) * anchor + float(ortho_weight) * ortho
    if materialize_scalars:
        return loss, {
            "ce": float(ce.detach().item()),
            "aux": float(aux.detach().item()),
            "anchor": float(anchor.detach().item()) if anchor_weight > 0 else 0.0,
            "ortho": float(ortho.detach().item()) if ortho_weight > 0 else 0.0,
        }
    return loss, {"ce": ce.detach(), "aux": aux.detach(), "anchor": anchor.detach(), "ortho": ortho.detach()}


def pack_expert_bits_for_self(extras: Dict[str, Any], y_bits: np.ndarray,
                              router_bits: np.ndarray, T_bytes: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert v5 bit-first extras into [E,T,8] expert-bit tensor for SelfExtension."""
    ck = np.asarray(router_bits, dtype=np.float32).reshape(T_bytes, 8)
    yb = np.asarray(y_bits, dtype=np.float32).reshape(T_bytes, 8)
    arrs = []
    for k in ("static_warm", "canonical_bits"):
        if k in extras:
            arrs.append(np.asarray(extras[k], dtype=np.float32).reshape(T_bytes, 8))
    for group in ("external_bits", "fusion_experts"):
        d = extras.get(group) or {}
        for k in sorted(d.keys()):
            arrs.append(np.asarray(d[k], dtype=np.float32).reshape(T_bytes, 8))
    if not arrs:
        arrs.append(np.zeros_like(ck))
    expert = np.stack(arrs, axis=0)  # [E,T,8]
    return ck[None], expert[None], yb[None]


class SSCFUnifiedExternalByteSelfSystem:
    """v6 wrapper around a v5 ``SSCFUnifiedExternalByteSystem`` with optional self extension."""

    def __init__(self, system, ext: Optional[SelfExtension], device: str = "cuda",
                 carry_state: bool = False):
        self.system = system
        self.ext = ext
        self.device = device
        self.carry_state = bool(carry_state)
        self._state: Optional[Dict[str, torch.Tensor]] = None

    def __getattr__(self, name):
        return getattr(self.system, name)

    @torch.no_grad()
    def apply_self_to_prediction(self, pred: np.ndarray, extras: Dict[str, Any],
                                 y: np.ndarray, T_bytes: int):
        if self.ext is None:
            return pred, {"self_enabled": False}
        rb, eb, yb = pack_expert_bits_for_self(extras, y, pred, T_bytes)
        rt = torch.from_numpy(rb).to(self.device)
        et = torch.from_numpy(eb).to(self.device)
        yt = torch.from_numpy(yb).to(self.device)
        was_training = self.ext.training
        self.ext.eval()
        out, info = self.ext.forward_bits(rt, et, yt, state=self._state,
                                          use_persistent=not self.carry_state)
        if was_training:
            self.ext.train()
        if self.carry_state:
            self._state = info["state"]
        pred_out = out[0].detach().cpu().numpy().reshape(-1).astype(np.float32)
        return pred_out, {
            "self_enabled": True,
            "gate": info["gate"],
            "self_model_loss": float(info["self_model_loss"].detach().cpu()),
            "meta_loss": float(info["meta_loss"].detach().cpu()),
        }

    def reset_self_state(self):
        self._state = None

    def score_segment(self, segment_bytes, X, y, zbase, rawn=None, ex=None, rss=None,
                      canonical_logits=None, external_logits=None):
        from binarylm.sscf_unified import bpb
        res = self.system.score_segment(
            segment_bytes, X, y, zbase, rawn=rawn, ex=ex, rss=rss,
            canonical_logits=canonical_logits, external_logits=external_logits)
        pred = np.asarray(res["bit_logits"], dtype=np.float32)
        extras = dict(res.get("extras") or {})
        pred2, info = self.apply_self_to_prediction(pred, extras, y, len(segment_bytes))
        extras["self_v6"] = info
        return {"bit_logits": pred2, "bpb": float(bpb(pred2, np.asarray(y, dtype=np.float32))),
                "extras": extras}


    def score_m2_bundle(self, m2_path, segment_bytes=None, prefixes=None):
        Z = np.load(m2_path, allow_pickle=False)
        if prefixes is None:
            allp = [f"train_calib__{j}" for j in range(4)] + \
                   [f"{n}__{j}" for n in ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise") for j in (0, 1)]
            prefixes = [p for p in allp if (p + "__y") in Z.files]
        out = {}
        for pref in prefixes:
            seg = segment_bytes[pref]
            X = np.asarray(Z[pref + "__X"], dtype=np.float32)
            rawn = np.asarray(Z[pref + "__rawn"], dtype=np.float32)
            y = np.asarray(Z[pref + "__y"], dtype=np.float32)
            zb = np.asarray(Z[pref + "__zbase"], dtype=np.float32)
            out[pref] = float(self.score_segment(seg, X, y, zb, rawn=rawn)["bpb"])
        return out


def load_self_v6_system(checkpoint_path: str, base_checkpoint=None, device: str = "cuda",
                        carry_state: bool = False, cache_dir=None,
                        external_weights_dir=None, ext: Optional[SelfExtension] = None,
                        config: Optional[Dict[str, Any]] = None, **kwargs):
    """Load a v5 or v6 unified checkpoint through the single unified system class.

    If the checkpoint embeds ``weights.self_extension``, the unified
    ``SSCFUnifiedExternalByteSystem`` loads and applies it natively.  For a v5
    checkpoint, an in-memory zero-init extension can be attached with ``ext``
    or ``config``.
    """
    from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem
    system = SSCFUnifiedExternalByteSystem(
        checkpoint_path, base_checkpoint=base_checkpoint, device=device,
        verbose=kwargs.pop("verbose", False), cache_dir=cache_dir,
        load_external=kwargs.pop("load_external", True),
        external_weights_dir=external_weights_dir,
        carry_self_state=carry_state)
    if ext is not None or config is not None:
        if system.self_extension is None or ext is not None:
            ext_obj = ext if ext is not None else SelfExtension(config or {})
            system.set_self_extension(ext_obj)
    return system
