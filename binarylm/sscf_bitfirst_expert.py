"""Bit-first predictive expert conditioned on byte-derived context.

The frozen byte model supplies a causal context and a calibrated 256-way
distribution. That distribution is factorized into exact conditional bit
probabilities. A learned causal multi-scale adapter adds bit-logit residuals,
and an intra-byte autoregressive decoder predicts MSB -> LSB, conditioning each
bit on the already observed prefix. There is no 256-way candidate output head.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def byte_logits_to_conditional_bits(byte_logits: torch.Tensor,
                                    target_bytes: torch.Tensor) -> torch.Tensor:
    """Return P(bit_k | previous bits in target byte, byte context), logits.

    byte_logits: [B,T,256] over the next byte.
    target_bytes: [B,T] observed target bytes; only their earlier bits condition
    later bit positions, which is the exact chain-rule factorization.
    """
    if byte_logits.ndim != 3 or byte_logits.shape[-1] != 256:
        raise ValueError("byte_logits must have shape [B,T,256]")
    if target_bytes.shape != byte_logits.shape[:2]:
        raise ValueError("target_bytes must have shape [B,T]")
    probs = torch.softmax(byte_logits.float(), dim=-1)
    values = torch.arange(256, device=byte_logits.device, dtype=torch.long)
    outputs = []
    eps = 1e-7
    for k in range(8):
        prefix_width = k
        prefix_shift = 8 - k
        target_prefix = target_bytes.long() >> prefix_shift if k else torch.zeros_like(target_bytes)
        value_prefix = values >> prefix_shift if k else torch.zeros_like(values)
        prefix_match = value_prefix.view(1, 1, 256) == target_prefix.unsqueeze(-1)
        bit_values = ((values >> (7 - k)) & 1).view(1, 1, 256)
        p1_mass = (probs * prefix_match * bit_values).sum(dim=-1)
        p0_mass = (probs * prefix_match * (1 - bit_values)).sum(dim=-1)
        p1 = (p1_mass + 1e-9) / (p0_mass + p1_mass + 2e-9)
        p1 = p1.clamp(1e-7, 1.0 - 1e-7)
        logit = torch.log(p1) - torch.log1p(-p1)
        outputs.append(logit.clamp(-8.0, 8.0))
    return torch.stack(outputs, dim=-1).clamp(-8.0, 8.0)


def combine_prior_and_innovation(prior_logits: torch.Tensor,
                                 innovation_logits: torch.Tensor) -> torch.Tensor:
    """Compose a conditional-bit prior with its learned logit innovation."""
    if prior_logits.shape != innovation_logits.shape:
        raise ValueError("prior and innovation tensors must have identical shapes")
    return prior_logits.float() + innovation_logits.float()


class BitFirstPredictiveExpert(nn.Module):
    """Multi-scale byte-context encoder plus autoregressive eight-bit decoder."""

    FORMAT = "sscf-bitfirst-prior-gated-v2"

    def __init__(self, input_dim: int = 608, width: int = 384,
                 temporal_hidden: int = 384, bit_hidden: int = 256):
        super().__init__()
        self.input_dim = int(input_dim)
        self.width = int(width)
        self.temporal_hidden = int(temporal_hidden)
        self.bit_hidden = int(bit_hidden)

        self.input_proj = nn.Linear(self.input_dim, self.width)
        self.input_norm = nn.LayerNorm(self.width)
        self.dilations = (1, 2, 4)
        self.temporal_convs = nn.ModuleList([
            nn.Conv1d(self.width, self.width, 3, dilation=d,
                      groups=self.width, bias=True)
            for d in self.dilations
        ])
        self.temporal_proj = nn.ModuleList([
            nn.Sequential(nn.Linear(self.width, self.width), nn.GELU(),
                          nn.Linear(self.width, self.width))
            for _ in self.dilations
        ])
        self.temporal_gate = nn.ModuleList([
            nn.Linear(self.width, self.width) for _ in self.dilations
        ])
        self.scale_router = nn.Linear(self.width, 3)
        nn.init.zeros_(self.scale_router.weight)
        nn.init.zeros_(self.scale_router.bias)
        self.temporal_norm = nn.LayerNorm(self.width)
        self.byte_integrator = nn.GRU(self.width, self.temporal_hidden,
                                      batch_first=True)
        self.context_norm = nn.LayerNorm(self.temporal_hidden)

        self.position = nn.Embedding(8, 24)
        self.previous_bit = nn.Embedding(3, 24)  # 2 is BOS
        self.initial_state = nn.Linear(self.temporal_hidden, self.bit_hidden)
        # The decoder sees the incumbent conditional prior and its confidence at
        # every bit. It predicts an innovation and a learned trust gate, rather
        # than emitting a context-only correction that the router must calibrate.
        self.bit_cell = nn.GRUCell(self.temporal_hidden + 50, self.bit_hidden)
        self.bit_norm = nn.LayerNorm(self.bit_hidden)
        self.bit_head = nn.Linear(self.bit_hidden, 1)
        self.trust_head = nn.Linear(self.bit_hidden, 1)
        nn.init.normal_(self.bit_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.bit_head.bias)
        nn.init.zeros_(self.trust_head.weight)
        nn.init.constant_(self.trust_head.bias, 1.5)
        self.raw_gain = nn.Parameter(torch.tensor(-1.0))

    def encode_context(self, hidden: torch.Tensor):
        if hidden.ndim != 3 or hidden.shape[-1] != self.input_dim:
            raise ValueError(f"expected [B,T,{self.input_dim}] hidden stream")
        h = F.gelu(self.input_norm(self.input_proj(hidden.float())))
        xt = h.transpose(1, 2)
        branches = []
        for d, conv, proj, gate in zip(
            self.dilations, self.temporal_convs,
            self.temporal_proj, self.temporal_gate
        ):
            z = conv(F.pad(xt, (d * 2, 0))).transpose(1, 2)
            z = proj(z)
            branches.append(h + torch.sigmoid(gate(h)) * z)
        weights = torch.softmax(self.scale_router(h), dim=-1)
        fused = (torch.stack(branches, dim=2) * weights.unsqueeze(-1)).sum(dim=2)
        temporal, byte_state = self.byte_integrator(self.temporal_norm(fused))
        return self.context_norm(temporal), byte_state

    def forward(self, hidden: torch.Tensor, target_bytes: torch.Tensor,
                prior_bit_logits: torch.Tensor | None = None,
                return_state: bool = False,
                return_diagnostics: bool = False):
        if target_bytes.shape != hidden.shape[:2]:
            raise ValueError("target_bytes must align with hidden byte positions")
        context, byte_state = self.encode_context(hidden)
        b, t, _ = context.shape
        if prior_bit_logits is None:
            prior_bit_logits = context.new_zeros((b, t, 8))
        if prior_bit_logits.shape != (b, t, 8):
            raise ValueError("prior_bit_logits must have shape [B,T,8]")
        prior_bit_logits = prior_bit_logits.float().clamp(-8.0, 8.0)
        state = torch.tanh(self.initial_state(context)).reshape(b * t, self.bit_hidden)
        flat_context = context.reshape(b * t, self.temporal_hidden)
        target = target_bytes.long().reshape(b * t)
        previous = torch.full_like(target, 2)
        logits = []
        innovations = []
        trusts = []
        for k in range(8):
            pos = torch.full_like(target, k)
            prior_k = prior_bit_logits[:, :, k].reshape(b * t, 1)
            decoder_input = torch.cat([
                flat_context, self.position(pos), self.previous_bit(previous),
                prior_k, prior_k.abs()
            ], dim=-1)
            state = self.bit_cell(decoder_input, state)
            hbit = self.bit_norm(state)
            innovation = self.bit_head(hbit).squeeze(-1)
            trust = torch.sigmoid(self.trust_head(hbit).squeeze(-1))
            innovations.append(innovation.reshape(b, t))
            trusts.append(trust.reshape(b, t))
            logits.append((innovation * trust).reshape(b, t))
            # The current target bit is supplied only as the prefix for the
            # next bit; no current/future bit leaks into its own prediction.
            previous = (target >> (7 - k)) & 1
        delta = torch.stack(logits, dim=-1)
        delta = delta * F.softplus(self.raw_gain).clamp(max=1.5)
        if return_diagnostics:
            return delta, {
                "trust": torch.stack(trusts, dim=-1),
                "innovation": torch.stack(innovations, dim=-1),
                "gated_innovation": torch.stack(logits, dim=-1) * F.softplus(self.raw_gain).clamp(max=1.5),
            }
        if return_state:
            return delta, byte_state
        return delta

    @torch.no_grad()
    def generate_byte_from_context(self, context: torch.Tensor,
                                   prior_bit_logits: torch.Tensor,
                                   temperature: float = 1.0,
                                   generator=None):
        """Sample MSB-first from an encoded context plus incumbent bit prior.

        context is the final row, encode_context(hidden)[0][:, -1, :].
        prior_bit_logits is the [B,8] conditional prior for a fixed prefix chain;
        for sampling directly from a 256-way byte distribution use
        generate_byte_from_byte_logits, which conditions each prior bit on the
        actually sampled prefix.
        """
        if context.ndim != 2 or context.shape[-1] != self.temporal_hidden:
            raise ValueError("context must have shape [B,temporal_hidden]")
        if prior_bit_logits.shape != (context.shape[0], 8):
            raise ValueError("prior_bit_logits must have shape [B,8]")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        state = torch.tanh(self.initial_state(context))
        previous = torch.full((context.shape[0],), 2,
                               device=context.device, dtype=torch.long)
        byte = torch.zeros(context.shape[0], device=context.device, dtype=torch.long)
        emitted_logits = []
        gain = F.softplus(self.raw_gain).clamp(max=1.5)
        for k in range(8):
            pos = torch.full_like(previous, k)
            prior_k = prior_bit_logits[:, k].clamp(-8.0, 8.0)
            inp = torch.cat([context, self.position(pos),
                             self.previous_bit(previous), prior_k[:, None],
                             prior_k.abs()[:, None]], dim=-1)
            state = self.bit_cell(inp, state)
            hbit = self.bit_norm(state)
            residual = (self.bit_head(hbit).squeeze(-1) *
                        torch.sigmoid(self.trust_head(hbit).squeeze(-1)) * gain)
            logit = prior_bit_logits[:, k] + residual
            emitted_logits.append(logit)
            bit = torch.bernoulli(torch.sigmoid(logit / temperature),
                                  generator=generator).long()
            byte = (byte << 1) | bit
            previous = bit
        return byte, torch.stack(emitted_logits, dim=-1)

    @torch.no_grad()
    def generate_byte_from_byte_logits(self, context: torch.Tensor,
                                       byte_logits: torch.Tensor,
                                       temperature: float = 1.0,
                                       generator=None):
        """Sample MSB-first from an encoded context plus a 256-way byte prior.

        At bit k the prior distribution is restricted to bytes matching the
        prefix sampled so far, so the sampled byte follows the exact byte prior
        combined with the learned bit residual. Returns (byte, emitted_logits).
        """
        if context.ndim != 2 or context.shape[-1] != self.temporal_hidden:
            raise ValueError("context must have shape [B,temporal_hidden]")
        if byte_logits.shape != (context.shape[0], 256):
            raise ValueError("byte_logits must have shape [B,256]")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        probs = torch.softmax(byte_logits.float(), dim=-1)
        state = torch.tanh(self.initial_state(context))
        previous = torch.full((context.shape[0],), 2,
                              device=context.device, dtype=torch.long)
        prefix = torch.zeros(context.shape[0], device=context.device, dtype=torch.long)
        byte = torch.zeros(context.shape[0], device=context.device, dtype=torch.long)
        emitted_logits = []
        gain = F.softplus(self.raw_gain).clamp(max=1.5)
        for k in range(8):
            width = 1 << (8 - k)
            half = width >> 1
            offsets = torch.arange(half, device=context.device, dtype=torch.long)
            lo = prefix[:, None] * width + offsets[None, :]
            hi = lo + half
            p0 = probs.gather(1, lo).sum(dim=-1)
            p1_mass = probs.gather(1, hi).sum(dim=-1)
            p1 = ((p1_mass + 1e-9) / (p0 + p1_mass + 2e-9)).clamp(1e-7, 1.0 - 1e-7)
            prior_logit = (torch.log(p1) - torch.log1p(-p1)).clamp(-8.0, 8.0)
            pos = torch.full_like(previous, k)
            inp = torch.cat([context, self.position(pos),
                             self.previous_bit(previous), prior_logit[:, None],
                             prior_logit.abs()[:, None]], dim=-1)
            state = self.bit_cell(inp, state)
            hbit = self.bit_norm(state)
            residual = (self.bit_head(hbit).squeeze(-1) *
                        torch.sigmoid(self.trust_head(hbit).squeeze(-1)) * gain)
            logit = prior_logit + residual
            emitted_logits.append(logit)
            bit = torch.bernoulli(torch.sigmoid(logit / temperature),
                                  generator=generator).long()
            byte = (byte << 1) | bit
            prefix = (prefix << 1) | bit
            previous = bit
        return byte, torch.stack(emitted_logits, dim=-1)
