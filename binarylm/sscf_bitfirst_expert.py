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


class BitFirstPredictiveExpert(nn.Module):
    """Multi-scale byte-context encoder plus autoregressive eight-bit decoder."""

    FORMAT = "sscf-bitfirst-predictor-v1"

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
        self.bit_cell = nn.GRUCell(self.temporal_hidden + 48, self.bit_hidden)
        self.bit_norm = nn.LayerNorm(self.bit_hidden)
        self.bit_head = nn.Linear(self.bit_hidden, 1)
        nn.init.normal_(self.bit_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.bit_head.bias)
        self.raw_gain = nn.Parameter(torch.tensor(-1.0))

    def forward(self, hidden: torch.Tensor, target_bytes: torch.Tensor,
                return_state: bool = False):
        if hidden.ndim != 3 or hidden.shape[-1] != self.input_dim:
            raise ValueError(f"expected [B,T,{self.input_dim}] hidden stream")
        if target_bytes.shape != hidden.shape[:2]:
            raise ValueError("target_bytes must align with hidden byte positions")

        h = F.gelu(self.input_norm(self.input_proj(hidden.float())))
        xt = h.transpose(1, 2)
        branches = []
        for d, conv, proj, gate in zip(
            self.dilations, self.temporal_convs,
            self.temporal_proj, self.temporal_gate
        ):
            left = d * 2
            z = conv(F.pad(xt, (left, 0))).transpose(1, 2)
            z = proj(z)
            branches.append(h + torch.sigmoid(gate(h)) * z)

        weights = torch.softmax(self.scale_router(h), dim=-1)
        multi = torch.stack(branches, dim=2)
        fused = (multi * weights.unsqueeze(-1)).sum(dim=2)
        temporal, byte_state = self.byte_integrator(self.temporal_norm(fused))
        context = self.context_norm(temporal)

        b, t, _ = context.shape
        state = torch.tanh(self.initial_state(context)).reshape(b * t, self.bit_hidden)
        flat_context = context.reshape(b * t, self.temporal_hidden)
        target = target_bytes.long().reshape(b * t)
        bos = torch.full_like(target, 2)
        previous = bos
        logits = []
        for k in range(8):
            pos = torch.full_like(target, k)
            decoder_input = torch.cat([
                flat_context,
                self.position(pos),
                self.previous_bit(previous),
            ], dim=-1)
            state = self.bit_cell(decoder_input, state)
            logit = self.bit_head(self.bit_norm(state)).squeeze(-1)
            logits.append(logit.reshape(b, t))
            # Teacher-forced prefix is valid: bit k is scored conditioned only
            # on bits 0..k-1 of the same byte. The current bit is fed next step.
            previous = (target >> (7 - k)) & 1

        delta = torch.stack(logits, dim=-1)
        delta = delta * F.softplus(self.raw_gain).clamp(max=1.5)
        if return_state:
            return delta, byte_state
        return delta

    @torch.no_grad()
    def generate_byte(self, context: torch.Tensor, generator=None):
        """Autoregressively sample one byte from a single [B,1,D] context."""
        if context.ndim != 3 or context.shape[1] != 1:
            raise ValueError("generate_byte expects [B,1,D] context")
        # Reuse the context encoder, then sample the decoder's eight bits.
        h = F.gelu(self.input_norm(self.input_proj(context.float())))
        xt = h.transpose(1, 2)
        branches = []
        for d, conv, proj, gate in zip(
            self.dilations, self.temporal_convs,
            self.temporal_proj, self.temporal_gate
        ):
            branches.append(h + torch.sigmoid(gate(h)) *
                            proj(conv(F.pad(xt, (d * 2, 0))).transpose(1, 2)))
        weights = torch.softmax(self.scale_router(h), dim=-1)
        fused = (torch.stack(branches, dim=2) * weights.unsqueeze(-1)).sum(dim=2)
        # One-step integrator with zero initial recurrent state.
        temporal, _ = self.byte_integrator(self.temporal_norm(fused))
        ctx = self.context_norm(temporal[:, 0])
        state = torch.tanh(self.initial_state(ctx))
        previous = torch.full((ctx.shape[0],), 2, device=ctx.device, dtype=torch.long)
        byte = torch.zeros(ctx.shape[0], device=ctx.device, dtype=torch.long)
        for k in range(8):
            pos = torch.full_like(previous, k)
            inp = torch.cat([ctx, self.position(pos), self.previous_bit(previous)], -1)
            state = self.bit_cell(inp, state)
            # Residual logits are returned to be combined with byte-prior
            # logits by the caller; sampling here is the learned expert alone.
            p = torch.sigmoid(self.bit_head(self.bit_norm(state)).squeeze(-1))
            bit = torch.bernoulli(p, generator=generator).long()
            byte = (byte << 1) | bit
            previous = bit
        return byte
