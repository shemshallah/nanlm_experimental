"""Dense Mixture-of-Experts residual adapter for the updated unified 100M model.

The canonical frozen 50M SSCF trunk is kept intact.  This module adds ~49.25M
dense trainable parameters as a causal multi-scale convolution stem, a top-k
router and 32 dense MLP experts.  Each expert's output projection is
zero-initialized, so at initialization the adapter contributes exactly zero
residual logits and the unified model reproduces the canonical 1.2109
Wiki-clean score before training.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class DenseMoEConfig:
    hidden_in: int = 608
    logits_dim: int = 256
    hidden: int = 800
    experts: int = 32
    top_k: int = 2
    kernel: int = 5
    dilations: Tuple[int, ...] = (1, 2)

    def validate(self) -> None:
        if self.hidden_in < 1 or self.logits_dim < 1 or self.hidden < 1:
            raise ValueError("hidden_in, logits_dim and hidden must be positive")
        if self.experts < 1 or self.top_k < 1 or self.top_k > self.experts:
            raise ValueError("require 1 <= top_k <= experts and experts >= 1")
        if self.kernel < 1 or not self.dilations or any(d < 1 for d in self.dilations):
            raise ValueError("kernel and dilations must be positive")


class _DenseExpert(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DenseMoEAdapter(nn.Module):
    """Causal dense MoE residual on frozen hidden state + base logits."""

    def __init__(self, config: DenseMoEConfig | None = None):
        super().__init__()
        self.config = config or DenseMoEConfig()
        self.config.validate()
        c = self.config
        self.in_norm = nn.LayerNorm(c.hidden_in)
        self.conv_weight = nn.ParameterList(
            [nn.Parameter(torch.randn(c.hidden_in, 1, c.kernel) * 0.02) for _ in c.dilations]
        )
        self.conv_bias = nn.ParameterList(
            [nn.Parameter(torch.zeros(c.hidden_in)) for _ in c.dilations]
        )
        self.in_dim = c.hidden_in + c.logits_dim
        self.router = nn.Linear(self.in_dim, c.experts, bias=False)
        nn.init.normal_(self.router.weight, 0.0, 0.02)
        self.experts = nn.ModuleList(
            [_DenseExpert(self.in_dim, c.hidden, c.logits_dim) for _ in range(c.experts)]
        )

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, hf: torch.Tensor, base_logits: torch.Tensor):
        if hf.ndim != 3 or base_logits.ndim != 3:
            raise ValueError("hf and base_logits must be [B, T, D]")
        B, T, D = hf.shape
        c = self.config
        if D != c.hidden_in or tuple(base_logits.shape) != (B, T, c.logits_dim):
            raise ValueError("input shape mismatch with DenseMoEConfig")
        if T == 0:
            return base_logits.new_zeros((B, 0, c.logits_dim)), base_logits.new_zeros(())
        x = self.in_norm(hf)
        xt = x.transpose(1, 2)
        acc = None
        for weight, bias, dilation in zip(self.conv_weight, self.conv_bias, c.dilations):
            left = (c.kernel - 1) * dilation
            y = F.conv1d(F.pad(xt, (left, 0)) if left else xt, weight, bias,
                         dilation=dilation, groups=c.hidden_in)
            acc = y if acc is None else acc + y
        x = x + acc.transpose(1, 2)
        features = torch.cat((x, base_logits), dim=-1)
        flat = features.reshape(-1, self.in_dim)
        probs = torch.softmax(self.router(flat), dim=-1)
        topw, topi = torch.topk(probs, c.top_k, dim=-1)
        topw = topw / topw.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        out = flat.new_zeros((flat.shape[0], c.logits_dim))
        counts = flat.new_zeros((c.experts,))
        for e, expert in enumerate(self.experts):
            assign = (topi == e)
            tok = assign.any(dim=-1).nonzero(as_tuple=False).squeeze(-1)
            if tok.numel() == 0:
                continue
            w = (topw * assign.to(topw.dtype)).sum(dim=-1)[tok]
            out = out.index_add(0, tok, expert(flat[tok]) * w.unsqueeze(-1))
            counts[e] = assign.sum().to(counts.dtype)
        frac = counts / max(1, flat.shape[0] * c.top_k)
        # Standard differentiable load-balancing diagnostic loss.
        aux = c.experts * (probs.mean(dim=0) * frac).sum()
        return out.reshape(B, T, c.logits_dim), aux
