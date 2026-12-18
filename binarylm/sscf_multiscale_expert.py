"""Trainable multi-timescale predictive expert for SSCF.

The frozen HashContextStream trunk remains unchanged. This module learns a new
causal representation over its 608-D hidden stream and predicts the next byte
directly, trained by byte cross-entropy rather than post-hoc bit-logit repair.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScalePredictiveExpert(nn.Module):
    """Causal multi-resolution adapter over [B,T,608] frozen-trunk features.

    Three depthwise temporal scales (3, 5, and 9 effective receptive widths)
    are fused by learned global scale weights and a feature-conditioned gate.
    A recurrent integrator then forms the predictive state used by the 256-way
    next-byte head. Every operation is causal.
    """

    FORMAT = "sscf-multiscale-predictor-v1"

    def __init__(self, input_dim: int = 608, width: int = 384, hidden: int = 384):
        super().__init__()
        self.input_dim = int(input_dim)
        self.width = int(width)
        self.hidden = int(hidden)
        self.input_proj = nn.Linear(self.input_dim, self.width)
        self.input_norm = nn.LayerNorm(self.width)

        dilations = (1, 2, 4)
        self.dilations = dilations
        self.depthwise = nn.ModuleList([
            nn.Conv1d(self.width, self.width, kernel_size=3, dilation=d,
                      groups=self.width, bias=True)
            for d in dilations
        ])
        self.pointwise = nn.ModuleList([
            nn.Linear(self.width, self.width) for _ in dilations
        ])
        self.gates = nn.ModuleList([
            nn.Linear(self.width, self.width) for _ in dilations
        ])
        self.scale_controller = nn.Linear(self.width, len(dilations))
        nn.init.zeros_(self.scale_controller.weight)
        nn.init.zeros_(self.scale_controller.bias)
        self.scale_bias = nn.Parameter(torch.zeros(len(dilations)))
        self.fusion_norm = nn.LayerNorm(self.width)
        self.integrator = nn.GRU(self.width, self.hidden, batch_first=True)
        self.output_norm = nn.LayerNorm(self.hidden)
        self.byte_head = nn.Linear(self.hidden, 256)
        nn.init.normal_(self.byte_head.weight, mean=0.0, std=0.002)
        nn.init.zeros_(self.byte_head.bias)
        self.raw_gain = nn.Parameter(torch.tensor(-1.0))

    def forward(self, hidden: torch.Tensor, state=None, return_state: bool = False):
        if hidden.ndim != 3 or hidden.shape[-1] != self.input_dim:
            raise ValueError(f"expected [B,T,{self.input_dim}] hidden stream, got {tuple(hidden.shape)}")
        h = F.gelu(self.input_norm(self.input_proj(hidden.float())))
        xt = h.transpose(1, 2)
        branches = []
        for dilation, conv, proj, gate in zip(
            self.dilations, self.depthwise, self.pointwise, self.gates
        ):
            left = dilation * (conv.kernel_size[0] - 1)
            c = conv(F.pad(xt, (left, 0))).transpose(1, 2)
            c = proj(F.gelu(c))
            branches.append(h + torch.sigmoid(gate(h)) * c)
        weights = torch.softmax(self.scale_controller(h) + self.scale_bias, dim=-1)
        stacked = torch.stack(branches, dim=2)
        fused = (stacked * weights.unsqueeze(-1)).sum(dim=2)
        fused = self.fusion_norm(fused)
        integrated, new_state = self.integrator(fused, state)
        delta = self.byte_head(self.output_norm(integrated))
        gain = F.softplus(self.raw_gain).clamp(max=1.5)
        delta = delta * gain
        if return_state:
            return delta, new_state
        return delta
