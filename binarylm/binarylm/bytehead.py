"""Byte-level readout head fed by the binary model's state.

The binary model remains a next-bit model.  At each byte boundary we take its
128-dimensional collective state (GRU hidden + five bank outputs) and predict
the next byte with a small 256-way readout.  The base is frozen; this is a
generation readout, not a change to the primary objective.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ByteHead(nn.Module):
    def __init__(self, in_dim: int = 128, hidden: int = 32, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        with torch.no_grad():
            for m in self.net:
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.02)
                    nn.init.zeros_(m.bias)

    def forward(self, feat: Tensor) -> Tensor:
        return self.net(feat)
