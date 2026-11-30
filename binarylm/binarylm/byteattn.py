"""Causal byte-level attention over binary-state sequences.

The binary model still produces the states.  This head attends over the
sequence of 128-dimensional states at byte boundaries, so it can use more than
the final state when predicting the next byte.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(),
            nn.Linear(4 * d, d),
        )

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        x = x + self.ff(self.ln2(x))
        return x


class ByteAttentionHead(nn.Module):
    def __init__(
        self,
        in_dim: int = 128,
        d: int = 64,
        heads: int = 2,
        layers: int = 2,
        max_len: int = 256,
        out_dim: int = 256,
    ):
        super().__init__()
        self.max_len = max_len
        self.inp = nn.Linear(in_dim, d)
        self.pos = nn.Parameter(torch.randn(max_len, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, out_dim)

    def forward(self, states: Tensor) -> Tensor:
        b, l, _ = states.shape
        if l > self.max_len:
            states = states[:, -self.max_len :]
            l = self.max_len
        x = self.inp(states) + self.pos[:l]
        mask = torch.triu(
            torch.ones(l, l, device=states.device, dtype=torch.bool), diagonal=1
        )
        for block in self.blocks:
            x = block(x, mask)
        return self.out(self.ln(x))
