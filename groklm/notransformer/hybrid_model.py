"""Hybrid non-transformer LM: gated causal-conv backbone + sparse attention.

The backbone is purely local, dilated convolution (a stacked cellular automaton),
and full attention is inserted only every `attn_every` layers for global routing.
No positional embeddings are needed in the conv path; attention blocks use a
causal mask.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv(nn.Module):
    def __init__(self, d, kernel=3, dilation=1):
        super().__init__()
        self.kernel, self.dilation = kernel, dilation
        self.conv = nn.Conv1d(d, d, kernel, dilation=dilation, groups=d)
        self.point = nn.Conv1d(d, d, 1)

    def forward(self, x):  # B,T,d
        y = x.transpose(1, 2)
        y = F.pad(y, ((self.kernel - 1) * self.dilation, 0))
        return self.point(self.conv(y)).transpose(1, 2)


class ConvBlock(nn.Module):
    def __init__(self, d, kernel=3, dilation=1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.conv = CausalConv(d, kernel, dilation)
        self.gate = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        y = self.ln1(x)
        y = self.conv(y) * torch.sigmoid(self.gate(y))
        x = x + y
        return x + self.mlp(self.ln2(x))


class AttnBlock(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, mask):
        y = self.ln1(x)
        a, _ = self.attn(y, y, y, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


def causal_mask(T, device):
    return torch.triu(torch.full((T, T), float('-inf'), device=device), diagonal=1)


class HybridLM(nn.Module):
    def __init__(self, vocab, d=256, layers=6, heads=4, attn_every=3, max_ctx=512):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        blocks = []
        dilation = 1
        for i in range(layers):
            if attn_every and (i + 1) % attn_every == 0:
                blocks.append(AttnBlock(d, heads))
            else:
                blocks.append(ConvBlock(d, kernel=3, dilation=dilation))
                dilation = min(dilation * 2, 16)
        self.blocks = nn.ModuleList(blocks)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, idx):
        T = idx.shape[1]
        x = self.emb(idx)
        mask = causal_mask(T, idx.device)
        for b in self.blocks:
            x = b(x, mask) if isinstance(b, AttnBlock) else b(x)
        return self.head(self.ln(x))
