"""Hybrid non-transformer LM v2: gated linear recurrence + causal conv GLU +
RoPE attention, interleaved, with residual-scaled initialization.

Design after the v1 comparison (11.0M hybrid at 2.65 bpb vs 13.1M transformer at
1.90 bpb, 12.3M tokens):
  - residual branches zero-initialized (v1 had step-0 loss 214 from default init)
  - gated linear recurrence (diagonal SSM-like, parallel prefix scan, O(1) state)
    replaces most of the fixed-kernel dilated convs
  - short causal depthwise conv GLU for local mixing
  - RoPE attention every 3rd layer for global routing
  - wider d to match the transformer parameter budget
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RoPE(nn.Module):
    def __init__(self, head_dim, max_ctx):
        super().__init__()
        inv = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        f = torch.outer(torch.arange(max_ctx).float(), inv)
        self.register_buffer('cos', f.cos())
        self.register_buffer('sin', f.sin())

    def forward(self, x):  # B,H,T,Dh
        T = x.shape[-2]
        c, s = self.cos[:T][None, None], self.sin[:T][None, None]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class MLP(nn.Module):
    """Residual channel mixer with zero-initialized output."""

    def __init__(self, d, mult=2):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, mult * d)
        self.fc2 = nn.Linear(mult * d, d)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.ln(x))))


class GatedLinearRec(nn.Module):
    """h_t = a_t * h_{t-1} + b_t with a parallel prefix scan (inclusive)."""

    def __init__(self, d):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.inp = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.mlp = MLP(d)

    def forward(self, x):
        a, b = self.inp(self.ln(x)).chunk(2, -1)
        A, B = torch.sigmoid(a), b
        off = 1
        T = x.shape[1]
        while off < T:
            A2 = A[:, :-off] * A[:, off:]
            B2 = B[:, off:] + A[:, off:] * B[:, :-off]
            A = torch.cat([A[:, :off], A2], 1)
            B = torch.cat([B[:, :off], B2], 1)
            off *= 2
        return self.mlp(x + self.out(B))


class ConvGLU(nn.Module):
    def __init__(self, d, kernel=4):
        super().__init__()
        self.kernel = kernel
        self.ln = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, 2 * d, kernel, groups=d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.mlp = MLP(d)

    def forward(self, x):
        y = self.ln(x).transpose(1, 2)
        y = F.pad(y, (self.kernel - 1, 0))
        y = self.conv(y).transpose(1, 2)
        v, g = y.chunk(2, -1)
        return self.mlp(x + self.out(v * torch.sigmoid(g)))


class AttnBlock(nn.Module):
    def __init__(self, d, heads, max_ctx):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.rope = RoPE(self.dh, max_ctx)
        self.mlp = MLP(d)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.rope(q), self.rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, -1))
        return self.mlp(x)


class HybridLM(nn.Module):
    def __init__(self, vocab, d=288, layers=6, heads=6, max_ctx=384):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        blocks = []
        for i in range(layers):
            kind = i % 3
            if kind == 0:
                blocks.append(GatedLinearRec(d))
            elif kind == 1:
                blocks.append(ConvGLU(d))
            else:
                blocks.append(AttnBlock(d, heads, max_ctx))
        self.blocks = nn.ModuleList(blocks)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, idx):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))
