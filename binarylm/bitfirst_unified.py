"""Single-weight bit-first unified symbiotic architecture fed by bytes as bits.

Active unified system (canonical removed, no transformer, no external
pretrained weights, no third-party LM architecture):

  * BitFirstCore: primary bit-first conditional-bit predictor (bytes->bits
    ingestion, causal conv + gated linear-attention field blocks, direct
    byte-bits skip, conditional bit head).
  * FreshNoTokenLM: fresh self-contained tokenless hierarchical byte/patch
    feeder (local causal byte blocks + causal patch-scale linear memories).
  * FreshByTeLM: fresh self-contained byte-level dilated-convolution / patch
    memory feeder.
  * SymbioticFusionHead: bit-core-conditioned residual bit head that fuses
    orthogonalized hidden states of the fresh feeders and optional causal
    word/char n-gram retrieval bit channels.  Bit core logits remain the base;
    every other component only feeds a learned residual; final output is one
    unified conditional-bit path.  Orthogonal projection init + decorrelation
    loss keep the feeders complementary.

One module, one state_dict, one optimizer, one final conditional-bit BPB loss,
one self-contained checkpoint (format ``sscf-bitfirst-unified-v3``).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Unified corpus -> bits ingestion path
# ---------------------------------------------------------------------------
def bytes_to_bits_np(bytes_arr: np.ndarray) -> np.ndarray:
    """uint8 bytes -> [..., 8] MSB-first float32 bits (packed corpus -> bits)."""
    arr = np.ascontiguousarray(bytes_arr, dtype=np.uint8)
    flat = np.unpackbits(arr.reshape(-1), axis=-1)
    return flat.reshape(arr.shape + (8,)).astype(np.float32)


def bytes_to_bits_torch(x: torch.Tensor) -> torch.Tensor:
    """Byte tensor -> [..., 8] MSB-first float32 bits."""
    shifts = torch.arange(7, -1, -1, device=x.device, dtype=torch.long)
    return ((x.long().unsqueeze(-1) >> shifts) & 1).to(torch.float32)


def mirror_bits(bits: torch.Tensor) -> torch.Tensor:
    """Bit-order mirror (bit reversal) used by the from-noise mirroring stage."""
    return torch.flip(bits, dims=(-1,))


def mirror_bytes_torch(bytes_t: torch.Tensor) -> torch.Tensor:
    """Byte-level bit-order mirror: reverse the 8 bits of every byte."""
    shifts = torch.arange(8, device=bytes_t.device, dtype=torch.long)
    b = bytes_t.long().unsqueeze(-1)
    rev = ((b >> shifts) & 1).flip(-1)
    weights = (1 << torch.arange(7, -1, -1, device=bytes_t.device, dtype=torch.long))
    return (rev * weights).sum(-1)


def causal_bayesian_probability_mix(
        expert_logits: torch.Tensor, target_bits: torch.Tensor,
        prior_log_weights: Optional[torch.Tensor] = None,
        alpha: float = 0.25, gamma: float = 0.999,
        chunk: int = 256) -> torch.Tensor:
    """Strictly causal online Bayesian probability-space fusion.

    expert_logits: [B, E, T, 8] (one logit per expert / bit position)
    target_bits:   [B, T, 8] observed bit labels in {0,1}
    At bit step t the posterior expert weights use likelihoods only from
    steps < t (prequential Bayes); the prediction at t is the posterior
    weighted mixture of expert probabilities, returned as logits.
    """
    if expert_logits.ndim != 4 or target_bits.ndim != 3:
        raise ValueError("expected expert_logits [B,E,T,8] and target_bits [B,T,8]")
    B, E, T, _ = expert_logits.shape
    if target_bits.shape != (B, T, 8):
        raise ValueError("target_bits shape mismatch with expert_logits")
    dev = expert_logits.device
    z = expert_logits.float().clamp(-30.0, 30.0)
    y = target_bits.float()
    # Flatten byte-major bits: bit b of byte t may use observed bits of the
    # same byte with index < b (already part of the conditional-bit protocol).
    zf = z.reshape(B, E, T * 8)
    yf = y.reshape(B, T * 8)
    ll = (F.logsigmoid(zf) * yf[:, None, :]
          + F.logsigmoid(-zf) * (1.0 - yf[:, None, :]))
    N = T * 8
    C = int(chunk)
    Np = ((N + C - 1) // C) * C
    if Np > N:
        ll = F.pad(ll, (0, Np - N))
    nC = Np // C
    ll = ll.view(B, E, nC, C)
    a = float(alpha)
    gam = float(min(max(gamma, 1e-4), 0.999999))
    if prior_log_weights is None:
        r = torch.zeros((B, E), device=dev, dtype=torch.float32)
    else:
        pr = prior_log_weights.to(dev, dtype=torch.float32).view(1, E).expand(B, E)
        r = pr.clone()
    k = torch.arange(C, device=dev, dtype=torch.float32)
    logg = math.log(gam)
    gpow = torch.exp(k * logg)
    diff = k[:, None] - k[None, :] - 1.0
    W = torch.where(diff >= 0, torch.exp(diff.clamp(min=0) * logg),
                    torch.zeros((), device=dev))
    Wt = W.t().contiguous()
    v = torch.exp((C - 1.0 - k) * logg)
    gC = math.exp(float(C) * logg)
    outs = []
    ga = gam * a
    for c in range(nC):
        llc = ll[:, :, c, :]
        weighted = llc @ Wt
        outs.append(gpow.view(1, 1, C) * r.unsqueeze(-1) + ga * weighted)
        r = gC * r + ga * (llc @ v)
    raw = torch.cat(outs, dim=-1)[:, :, :N]
    w = torch.softmax(raw, dim=1)
    p = torch.sigmoid(zf)
    pm = (w * p).sum(dim=1).clamp(1e-7, 1.0 - 1e-7)
    mix = torch.log(pm / (1.0 - pm))
    return mix.view(B, T, 8).contiguous()


# ---------------------------------------------------------------------------
# Causal primitives (no softmax attention / no transformer)
# ---------------------------------------------------------------------------
class CausalDWConv(nn.Module):
    """Causal depthwise temporal convolution over bytes, gated per channel."""

    def __init__(self, dim: int, kernel: int = 5):
        super().__init__()
        self.kernel = int(kernel)
        self.conv = nn.Conv1d(dim, dim, self.kernel, groups=dim, bias=True)
        self.proj = nn.Linear(dim, dim * 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        y = F.pad(xt, (self.kernel - 1, 0))
        y = self.conv(y)[..., : x.shape[1]].transpose(1, 2)
        y = F.silu(y)
        val, gate = self.proj(x).chunk(2, dim=-1)
        return (val + y) * torch.sigmoid(gate)


class CausalDilatedDWConv(nn.Module):
    """Parallel multi-dilation causal depthwise conv block (fresh byte field)."""

    def __init__(self, dim: int, kernel: int = 3,
                 dilations: Tuple[int, ...] = (1, 2, 4, 8)):
        super().__init__()
        self.kernel = int(kernel)
        self.dilations = tuple(int(d) for d in dilations)
        self.convs = nn.ModuleList([
            nn.Conv1d(dim, dim, self.kernel, groups=dim,
                      dilation=d, bias=True)
            for d in self.dilations
        ])
        self.mix = nn.Linear(dim * len(self.dilations), dim * 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        T = x.shape[1]
        outs = []
        for d, conv in zip(self.dilations, self.convs):
            pad = (self.kernel - 1) * d
            y = conv(F.pad(xt, (pad, 0)))[..., :T]
            outs.append(F.silu(y))
        y = torch.cat(outs, dim=1).transpose(1, 2)
        val, gate = self.mix(y).chunk(2, dim=-1)
        return val * torch.sigmoid(gate)


def _chunk_gated_linear_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    log_decay: torch.Tensor, chunk: int = 64,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact causal gated linear-attention with chunkwise parallel scan."""
    B, H, T, m = q.shape
    dev = q.device
    out_dtype = q.dtype
    qf, kf, vf = q.float(), k.float(), v.float()
    gf = log_decay.float()
    S = torch.zeros((B, H, m, m), device=dev, dtype=torch.float32) if state is None else state.float()
    outs = []
    i = 0
    C = int(chunk)
    while i < T:
        j = min(i + C, T)
        n = j - i
        qc = qf[:, :, i:j]
        kc = kf[:, :, i:j]
        vc = vf[:, :, i:j]
        gc = gf[:, :, i:j]
        G = gc.cumsum(dim=-1)
        diff = G.unsqueeze(-1) - G.unsqueeze(-2)
        mask = torch.tril(torch.ones((n, n), device=dev, dtype=torch.bool))
        W = torch.where(mask, torch.exp(diff.clamp(max=0.0)), torch.zeros((), device=dev))
        A = torch.matmul(qc, kc.transpose(-1, -2)) * W
        intra = torch.matmul(A, vc)
        cross = torch.matmul(qc, S) * torch.exp(G).unsqueeze(-1)
        outs.append((intra + cross).to(out_dtype))
        glast = G[:, :, -1]
        scale = torch.exp((glast.unsqueeze(-1) - G).clamp(max=0.0))
        k_scaled = kc * scale.unsqueeze(-1)
        S = S * torch.exp(glast).unsqueeze(-1).unsqueeze(-1) + torch.matmul(
            k_scaled.transpose(-1, -2), vc
        )
        i = j
    return torch.cat(outs, dim=2), S


class GatedLinearAttention(nn.Module):
    """Multi-head gated linear attention with data-dependent per-head decay."""

    def __init__(self, dim: int, n_heads: int = 8, head_dim: int = 64,
                 chunk: int = 64):
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.inner = self.n_heads * self.head_dim
        self.chunk = int(chunk)
        self.qkv = nn.Linear(dim, self.inner * 3, bias=False)
        self.out_gate = nn.Linear(dim, self.inner, bias=False)
        self.out_proj = nn.Linear(self.inner, dim, bias=False)
        self.decay_proj = nn.Linear(dim, self.n_heads, bias=True)
        nn.init.constant_(self.decay_proj.bias, -4.6)
        nn.init.normal_(self.decay_proj.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2) * (self.head_dim ** -0.5)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        raw = self.decay_proj(x).transpose(1, 2)
        log_decay = -F.softplus(raw).clamp(min=0.00005, max=8.0)
        y, _ = _chunk_gated_linear_attention(q, k, v, log_decay, chunk=self.chunk)
        y = y.transpose(1, 2).reshape(B, T, self.inner)
        y = y * torch.sigmoid(self.out_gate(x))
        return self.out_proj(y)


def _chunk_delta_rule(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      log_decay: torch.Tensor, beta: torch.Tensor,
                      chunk: int = 64) -> torch.Tensor:
    """Exact causal gated delta-rule memory with chunkwise WY representation.

    Recurrence: S_i = exp(g_i) S_{i-1} + k_i u_i^T,
    u_i = beta_i (v_i - k_i^T exp(g_i) S_{i-1}), output q_i^T S_i.
    q,k,v: [B,H,T,m]; log_decay,beta: [B,H,T].
    """
    B, H, T, m = q.shape
    dev = q.device
    out_dtype = q.dtype
    qf, kf, vf = q.float(), k.float(), v.float()
    gf = log_decay.float()
    bf = beta.float()
    S = torch.zeros((B, H, m, m), device=dev, dtype=torch.float32)
    outs = []
    C = int(chunk)
    i = 0
    while i < T:
        j = min(i + C, T)
        n = j - i
        qc, kc, vc = qf[:, :, i:j], kf[:, :, i:j], vf[:, :, i:j]
        gc, bc = gf[:, :, i:j], bf[:, :, i:j]
        G = gc.cumsum(dim=-1)  # [B,H,n]
        idx = torch.arange(n, device=dev)
        diff = G.unsqueeze(-1) - G.unsqueeze(-2)
        lower = torch.tril(torch.ones((n, n), device=dev, dtype=torch.bool), diagonal=-1)
        W = torch.where(lower, torch.exp(diff.clamp(max=0.0)), torch.zeros((), device=dev))
        kk = torch.matmul(kc, kc.transpose(-1, -2))
        A = bc.unsqueeze(-1) * kk * W
        KA = torch.matmul(kc, S) * torch.exp(G).unsqueeze(-1)
        rhs = bc.unsqueeze(-1) * (vc - KA)
        eye = torch.eye(n, device=dev, dtype=torch.float32).view(1, 1, n, n)
        U = torch.linalg.solve_triangular(eye + A, rhs, upper=False)
        qk = torch.matmul(qc, kc.transpose(-1, -2))
        Bm = qk * W
        # include diagonal q_i^T k_i contribution of u_i
        diag = torch.diagonal(qk, dim1=-2, dim2=-1)
        Bm = Bm + torch.diag_embed(diag)
        out_c = (torch.matmul(qc, S) * torch.exp(G).unsqueeze(-1)
                 + torch.matmul(Bm, U))
        outs.append(out_c.to(out_dtype))
        glast = G[:, :, -1]
        scale = torch.exp((glast.unsqueeze(-1) - G).clamp(max=0.0))
        k_scaled = kc * scale.unsqueeze(-1)
        S = S * torch.exp(glast).unsqueeze(-1).unsqueeze(-1) + torch.matmul(
            k_scaled.transpose(-1, -2), U)
        i = j
    return torch.cat(outs, dim=2)


class GatedDeltaMemory(nn.Module):
    """Gated delta-rule associative memory branch (fresh, orthogonal-aware)."""

    def __init__(self, dim: int, n_heads: int = 4, head_dim: int = 32,
                 chunk: int = 64):
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.inner = self.n_heads * self.head_dim
        self.chunk = int(chunk)
        self.qkv = nn.Linear(dim, self.inner * 3, bias=False)
        self.beta_proj = nn.Linear(dim, self.n_heads, bias=True)
        self.decay_proj = nn.Linear(dim, self.n_heads, bias=True)
        nn.init.constant_(self.decay_proj.bias, -4.6)
        nn.init.normal_(self.decay_proj.weight, std=0.02)
        self.out_gate = nn.Linear(dim, self.inner, bias=False)
        self.out_proj = nn.Linear(self.inner, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = F.normalize(q, dim=-1, eps=1e-6).transpose(1, 2) * (self.head_dim ** -0.5)
        k = F.normalize(k, dim=-1, eps=1e-6).transpose(1, 2)
        v = v.transpose(1, 2)
        beta = torch.sigmoid(self.beta_proj(x)).transpose(1, 2)
        log_decay = -F.softplus(self.decay_proj(x)).clamp(min=0.00005, max=8.0).transpose(1, 2)
        y = _chunk_delta_rule(q, k, v, log_decay, beta, chunk=self.chunk)
        y = y.transpose(1, 2).reshape(B, T, self.inner)
        y = y * torch.sigmoid(self.out_gate(x))
        return self.out_proj(y)


class SwiGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w13 = nn.Linear(dim, hidden * 2, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(a) * b)


class OrthoHouseholderMix(nn.Module):
    """Minimal-parameter orthogonal channel reflection with ReZero gate."""

    def __init__(self, dim: int):
        super().__init__()
        self.v = nn.Parameter(torch.randn(int(dim)) * 0.02)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = F.normalize(self.v, dim=0, eps=1e-6)
        proj = (x * v).sum(dim=-1, keepdim=True) * v
        reflected = x - 2.0 * proj
        return x + self.alpha * (reflected - x)


class OrthogonalLoRAExperts(nn.Module):
    """Minimal-parameter conditional low-rank expert mixture with orthogonal init."""

    def __init__(self, dim: int, n_experts: int = 8, rank: int = 8,
                 top_k: int = 2):
        super().__init__()
        self.dim = int(dim)
        self.n_experts = int(n_experts)
        self.rank = int(rank)
        self.top_k = min(int(top_k), self.n_experts)
        self.router = nn.Linear(self.dim, self.n_experts, bias=False)
        nn.init.orthogonal_(self.router.weight)
        self.down = nn.Parameter(torch.empty(self.n_experts, self.rank, self.dim))
        self.up = nn.Parameter(torch.empty(self.n_experts, self.dim, self.rank))
        for e in range(self.n_experts):
            nn.init.orthogonal_(self.down[e])
            nn.init.orthogonal_(self.up[e])
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router(x)  # [B,T,E]
        topv, topi = torch.topk(logits, k=self.top_k, dim=-1)
        topv = torch.softmax(topv.float(), dim=-1).to(logits.dtype)
        gate = torch.zeros_like(logits).scatter(-1, topi, topv)
        h = torch.einsum("btd,erd->bter", x, self.down)
        y = torch.einsum("bter,edr->bted", F.gelu(h), self.up)
        y = (y * gate.unsqueeze(-1)).sum(dim=-2)
        return x + self.alpha * y


class BitFieldBlock(nn.Module):
    """Causal local conv + gated linear-attention memory + SwiGLU MLP."""

    def __init__(self, dim: int, n_heads: int, head_dim: int,
                 mlp_hidden: int, conv_kernel: int = 5, chunk: int = 256,
                 use_frontier: bool = True):
        super().__init__()
        self.use_frontier = bool(use_frontier)
        self.norm_conv = nn.LayerNorm(dim)
        self.conv = CausalDWConv(dim, kernel=conv_kernel)
        self.norm_mem = nn.LayerNorm(dim)
        self.mem = GatedLinearAttention(dim, n_heads=n_heads,
                                        head_dim=head_dim, chunk=chunk)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = SwiGLUMLP(dim, mlp_hidden)
        self.alpha_conv = nn.Parameter(torch.zeros(1))
        self.alpha_mem = nn.Parameter(torch.zeros(1))
        self.alpha_delta = nn.Parameter(torch.zeros(1))
        self.alpha_mlp = nn.Parameter(torch.zeros(1))
        self.ortho_mix = OrthoHouseholderMix(dim)
        self.moe = OrthogonalLoRAExperts(dim)
        self.norm_delta = nn.LayerNorm(dim)
        self.delta_mem = GatedDeltaMemory(dim, n_heads=4, head_dim=32, chunk=64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.alpha_conv * self.conv(self.norm_conv(x))
        x = x + self.alpha_mem * self.mem(self.norm_mem(x))
        if self.use_frontier:
            x = x + self.alpha_delta * self.delta_mem(self.norm_delta(x))
        x = x + self.alpha_mlp * self.mlp(self.norm_mlp(x))
        if self.use_frontier:
            x = self.ortho_mix(x)
            x = self.moe(x)
        return x


class ConditionalBitHead(nn.Module):
    """Bit-first readout: bit b sees only target prefix bits < b."""

    def __init__(self, in_dim: int, hid: int = 256):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hid = int(hid)
        self.h_proj = nn.Linear(self.in_dim, self.hid)
        self.prefix_proj = nn.Linear(8, self.hid, bias=False)
        self.bit_pos = nn.Parameter(torch.zeros(8, self.hid))
        self.net = nn.Sequential(
            nn.GELU(),
            nn.Linear(self.hid, self.hid),
            nn.GELU(),
        )
        self.out_w = nn.Parameter(torch.randn(8, self.hid) * (self.hid ** -0.5))
        self.out_b = nn.Parameter(torch.zeros(8))
        nn.init.normal_(self.bit_pos, std=0.02)

    def _prep(self, h: torch.Tensor):
        return self.h_proj(h)

    def _logit_b(self, u: torch.Tensor, prefix: torch.Tensor, bit: int) -> torch.Tensor:
        p = torch.zeros_like(prefix)
        if bit > 0:
            p[..., :bit] = prefix[..., :bit].to(u.dtype)
        z = u + self.prefix_proj(p) + self.bit_pos[bit].view(1, 1, -1)
        feat = self.net(z)
        return (feat * self.out_w[bit].view(1, 1, -1)).sum(-1) + self.out_b[bit]

    def forward(self, h: torch.Tensor, target_prefix: torch.Tensor) -> torch.Tensor:
        u = self._prep(h)
        logits = [self._logit_b(u, target_prefix, b) for b in range(8)]
        return torch.stack(logits, dim=-1)

    def logits_step(self, h: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        u = self._prep(h)
        return torch.stack([self._logit_b(u, prefix, b) for b in range(8)], dim=-1)


# ---------------------------------------------------------------------------
# Primary bit-first core
# ---------------------------------------------------------------------------
class BitFirstCore(nn.Module):
    def __init__(self, d_model: int = 1024, n_layers: int = 3,
                 n_heads: int = 8, head_dim: int = 64,
                 mlp_hidden: int = 2048, conv_kernel: int = 5,
                 head_hid: int = 256, chunk: int = 256,
                 hash_buckets: int = 8000000, hash_dim: int = 8,
                 hash_offsets: Tuple[int, ...] = (0, 1, 2, 4, 6, 8, 10, 12, 14, 15),
                 hash_views: int = 4, refine_passes: int = 1,
                 use_frontier: bool = True):
        super().__init__()
        self.refine_passes = max(1, int(refine_passes))
        self.config = dict(
            d_model=int(d_model), n_layers=int(n_layers),
            n_heads=int(n_heads), head_dim=int(head_dim),
            mlp_hidden=int(mlp_hidden), conv_kernel=int(conv_kernel),
            head_hid=int(head_hid), chunk=int(chunk),
            hash_buckets=int(hash_buckets), hash_dim=int(hash_dim),
            hash_offsets=tuple(int(x) for x in hash_offsets),
            hash_views=int(hash_views),
            refine_passes=int(refine_passes),
            use_frontier=bool(use_frontier),
        )
        d = int(d_model)
        self.bit_encoder = nn.Sequential(
            nn.Linear(8, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d),
        )
        self.blocks = nn.ModuleList([
            BitFieldBlock(d, n_heads, head_dim, mlp_hidden,
                          conv_kernel=conv_kernel, chunk=chunk,
                          use_frontier=use_frontier)
            for _ in range(int(n_layers))
        ])
        self.hash_mem = HashedContextMemory(
            int(hash_buckets), int(hash_dim), offsets=hash_offsets,
            n_views=int(hash_views))
        self.hash_proj = nn.Linear(int(hash_dim) * int(hash_views), d, bias=False)
        self.alpha_hash = nn.Parameter(torch.zeros(1))
        self.norm_out = nn.LayerNorm(d)
        self.bit_head = ConditionalBitHead(d, hid=head_hid)

    def encode_bits(self, input_bits: torch.Tensor) -> torch.Tensor:
        x0 = self.bit_encoder(input_bits.float())
        x = x0
        for _ in range(max(1, int(self.refine_passes))):
            for blk in self.blocks:
                x = blk(x)
        hf = F.dropout(self.hash_proj(self.hash_mem(input_bits)), p=0.3,
                       training=self.training)
        x = x + self.alpha_hash * hf
        return self.norm_out(x + x0)

    def forward_hidden_bits(self, input_bits: torch.Tensor,
                            target_bits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encode_bits(input_bits)
        return h, self.bit_head(h, target_bits)

    def forward_bits(self, input_bits: torch.Tensor,
                     target_bits: torch.Tensor) -> torch.Tensor:
        return self.bit_head(self.encode_bits(input_bits), target_bits)


# ---------------------------------------------------------------------------
# Fresh NoTokenLM feeder (self-contained fresh tokenless hierarchy)
# ---------------------------------------------------------------------------
class HashedContextMemory(nn.Module):
    """Large sparse causal hashed-context embedding memory.

    Keys are computed only from observed input bytes at positions <= t using
    fixed causal offsets; the large embedding table uses sparse gradients so it
    adds parameter capacity without dense per-step optimizer cost.
    """

    def __init__(self, num_buckets: int, dim: int,
                 offsets: Tuple[int, ...] = (0, 1, 2, 3, 7, 11, 15),
                 n_views: int = 4):
        super().__init__()
        self.num_buckets = int(num_buckets)
        self.dim = int(dim)
        self.offsets = tuple(int(x) for x in offsets)
        self.n_views = max(1, int(n_views))
        self.table = nn.Embedding(self.num_buckets, self.dim, sparse=True)
        nn.init.normal_(self.table.weight, std=0.02)
        self.norm = nn.LayerNorm(self.dim)
        self.register_buffer(
            "bit_weights",
            torch.tensor([128.0, 64.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.0]),
            persistent=False,
        )

    def _keys_one(self, b: torch.Tensor, view: int) -> torch.Tensor:
        B, T = b.shape
        h = torch.zeros((B, T), dtype=torch.long, device=b.device)
        offs = list(self.offsets)
        if view > 0 and len(offs) > 1:
            r = view % len(offs)
            offs = offs[r:] + offs[:r]
        prime = 1000003 + view * 7919
        for j, k in enumerate(offs):
            if k <= 0:
                sh = b
            elif k < T:
                sh = F.pad(b[:, :T - k], (k, 0), value=0)
            else:
                sh = torch.zeros_like(b)
            h = (h * prime + sh * (251 + 2 * j + 13 * view)
                 + (9176 + 37 * j + 53 * view)) % self.num_buckets
        return h

    def keys(self, input_bits: torch.Tensor) -> torch.Tensor:
        b = (input_bits.float() * self.bit_weights.to(input_bits.device)).sum(-1).long()
        return self._keys_one(b, 0)

    def keys_views(self, input_bits: torch.Tensor) -> torch.Tensor:
        b = (input_bits.float() * self.bit_weights.to(input_bits.device)).sum(-1).long()
        return torch.stack([self._keys_one(b, v) for v in range(self.n_views)], dim=0)

    def forward(self, input_bits: torch.Tensor) -> torch.Tensor:
        kv = self.keys_views(input_bits)  # [V,B,T]
        feats = [self.norm(self.table(kv[v])) for v in range(self.n_views)]
        return torch.cat(feats, dim=-1)


class TokenlessLocalBlock(nn.Module):
    def __init__(self, dim: int, mlp_hidden: int, conv_kernel: int = 5,
                 use_frontier: bool = True):
        super().__init__()
        self.use_frontier = bool(use_frontier)
        self.norm_conv = nn.LayerNorm(dim)
        self.conv = CausalDWConv(dim, kernel=conv_kernel)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = SwiGLUMLP(dim, mlp_hidden)
        self.alpha_conv = nn.Parameter(torch.zeros(1))
        self.alpha_mlp = nn.Parameter(torch.zeros(1))
        self.alpha_delta = nn.Parameter(torch.zeros(1))
        self.ortho_mix = OrthoHouseholderMix(dim)
        self.moe = OrthogonalLoRAExperts(dim)
        self.norm_delta = nn.LayerNorm(dim)
        self.delta_mem = GatedDeltaMemory(dim, n_heads=4, head_dim=16, chunk=64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.alpha_conv * self.conv(self.norm_conv(x))
        x = x + self.alpha_mlp * self.mlp(self.norm_mlp(x))
        if self.use_frontier:
            x = x + self.alpha_delta * self.delta_mem(self.norm_delta(x))
            x = self.ortho_mix(x)
            x = self.moe(x)
        return x


class TokenlessPatchScale(nn.Module):
    """Causal byte->patch hierarchy scale using patch-resolution linear memory."""

    def __init__(self, dim: int, patch_size: int, n_heads: int,
                 head_dim: int, chunk: int = 256):
        super().__init__()
        self.patch_size = int(patch_size)
        self.norm = nn.LayerNorm(dim)
        self.mem = GatedLinearAttention(dim, n_heads=n_heads,
                                        head_dim=head_dim, chunk=chunk)
        self.out_proj = nn.Linear(dim, dim)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        P = self.patch_size
        M = T // P
        if M <= 0:
            return x
        patch_src = x[:, P - 1::P, :][:, :M, :]
        patch_ctx = self.out_proj(self.mem(self.norm(patch_src)))
        t_idx = torch.arange(T, device=x.device)
        completed = ((t_idx + 1) // P) - 1
        valid = completed >= 0
        avail = completed.clamp(min=0, max=M - 1)
        ctx = patch_ctx[:, avail, :] * valid.to(x.dtype).view(1, T, 1)
        return x + self.alpha * ctx


class FreshNoTokenLM(nn.Module):
    """Fresh tokenless hierarchical byte/patch feeder (no transformers).

    Includes a large sparse hashed tokenless-context memory table; active
    lookups are cheap and sparse gradients keep training fast while the
    unified weight set holds substantially larger conditional capacity.
    """

    def __init__(self, d_model: int = 256, n_layers: int = 1,
                 n_heads: int = 4, head_dim: int = 16,
                 mlp_hidden: int = 512, conv_kernel: int = 5,
                 patch_sizes: Tuple[int, ...] = (4, 16), chunk: int = 256,
                 hash_buckets: int = 8000000, hash_dim: int = 8,
                 hash_offsets: Tuple[int, ...] = (0, 1, 2, 3, 7, 11, 15),
                 hash_views: int = 4, use_frontier: bool = True):
        super().__init__()
        self.config = dict(
            architecture="fresh_notokenlm_tokenless_hierarchy_v3",
            d_model=int(d_model), n_layers=int(n_layers),
            n_heads=int(n_heads), head_dim=int(head_dim),
            mlp_hidden=int(mlp_hidden), conv_kernel=int(conv_kernel),
            patch_sizes=tuple(int(p) for p in patch_sizes), chunk=int(chunk),
            hash_buckets=int(hash_buckets), hash_dim=int(hash_dim),
            hash_offsets=tuple(int(x) for x in hash_offsets),
            hash_views=int(hash_views),
            use_frontier=bool(use_frontier),
        )
        d = int(d_model)
        self.bit_encoder = nn.Sequential(
            nn.Linear(8, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d),
        )
        self.local_blocks = nn.ModuleList([
            TokenlessLocalBlock(d, mlp_hidden, conv_kernel=conv_kernel,
                                use_frontier=use_frontier)
            for _ in range(int(n_layers))
        ])
        self.patch_scales = nn.ModuleList([
            TokenlessPatchScale(d, p, n_heads=n_heads, head_dim=head_dim,
                                chunk=chunk)
            for p in tuple(patch_sizes)
        ])
        self.hash_mem = HashedContextMemory(
            int(hash_buckets), int(hash_dim), offsets=hash_offsets,
            n_views=int(hash_views))
        self.hash_proj = nn.Linear(int(hash_dim) * int(hash_views), d, bias=False)
        self.alpha_hash = nn.Parameter(torch.zeros(1))
        self.norm_out = nn.LayerNorm(d)

    def encode_bits(self, input_bits: torch.Tensor) -> torch.Tensor:
        x0 = self.bit_encoder(input_bits.float())
        x = x0
        for blk in self.local_blocks:
            x = blk(x)
        for scale in self.patch_scales:
            x = scale(x)
        hf = F.dropout(self.hash_proj(self.hash_mem(input_bits)), p=0.3,
                       training=self.training)
        x = x + self.alpha_hash * hf
        return self.norm_out(x + x0)


# ---------------------------------------------------------------------------
# Fresh ByTeLM feeder (fresh byte-level multi-dilation + patch memory)
# ---------------------------------------------------------------------------
class ByTeLocalBlock(nn.Module):
    def __init__(self, dim: int, mlp_hidden: int, conv_kernel: int = 3,
                 dilations: Tuple[int, ...] = (1, 2, 4, 8),
                 use_frontier: bool = True):
        super().__init__()
        self.use_frontier = bool(use_frontier)
        self.norm_conv = nn.LayerNorm(dim)
        self.conv = CausalDilatedDWConv(dim, kernel=conv_kernel,
                                        dilations=dilations)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = SwiGLUMLP(dim, mlp_hidden)
        self.alpha_conv = nn.Parameter(torch.zeros(1))
        self.alpha_mlp = nn.Parameter(torch.zeros(1))
        self.alpha_delta = nn.Parameter(torch.zeros(1))
        self.ortho_mix = OrthoHouseholderMix(dim)
        self.moe = OrthogonalLoRAExperts(dim)
        self.norm_delta = nn.LayerNorm(dim)
        self.delta_mem = GatedDeltaMemory(dim, n_heads=4, head_dim=16, chunk=64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.alpha_conv * self.conv(self.norm_conv(x))
        x = x + self.alpha_mlp * self.mlp(self.norm_mlp(x))
        if self.use_frontier:
            x = x + self.alpha_delta * self.delta_mem(self.norm_delta(x))
            x = self.ortho_mix(x)
            x = self.moe(x)
        return x


class FreshByTeLM(nn.Module):
    """Fresh byte-level patch/dilated-convolution tokenless feeder."""

    def __init__(self, d_model: int = 256, n_layers: int = 2,
                 n_heads: int = 4, head_dim: int = 16,
                 mlp_hidden: int = 512, conv_kernel: int = 3,
                 dilations: Tuple[int, ...] = (1, 2, 4, 8),
                 patch_size: int = 8, chunk: int = 256,
                 hash_buckets: int = 7800000, hash_dim: int = 8,
                 hash_offsets: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8),
                 hash_views: int = 4, use_frontier: bool = True):
        super().__init__()
        self.config = dict(
            architecture="fresh_bytelm_dilated_patch_v2",
            d_model=int(d_model), n_layers=int(n_layers),
            n_heads=int(n_heads), head_dim=int(head_dim),
            mlp_hidden=int(mlp_hidden), conv_kernel=int(conv_kernel),
            dilations=tuple(int(x) for x in dilations),
            patch_size=int(patch_size), chunk=int(chunk),
            hash_buckets=int(hash_buckets), hash_dim=int(hash_dim),
            hash_offsets=tuple(int(x) for x in hash_offsets),
            hash_views=int(hash_views),
            use_frontier=bool(use_frontier),
        )
        d = int(d_model)
        self.bit_encoder = nn.Sequential(
            nn.Linear(8, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d),
        )
        self.local_blocks = nn.ModuleList([
            ByTeLocalBlock(d, mlp_hidden, conv_kernel=conv_kernel,
                           dilations=dilations, use_frontier=use_frontier)
            for _ in range(int(n_layers))
        ])
        self.patch_scale = TokenlessPatchScale(d, patch_size, n_heads=n_heads,
                                               head_dim=head_dim, chunk=chunk)
        self.hash_mem = HashedContextMemory(
            int(hash_buckets), int(hash_dim), offsets=hash_offsets,
            n_views=int(hash_views))
        self.hash_proj = nn.Linear(int(hash_dim) * int(hash_views), d, bias=False)
        self.alpha_hash = nn.Parameter(torch.zeros(1))
        self.norm_out = nn.LayerNorm(d)

    def encode_bits(self, input_bits: torch.Tensor) -> torch.Tensor:
        x0 = self.bit_encoder(input_bits.float())
        x = x0
        for blk in self.local_blocks:
            x = blk(x)
        x = self.patch_scale(x)
        hf = F.dropout(self.hash_proj(self.hash_mem(input_bits)), p=0.3,
                       training=self.training)
        x = x + self.alpha_hash * hf
        return self.norm_out(x + x0)


# ---------------------------------------------------------------------------
# Bit-core conditional residual fusion + orthogonality
# ---------------------------------------------------------------------------
class SymbioticFusionHead(nn.Module):
    """Bit-core base + core-conditioned residual from fresh feeders/retrieval.

    For bit b:
      final_b = core_b + MLP(core_hidden, nt_hidden, bytelm_hidden,
                             target prefix bits < b, bit pos,
                             core_b, retrieval_channels[b])_b
    Branch projections are orthogonally initialized and regularized to be
    mutually decorrelated; the bit-core conditional bit head is always the
    base output.  No external/expert-only byte path exists.
    """

    def __init__(self, core_dim: int, nt_dim: int, bt_dim: int,
                 hid: int = 128, n_retrieval_channels: int = 3,
                 hash_buckets: int = 9100000, hash_dim: int = 8,
                 hash_offsets: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 7, 9, 11, 13, 15),
                 hash_views: int = 4, use_bayes_fusion: bool = True,
                 retrieval_channel_mask: Optional[Tuple[float, ...]] = None,
                 fusion_hash_enabled: bool = True,
                 include_hash_memory: bool = True,
                 wide_hid: int = 0):
        super().__init__()
        self.use_bayes_fusion = bool(use_bayes_fusion)
        self.fusion_hash_enabled = bool(fusion_hash_enabled)
        self.include_hash_memory = bool(include_hash_memory)
        self.wide_hid = int(wide_hid)
        if retrieval_channel_mask is None:
            rmask = tuple([1.0] * int(n_retrieval_channels))
        else:
            rmask = tuple(float(x) for x in retrieval_channel_mask)
            if len(rmask) != int(n_retrieval_channels):
                raise ValueError("retrieval_channel_mask length must match n_retrieval_channels")
        self.config = dict(
            hid=int(hid), n_retrieval_channels=int(n_retrieval_channels),
            hash_buckets=int(hash_buckets), hash_dim=int(hash_dim),
            hash_offsets=tuple(int(x) for x in hash_offsets),
            hash_views=int(hash_views), use_bayes_fusion=bool(use_bayes_fusion),
            retrieval_channel_mask=list(rmask),
            fusion_hash_enabled=bool(fusion_hash_enabled),
            include_hash_memory=bool(include_hash_memory),
            wide_hid=int(wide_hid))
        self.register_buffer("retrieval_mask",
                             torch.tensor(rmask, dtype=torch.float32),
                             persistent=False)
        h = int(hid)
        self.n_retrieval_channels = int(n_retrieval_channels)
        self.core_proj = nn.Linear(int(core_dim), h, bias=False)
        self.nt_proj = nn.Linear(int(nt_dim), h, bias=False)
        self.bt_proj = nn.Linear(int(bt_dim), h, bias=False)
        for proj in (self.core_proj, self.nt_proj, self.bt_proj):
            nn.init.orthogonal_(proj.weight)
        self.prefix_proj = nn.Linear(8, h, bias=False)
        self.bit_pos = nn.Parameter(torch.zeros(8, h))
        self.scalar_proj = nn.Linear(2 + self.n_retrieval_channels, h, bias=False)
        self.net = nn.Sequential(
            nn.GELU(), nn.Linear(h, h), nn.GELU(),
        )
        if self.wide_hid > 0:
            wh = self.wide_hid
            self.wide_net = nn.Sequential(
                nn.GELU(), nn.Linear(h, wh), nn.GELU(),
                nn.Linear(wh, wh), nn.GELU(),
            )
            self.wide_out_w = nn.Parameter(torch.randn(8, wh) * (wh ** -0.5))
            self.wide_alpha = nn.Parameter(torch.zeros(8))
        else:
            self.wide_net = None
            self.wide_out_w = None
            self.wide_alpha = None
        self.out_w = nn.Parameter(torch.randn(8, h) * (h ** -0.5))
        self.out_b = nn.Parameter(torch.zeros(8))
        self.core_scale = nn.Parameter(torch.ones(8))
        self.core_bias = nn.Parameter(torch.zeros(8))
        self.final_scale = nn.Parameter(torch.ones(8))
        self.final_bias = nn.Parameter(torch.zeros(8))
        # Direct per-bit retrieval blending weights (zero-init; trained cleanly).
        self.retr_linear = nn.Parameter(torch.zeros(8, self.n_retrieval_channels))
        # Bayesian probability-space mixture head (experts: fused base, core,
        # retrieval channels); alpha=0 reproduces the legacy logit base exactly.
        self.bayes_weights = nn.Parameter(torch.zeros(8, 2 + self.n_retrieval_channels))
        self.bayes_alpha = nn.Parameter(torch.zeros(8))
        nn.init.normal_(self.bit_pos, std=0.02)
        # Large sparse fusion-side context memory (bit-core-conditioned).
        if self.include_hash_memory:
            self.hash_mem = HashedContextMemory(
                int(hash_buckets), int(hash_dim), offsets=hash_offsets,
                n_views=int(hash_views))
            self.hash_proj = nn.Linear(int(hash_dim) * int(hash_views), h, bias=False)
            self.alpha_hash = nn.Parameter(torch.zeros(1))
        else:
            self.hash_mem = None
            self.hash_proj = None
            self.alpha_hash = None

    def project(self, h_core: torch.Tensor, h_nt: torch.Tensor,
                h_bt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.core_proj(h_core), self.nt_proj(h_nt), self.bt_proj(h_bt))

    def forward_projected(self, pc: torch.Tensor, pn: torch.Tensor,
                          pb: torch.Tensor, target_prefix: torch.Tensor,
                          core_logits: torch.Tensor,
                          retr_logits: Optional[torch.Tensor] = None,
                          retr_mask: Optional[torch.Tensor] = None,
                          hash_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = pc.shape
        dev = pc.device
        R = self.n_retrieval_channels
        if retr_logits is None:
            retr = torch.zeros((B, T, R, 8), device=dev, dtype=pc.dtype)
            mask = torch.zeros((B, T), device=dev, dtype=pc.dtype)
        else:
            retr = retr_logits.to(pc.dtype)
            if retr.ndim == 3:
                retr = retr.unsqueeze(-2).expand(B, T, R, 8)
            mask = (torch.ones((B, T), device=dev, dtype=pc.dtype)
                    if retr_mask is None else retr_mask.to(pc.dtype))
        retr = retr * self.retrieval_mask.view(1, 1, R, 1).to(retr.dtype)
        u = pc + pn + pb
        if hash_feat is not None and self.fusion_hash_enabled:
            u = u + self.alpha_hash * hash_feat.to(u.dtype)
        outs = []
        for b in range(8):
            p = torch.zeros_like(target_prefix)
            if b > 0:
                p[..., :b] = target_prefix[..., :b].to(u.dtype)
            scals = [core_logits[..., b].to(u.dtype), mask]
            for r in range(R):
                scals.append(retr[..., r, b].to(u.dtype) * mask)
            sc = torch.stack(scals, dim=-1)
            z = (u + self.prefix_proj(p) + self.bit_pos[b].view(1, 1, -1)
                 + self.scalar_proj(sc))
            feat = self.net(z)
            delta = (feat * self.out_w[b].view(1, 1, -1)).sum(-1) + self.out_b[b]
            delta = 4.0 * torch.tanh(delta / 4.0)
            if self.wide_net is not None:
                wf = self.wide_net(z)
                wd = (wf * self.wide_out_w[b].view(1, 1, -1)).sum(-1)
                wd = 4.0 * torch.tanh(wd / 4.0)
                delta = delta + self.wide_alpha[b].float() * wd
            retr_lin = (self.retr_linear[b].view(1, 1, -1)
                        * retr[..., :, b].to(u.dtype)
                        * mask.unsqueeze(-1).to(u.dtype)).sum(-1)
            base_b = (core_logits[..., b] * self.core_scale[b]
                      + self.core_bias[b] + delta + retr_lin)
            if self.use_bayes_fusion:
                # Normalized probability-space Bayesian model averaging over
                # the fused base, core and retrieval experts.  Retrieval
                # experts with mask=0 are excluded and remaining weights are
                # renormalized.  At bayes_alpha=0 this reduces exactly to
                # base_b (zero-impact migration initialization).
                bw = torch.softmax(self.bayes_weights[b].float(), dim=0)
                p_base = torch.sigmoid(base_b.float())
                p_core = torch.sigmoid(core_logits[..., b].float())
                mf = mask.float()
                num = bw[0] * p_base + bw[1] * p_core
                den = bw[0] + bw[1] + torch.zeros_like(mf)
                if R > 0:
                    pr = torch.sigmoid(retr[..., :, b].float())
                    num = num + (pr * mf.unsqueeze(-1) * bw[2:].view(1, 1, -1)).sum(-1)
                    den = den + mf * bw[2:].sum()
                pm = (num / den.clamp_min(1e-9)).clamp(1e-6, 1.0 - 1e-6)
                logit_bayes = torch.log(pm / (1.0 - pm))
                base_b = base_b + self.bayes_alpha[b].float() * (logit_bayes - base_b)
            outs.append(base_b)
        stacked = torch.stack(outs, dim=-1)
        return (stacked * self.final_scale.view(1, 1, 8).to(stacked.dtype)
                + self.final_bias.view(1, 1, 8).to(stacked.dtype))

    @staticmethod
    def _decorrelation_penalty(feats, max_tokens: int = 2048) -> torch.Tensor:
        """Orthogonality penalty over branch projected features.

        Standardizes each feature dimension across sampled positions and
        penalizes (a) off-diagonal within-branch correlations and (b) full
        cross-branch cross-covariance.  Scale O(1) when collapsed, ~O(H/N)
        for independent random features.
        """
        H = feats[0].shape[-1]
        processed = []
        for z in feats:
            v = z.reshape(-1, H).float()
            stride = max(1, v.shape[0] // max_tokens)
            v = v[::stride][:max_tokens]
            v = v - v.mean(dim=0, keepdim=True)
            v = v / v.std(dim=0, keepdim=True).clamp_min(1e-4)
            processed.append(v)
        n = min(v.shape[0] for v in processed)
        gs = [v[:n] for v in processed]
        pen = gs[0].new_zeros(())
        terms = 0
        for i in range(len(gs)):
            G = gs[i].T @ gs[i] / n
            off = G - torch.diag(torch.diagonal(G))
            pen = pen + off.pow(2).sum() / max(1, H * (H - 1))
            terms += 1
            for j in range(i + 1, len(gs)):
                C = gs[i].T @ gs[j] / n
                pen = pen + C.pow(2).mean()
                terms += 1
        return pen / max(1, terms)

    def orthogonal_loss(self, pc: torch.Tensor, pn: torch.Tensor,
                        pb: torch.Tensor) -> torch.Tensor:
        return self._decorrelation_penalty([pc, pn, pb])


# ---------------------------------------------------------------------------
# Unified symbiotic model
# ---------------------------------------------------------------------------
class BitFirstUnifiedLM(nn.Module):
    """One-weight bit-first unified model with fresh NT + bytelm feeders."""

    def __init__(self, core_config: Optional[dict] = None,
                 notokenlm_config: Optional[dict] = None,
                 bytelm_config: Optional[dict] = None,
                 fusion_hid: int = 128,
                 n_retrieval_channels: int = 3,
                 fusion_hash_buckets: int = 9100000,
                 fusion_hash_dim: int = 8,
                 fusion_hash_offsets: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 7, 9, 11, 13, 15),
                 fusion_hash_views: int = 4, use_bayes_fusion: bool = True,
                 retrieval_channel_mask: Optional[Tuple[float, ...]] = None,
                 fusion_hash_enabled: bool = True,
                 include_hash_memory: bool = True,
                 fusion_wide_hid: int = 0):
        super().__init__()
        core_config = dict(core_config or {})
        notokenlm_config = dict(notokenlm_config or {})
        bytelm_config = dict(bytelm_config or {})
        self.config = dict(
            architecture="bitfirst_unified_gla_v5_symbiotic_300m_distributed",
            core_config=core_config,
            notokenlm_config=notokenlm_config,
            bytelm_config=bytelm_config,
            fusion_hid=int(fusion_hid),
            fusion_wide_hid=int(fusion_wide_hid),
            n_retrieval_channels=int(n_retrieval_channels),
            fusion_hash_buckets=int(fusion_hash_buckets),
            fusion_hash_dim=int(fusion_hash_dim),
            fusion_hash_offsets=tuple(int(x) for x in fusion_hash_offsets),
            fusion_hash_views=int(fusion_hash_views),
            use_bayes_fusion=bool(use_bayes_fusion),
            retrieval_channel_mask=(list(float(x) for x in retrieval_channel_mask)
                                    if retrieval_channel_mask is not None else None),
            fusion_hash_enabled=bool(fusion_hash_enabled),
            include_hash_memory=bool(include_hash_memory),
        )
        self.bit_core = BitFirstCore(**core_config)
        self.notokenlm = FreshNoTokenLM(**notokenlm_config)
        self.bytelm = FreshByTeLM(**bytelm_config)
        self.fusion = SymbioticFusionHead(
            int(self.bit_core.config["d_model"]),
            int(self.notokenlm.config["d_model"]),
            int(self.bytelm.config["d_model"]),
            hid=int(fusion_hid),
            n_retrieval_channels=int(n_retrieval_channels),
            hash_buckets=int(fusion_hash_buckets),
            hash_dim=int(fusion_hash_dim),
            hash_offsets=fusion_hash_offsets,
            hash_views=int(fusion_hash_views),
            use_bayes_fusion=bool(use_bayes_fusion),
            retrieval_channel_mask=retrieval_channel_mask,
            fusion_hash_enabled=bool(fusion_hash_enabled),
            include_hash_memory=bool(include_hash_memory),
            wide_hid=int(fusion_wide_hid))

    def forward_components(self, input_bits: torch.Tensor,
                           target_bits: torch.Tensor,
                           retr_logits: Optional[torch.Tensor] = None,
                           retr_mask: Optional[torch.Tensor] = None,
                           return_aux: bool = False):
        h_core, core_logits = self.bit_core.forward_hidden_bits(input_bits, target_bits)
        h_nt = self.notokenlm.encode_bits(input_bits)
        h_bt = self.bytelm.encode_bits(input_bits)
        pc, pn, pb = self.fusion.project(h_core, h_nt, h_bt)
        if self.training:
            pc = F.dropout(pc, p=0.15)
            pn = F.dropout(pn, p=0.15)
            pb = F.dropout(pb, p=0.15)
        hash_feat = (F.dropout(
            self.fusion.hash_proj(self.fusion.hash_mem(input_bits)), p=0.3,
            training=self.training)
            if (self.fusion.fusion_hash_enabled and self.fusion.include_hash_memory) else None)
        final_logits = self.fusion.forward_projected(
            pc, pn, pb, target_bits, core_logits, retr_logits, retr_mask,
            hash_feat=hash_feat)
        if return_aux:
            return final_logits, {
                "core_logits": core_logits,
                "ortho_loss": self.fusion.orthogonal_loss(pc, pn, pb),
            }
        return final_logits

    def forward_bits(self, input_bits: torch.Tensor, target_bits: torch.Tensor,
                     retr_logits: Optional[torch.Tensor] = None,
                     retr_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.forward_components(input_bits, target_bits,
                                       retr_logits=retr_logits,
                                       retr_mask=retr_mask, return_aux=False)

    def forward_byte_segment(self, seg_bytes: torch.Tensor):
        bits = bytes_to_bits_torch(seg_bytes)
        return self.forward_bits(bits[:, :-1], bits[:, 1:]), bits[:, 1:]

    @torch.no_grad()
    def generate_bits(self, input_bits: torch.Tensor, max_new_bytes: int = 32,
                      greedy: bool = True, temperature: float = 0.8) -> torch.Tensor:
        self.eval()
        dev = input_bits.device
        bits = input_bits.float()
        if bits.ndim == 2:
            bits = bits.unsqueeze(0)
        out_bits = []
        for _ in range(int(max_new_bytes)):
            hc = self.bit_core.encode_bits(bits)[:, -1:, :]
            hn = self.notokenlm.encode_bits(bits)[:, -1:, :]
            hb = self.bytelm.encode_bits(bits)[:, -1:, :]
            pc, pn, pb = self.fusion.project(hc, hn, hb)
            hash_feat = (self.fusion.hash_proj(
                self.fusion.hash_mem(bits)[:, -1:, :])
                if (self.fusion.fusion_hash_enabled and self.fusion.include_hash_memory) else None)
            prefix = torch.zeros((bits.shape[0], 1, 8), device=dev, dtype=torch.float32)
            nxt = torch.zeros((bits.shape[0], 1, 8), device=dev, dtype=torch.float32)
            for b in range(8):
                cl = self.bit_core.bit_head.logits_step(hc, prefix)
                fl = self.fusion.forward_projected(pc, pn, pb, prefix, cl,
                                                   hash_feat=hash_feat)
                logit = fl[..., b].reshape(bits.shape[0])
                if greedy:
                    bit = (logit > 0).float()
                else:
                    prob = torch.sigmoid(logit / max(float(temperature), 1e-5))
                    bit = (torch.rand_like(prob) < prob).float()
                nxt[:, 0, b] = bit
                prefix[:, 0, b] = bit
            out_bits.append(nxt)
            bits = torch.cat([bits, nxt], dim=1)
        if not out_bits:
            return torch.zeros((input_bits.shape[0] if input_bits.ndim == 2 else 1, 0, 8),
                               device=dev)
        return torch.cat(out_bits, dim=1)


def new_bitfirst_model_from_noise(config: dict) -> BitFirstUnifiedLM:
    return BitFirstUnifiedLM(**config)


def param_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def param_breakdown(model: nn.Module) -> dict:
    out = {"total": param_count(model)}
    for name in ("bit_core", "notokenlm", "bytelm", "fusion"):
        mod = getattr(model, name, None)
        if mod is not None:
            out[name] = int(sum(p.numel() for p in mod.parameters()))
    return out


# ---------------------------------------------------------------------------
# Single-checkpoint schema
# ---------------------------------------------------------------------------
CHECKPOINT_FORMAT = "sscf-bitfirst-unified-v5"


def save_unified_checkpoint(path, model: nn.Module, meta: dict) -> None:
    import os
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "config": dict(model.config),
        "weights": {k: v.detach().float().cpu().clone()
                    for k, v in model.state_dict().items()},
        "meta": dict(meta),
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_unified_checkpoint(path, device="cpu",
                            retrieval_channels_override: Optional[int] = None,
                            enable_frontier: Optional[bool] = None,
                            enable_bayes_fusion: Optional[bool] = None,
                            retrieval_channel_mask_override=None,
                            fusion_hash_enabled_override: Optional[bool] = None,
                            include_hash_memory_override: Optional[bool] = None,
                            fusion_wide_hid_override: Optional[int] = None):
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unexpected checkpoint format: {payload.get('format')!r}")
    cfg = dict(payload["config"])
    raw_weights = payload.get("weights") or {}
    has_frontier_weights = any(
        ".delta_mem." in k or ".moe." in k for k in raw_weights.keys())
    has_bayes_weights = "fusion.bayes_weights" in raw_weights
    if enable_bayes_fusion is not None:
        cfg["use_bayes_fusion"] = bool(enable_bayes_fusion)
    elif "use_bayes_fusion" not in cfg:
        cfg["use_bayes_fusion"] = bool(has_bayes_weights)
    for ck in ("core_config", "notokenlm_config", "bytelm_config"):
        sub = dict(cfg.get(ck) or {})
        sub["hash_views"] = int(sub.get("hash_views", 4))
        # Legacy checkpoints lack frontier branches; bypass them instead of
        # executing expensive zero-gated branches.  Explicit override enables
        # training new frontier branches (alpha zero-initialized).
        if enable_frontier is not None:
            sub["use_frontier"] = bool(enable_frontier)
        elif "use_frontier" not in sub:
            sub["use_frontier"] = bool(has_frontier_weights)
        cfg[ck] = sub
    fusion_hash_views = int(cfg.get("fusion_hash_views", 4))
    cfg["fusion_hash_views"] = fusion_hash_views
    if retrieval_channels_override is not None:
        override = int(retrieval_channels_override)
        if override < int(cfg.get("n_retrieval_channels", 3)):
            raise ValueError("retrieval_channels_override cannot shrink channel count")
        cfg["n_retrieval_channels"] = override
    if retrieval_channel_mask_override is not None:
        cfg["retrieval_channel_mask"] = [float(x) for x in retrieval_channel_mask_override]
    if cfg.get("retrieval_channel_mask") is not None:
        rmask = [float(x) for x in cfg["retrieval_channel_mask"]]
        Rcfg = int(cfg.get("n_retrieval_channels", 3))
        if len(rmask) < Rcfg:
            rmask += [1.0] * (Rcfg - len(rmask))
        cfg["retrieval_channel_mask"] = rmask[:Rcfg]
    if fusion_hash_enabled_override is not None:
        cfg["fusion_hash_enabled"] = bool(fusion_hash_enabled_override)
    if include_hash_memory_override is not None:
        cfg["include_hash_memory"] = bool(include_hash_memory_override)
    if fusion_wide_hid_override is not None:
        cfg["fusion_wide_hid"] = int(fusion_wide_hid_override)
    model = BitFirstUnifiedLM(
        core_config=cfg.get("core_config"),
        notokenlm_config=cfg.get("notokenlm_config"),
        bytelm_config=cfg.get("bytelm_config"),
        fusion_hid=int(cfg.get("fusion_hid", 128)),
        n_retrieval_channels=int(cfg.get("n_retrieval_channels", 3)),
        fusion_hash_buckets=int(cfg.get("fusion_hash_buckets", 9100000)),
        fusion_hash_dim=int(cfg.get("fusion_hash_dim", 8)),
        fusion_hash_offsets=tuple(cfg.get("fusion_hash_offsets", (0,1,2,3,4,5,7,9,11,13,15))),
        fusion_hash_views=fusion_hash_views,
        use_bayes_fusion=bool(cfg.get("use_bayes_fusion", False)),
        retrieval_channel_mask=(tuple(cfg.get("retrieval_channel_mask"))
                                if cfg.get("retrieval_channel_mask") is not None else None),
        fusion_hash_enabled=bool(cfg.get("fusion_hash_enabled", True)),
        include_hash_memory=bool(cfg.get("include_hash_memory", True)),
        fusion_wide_hid=int(cfg.get("fusion_wide_hid", 0)),
    )
    weights = dict(payload["weights"])
    target_shapes = {k: tuple(v.shape) for k, v in model.named_parameters()}
    for k in list(weights.keys()):
        if k.endswith("hash_proj.weight") and k in target_shapes:
            w = weights[k]
            tgt = target_shapes[k]
            if tuple(w.shape) != tgt and w.ndim == 2 and w.shape[0] == tgt[0] and w.shape[1] < tgt[1]:
                nw = torch.zeros(tgt, dtype=torch.float32)
                nw[:, :w.shape[1]] = w.float()
                weights[k] = nw
    # Existing retrieval channels stay in indices 0..R_old-1; newly added
    # channels are zero-initialized so an expanded model exactly reproduces
    # the old checkpoint when extra channel logits are zero.
    for k in ("fusion.retr_linear", "fusion.scalar_proj.weight", "fusion.bayes_weights"):
        if k in weights and k in target_shapes:
            w = weights[k]
            tgt = target_shapes[k]
            if (tuple(w.shape) != tgt and w.ndim == 2
                    and tuple(w.shape[:-1]) == tuple(tgt[:-1])
                    and w.shape[-1] < tgt[-1]):
                fill = -20.0 if k == "fusion.bayes_weights" else 0.0
                nw = torch.full(tgt, fill, dtype=torch.float32)
                nw[..., :w.shape[-1]] = w.float()
                weights[k] = nw
    missing, unexpected = model.load_state_dict(weights, strict=False)
    allowed_missing = {"fusion.retr_linear", "fusion.core_scale", "fusion.core_bias",
                       "fusion.bayes_weights", "fusion.bayes_alpha",
                       "fusion.final_scale", "fusion.final_bias"}
    allowed_suffixes = (".ortho_mix.v", ".ortho_mix.alpha",
                        ".moe.down", ".moe.up", ".moe.router.weight", ".moe.alpha",
                        ".alpha_delta")
    allowed_infixes = (".delta_mem.", ".norm_delta.")
    if unexpected or any(k not in allowed_missing
                         and not k.endswith(allowed_suffixes)
                         and not any(s in k for s in allowed_infixes)
                         and not k.startswith("fusion.wide_")
                         for k in missing):
        raise RuntimeError(f"checkpoint state mismatch missing={missing} unexpected={unexpected}")
    model.to(device)
    return model, dict(payload.get("meta") or {})


@torch.no_grad()
def evaluate_train_calib_bpb(model: nn.Module, calib_bytes: np.ndarray,
                             device="cuda",
                             retr_logits: Optional[torch.Tensor] = None,
                             retr_mask: Optional[torch.Tensor] = None,
                             return_breakdown: bool = False,
                             online_bayes: bool = False,
                             bayes_prior_full: float = 10.0,
                             bayes_alpha: float = 0.25,
                             bayes_gamma: float = 0.999,
                             online_residual: bool = False,
                             online_residual_lr: float = 0.02,
                             online_residual_buckets: int = 5,
                             online_residual_mask=None):
    """Exact causal conditional-bit BPB on train_calib__0..3 (4 x 2048)."""
    was_training = model.training
    model.eval()
    try:
        arr = np.asarray(calib_bytes, dtype=np.uint8).reshape(-1)
        seg_bytes = int(arr.size // 4)
        stream = torch.from_numpy(arr.astype(np.int64))[None].to(device)
        bits = bytes_to_bits_torch(stream)
        inp = bits[:, :-1]
        tgt = bits[:, 1:]
        rl = rm = None
        if retr_logits is not None:
            r_arr = torch.as_tensor(retr_logits, device=device, dtype=torch.float32)
            R = int(getattr(model.fusion, "n_retrieval_channels", 3))
            if r_arr.ndim == 4:
                r_arr = r_arr.reshape(-1, R, 8)[1:]  # drop byte 0 of row 0
            elif r_arr.ndim == 3:
                pass
            else:
                raise ValueError("retr_logits must be [N,T,R,8] or [N*T-1,R,8]")
            if r_arr.shape[0] != inp.shape[1]:
                raise ValueError(f"retr_logits length {r_arr.shape[0]} != {inp.shape[1]}")
            rl = r_arr.unsqueeze(0).contiguous()
            rm = (torch.ones((1, inp.shape[1]), device=device, dtype=torch.float32)
                  if retr_mask is None else retr_mask.to(device).reshape(1, -1))
        core_logits = None
        if (return_breakdown or online_bayes or online_residual) and hasattr(model, "forward_components"):
            logits, aux = model.forward_components(
                inp, tgt, retr_logits=rl, retr_mask=rm, return_aux=True)
            core_logits = aux.get("core_logits")
        else:
            logits = model.forward_bits(inp, tgt, retr_logits=rl, retr_mask=rm)
        if online_bayes and core_logits is not None:
            experts = [logits.float(), core_logits.float()]
            if rl is not None:
                rmask = getattr(model.fusion, "retrieval_mask", None)
                for ch in range(int(rl.shape[2])):
                    v = rl[:, :, ch, :].float() * rm.unsqueeze(-1)
                    if rmask is not None:
                        v = v * rmask[ch]
                    experts.append(v)
            E_tensor = torch.stack(experts, dim=1)  # [1,E,T,8]
            prior = torch.zeros(E_tensor.shape[1], device=device, dtype=torch.float32)
            prior[0] = math.log(max(float(bayes_prior_full), 1e-6))
            logits = causal_bayesian_probability_mix(
                E_tensor, tgt, prior_log_weights=prior,
                alpha=float(bayes_alpha), gamma=float(bayes_gamma))
        if online_residual and core_logits is not None:
            from binarylm.online_residual import online_residual_mix
            base_np = logits.detach().float().cpu().numpy()
            core_np = core_logits.detach().float().cpu().numpy()
            y_np = tgt.detach().float().cpu().numpy()
            r_np = None
            rmask_list = None
            if rl is not None:
                r_np = rl.detach().float().cpu().numpy()
                if rm is not None:
                    rm_np = rm.detach().float().cpu().numpy().reshape(-1)
                    r_np = r_np * rm_np[None, :, None, None]
                rmask_t = getattr(model.fusion, "retrieval_mask", None)
                R_eff = int(rl.shape[2])
                rmask_list = ([float(x) for x in rmask_t.detach().float().cpu().tolist()]
                              if rmask_t is not None else [1.0] * R_eff)
                if online_residual_mask is not None:
                    extra = [float(x) for x in online_residual_mask]
                    if len(extra) != R_eff:
                        raise ValueError(
                            f"online_residual_mask length {len(extra)} != R={R_eff}")
                    rmask_list = [a * b for a, b in zip(rmask_list, extra)]
            out_np = online_residual_mix(
                base_np, core_np, r_np, y_np, retr_mask=rmask_list,
                lr=float(online_residual_lr),
                buckets=int(online_residual_buckets),
                initial_prev_byte=int(arr[0]))
            logits = torch.from_numpy(out_np).to(device)
        logits = logits.float()
        y = tgt.float()
        bce = F.binary_cross_entropy_with_logits(
            logits, y, reduction="none").sum(dim=-1)[0] / math.log(2.0)
        first = torch.full((1,), 8.0, device=logits.device)
        losses = torch.cat([first, bce], dim=0).reshape(4, seg_bytes)
        mean_bpb = float(losses.mean().item())
        segments = [float(x) for x in losses.mean(dim=1).tolist()]
        if return_breakdown:
            out = {"bpb": mean_bpb, "segments": segments}
            if core_logits is not None:
                cb = F.binary_cross_entropy_with_logits(
                    core_logits.float(), y, reduction="none").sum(dim=-1)[0] / math.log(2.0)
                cl = torch.cat([first, cb], dim=0).reshape(4, seg_bytes)
                out["core_bpb"] = float(cl.mean().item())
            return out
        return mean_bpb, segments
    finally:
        model.train(was_training)
