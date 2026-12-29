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

import ctypes
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Sequence, Tuple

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
        _oc = intra + cross
        if out_dtype == torch.float16:
            _oc = _oc.clamp(-60000.0, 60000.0)
        outs.append(_oc.to(out_dtype))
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
                 chunk: int = 64, decay_bias_init: float = -4.6):
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.inner = self.n_heads * self.head_dim
        self.chunk = int(chunk)
        self.decay_bias_init = float(decay_bias_init)
        self.qkv = nn.Linear(dim, self.inner * 3, bias=False)
        self.out_gate = nn.Linear(dim, self.inner, bias=False)
        self.out_proj = nn.Linear(self.inner, dim, bias=False)
        self.decay_proj = nn.Linear(dim, self.n_heads, bias=True)
        nn.init.constant_(self.decay_proj.bias, float(decay_bias_init))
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
        if out_dtype == torch.float16:
            out_c = out_c.clamp(-60000.0, 60000.0)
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

    def _logit_b(self, u: torch.Tensor, prefix: torch.Tensor, bit: int,
                 side_b: Optional[torch.Tensor] = None) -> torch.Tensor:
        p = torch.zeros_like(prefix)
        if bit > 0:
            p[..., :bit] = prefix[..., :bit].to(u.dtype)
        z = u + self.prefix_proj(p) + self.bit_pos[bit].view(1, 1, -1)
        if side_b is not None:
            z = z + side_b.to(z.dtype)
        feat = self.net(z)
        return (feat * self.out_w[bit].view(1, 1, -1)).sum(-1) + self.out_b[bit]

    def forward(self, h: torch.Tensor, target_prefix: torch.Tensor,
                side: Optional[list] = None) -> torch.Tensor:
        u = self._prep(h)
        logits = [self._logit_b(u, target_prefix, b,
                                None if side is None else side[b])
                  for b in range(8)]
        return torch.stack(logits, dim=-1)

    def logits_step(self, h: torch.Tensor, prefix: torch.Tensor,
                    side: Optional[list] = None) -> torch.Tensor:
        u = self._prep(h)
        return torch.stack([self._logit_b(u, prefix, b,
                                          None if side is None else side[b])
                            for b in range(8)], dim=-1)


# ---------------------------------------------------------------------------
# Primary bit-first core
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Zero-impact low-rank adapter around an existing frozen nn.Linear."""
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 1.0):
        super().__init__()
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.weight = base.weight
        self.bias = base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / max(1, int(rank))
        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def inject_lora_linear_modules(model: nn.Module, rank: int, alpha: float = 1.0,
                               target_prefixes: Sequence[str] = ()) -> tuple:
    """Replace matching nn.Linear submodules with frozen-base LoRALinear wrappers."""
    if int(rank) <= 0:
        return 0, 0
    prefixes = tuple(str(x) for x in target_prefixes if str(x))
    wrapped = 0; new_params = 0
    def rec(module: nn.Module, prefix: str):
        nonlocal wrapped, new_params
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                ok_prefix = (not prefixes) or any(full.startswith(pref) for pref in prefixes)
                if ok_prefix and min(child.in_features, child.out_features) >= 32:
                    new_child = LoRALinear(child, rank=int(rank), alpha=float(alpha))
                    setattr(module, name, new_child)
                    wrapped += 1; new_params += int(rank) * (new_child.in_features + new_child.out_features)
                    continue
            rec(child, full)
    rec(model, "")
    return wrapped, new_params


class BitFirstCore(nn.Module):
    def __init__(self, d_model: int = 1024, n_layers: int = 3,
                 n_heads: int = 8, head_dim: int = 64,
                 mlp_hidden: int = 2048, conv_kernel: int = 5,
                 head_hid: int = 256, chunk: int = 256,
                 hash_buckets: int = 8000000, hash_dim: int = 8,
                 hash_offsets: Tuple[int, ...] = (0, 1, 2, 4, 6, 8, 10, 12, 14, 15),
                 hash_views: int = 4, refine_passes: int = 1,
                 use_frontier: bool = True,
                 long_mem_buckets: int = 0, long_mem_dim: int = 8,
                 long_mem_offsets: Tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64),
                 long_mem_views: int = 8,
                 core_dilation_residual: bool = False,
                 core_dilation_mode: str = "post",
                 dense_adapter_hidden: int = 0,
                 dense_adapter_dilations: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)):
        super().__init__()
        self.refine_passes = max(1, int(refine_passes))
        self.long_mem_buckets = int(long_mem_buckets)
        self.long_mem_dim = int(long_mem_dim)
        self.long_mem_offsets = tuple(int(x) for x in long_mem_offsets)
        self.long_mem_views = int(long_mem_views)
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
            long_mem_buckets=int(long_mem_buckets),
            long_mem_dim=int(long_mem_dim),
            long_mem_offsets=tuple(int(x) for x in long_mem_offsets),
            long_mem_views=int(long_mem_views),
            core_dilation_residual=bool(core_dilation_residual),
            core_dilation_mode=str(core_dilation_mode),
            dense_adapter_hidden=int(dense_adapter_hidden),
            dense_adapter_dilations=tuple(int(x) for x in dense_adapter_dilations),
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
        self.hash_mem = (HashedContextMemory(
            int(hash_buckets), int(hash_dim), offsets=hash_offsets,
            n_views=int(hash_views)) if int(hash_buckets) > 0 else None)
        self.hash_proj = (nn.Linear(int(hash_dim) * int(hash_views), d,
                                    bias=False)
                          if int(hash_buckets) > 0 else None)
        self.alpha_hash = (nn.Parameter(torch.zeros(1))
                           if int(hash_buckets) > 0 else None)
        if self.long_mem_buckets > 0:
            self.long_mem = HashedContextMemory(
                self.long_mem_buckets, self.long_mem_dim,
                offsets=self.long_mem_offsets, n_views=self.long_mem_views)
            self.long_mem_proj = nn.Linear(self.long_mem_dim * self.long_mem_views,
                                           d, bias=False)
            nn.init.zeros_(self.long_mem_proj.weight)
            self.long_mem_alpha = nn.Parameter(torch.ones(1))
        else:
            self.long_mem = None
            self.long_mem_proj = None
            self.long_mem_alpha = None
        self.norm_out = nn.LayerNorm(d)
        self.bit_head = ConditionalBitHead(d, hid=head_hid)
        self.core_dilation_mode = str(core_dilation_mode)
        self.core_dilation = (MultiScaleDilatedResidual(d)
                              if bool(core_dilation_residual) else None)
        self.dense_adapter = (
            MultiScaleDilatedResidual(
                d, dilations=tuple(int(x) for x in dense_adapter_dilations),
                mlp_hidden=int(dense_adapter_hidden))
            if int(dense_adapter_hidden) > 0 else None)

    def encode_bits(self, input_bits: torch.Tensor) -> torch.Tensor:
        x0 = self.bit_encoder(input_bits.float())
        x = x0
        for _ in range(max(1, int(self.refine_passes))):
            for blk in self.blocks:
                x = blk(x)
        if self.hash_mem is not None:
            hf = F.dropout(self.hash_proj(self.hash_mem(input_bits)), p=0.3,
                           training=self.training)
            x = x + self.alpha_hash * hf
        if self.long_mem is not None:
            lf = F.dropout(self.long_mem_proj(self.long_mem(input_bits)), p=0.3,
                           training=self.training)
            x = x + self.long_mem_alpha * lf
        h = self.norm_out(x + x0)
        if self.core_dilation is not None:
            if self.core_dilation_mode == "post":
                h = h + self.core_dilation(h)
            elif self.core_dilation_mode == "pre_norm":
                h = self.norm_out(x + x0 + self.core_dilation(h))
            elif self.core_dilation_mode == "logits_only":
                pass
            else:
                raise ValueError(f"unknown core_dilation_mode {self.core_dilation_mode}")
        if self.dense_adapter is not None:
            h = h + self.dense_adapter(h)
        return h

    def _core_logits_hidden(self, h: torch.Tensor) -> torch.Tensor:
        if self.core_dilation is not None and self.core_dilation_mode == "logits_only":
            return h + self.core_dilation(h)
        return h

    def forward_hidden_bits(self, input_bits: torch.Tensor,
                            target_bits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encode_bits(input_bits)
        return h, self.bit_head(self._core_logits_hidden(h), target_bits)

    def forward_bits(self, input_bits: torch.Tensor,
                     target_bits: torch.Tensor) -> torch.Tensor:
        h = self.encode_bits(input_bits)
        return self.bit_head(self._core_logits_hidden(h), target_bits)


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
        self.hash_mem = (HashedContextMemory(
            int(hash_buckets), int(hash_dim), offsets=hash_offsets,
            n_views=int(hash_views)) if int(hash_buckets) > 0 else None)
        self.hash_proj = (nn.Linear(int(hash_dim) * int(hash_views), d,
                                    bias=False)
                          if int(hash_buckets) > 0 else None)
        self.alpha_hash = (nn.Parameter(torch.zeros(1))
                           if int(hash_buckets) > 0 else None)
        self.norm_out = nn.LayerNorm(d)

    def encode_bits(self, input_bits: torch.Tensor) -> torch.Tensor:
        x0 = self.bit_encoder(input_bits.float())
        x = x0
        for blk in self.local_blocks:
            x = blk(x)
        for scale in self.patch_scales:
            x = scale(x)
        if self.hash_mem is not None:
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
        self.hash_mem = (HashedContextMemory(
            int(hash_buckets), int(hash_dim), offsets=hash_offsets,
            n_views=int(hash_views)) if int(hash_buckets) > 0 else None)
        self.hash_proj = (nn.Linear(int(hash_dim) * int(hash_views), d,
                                    bias=False)
                          if int(hash_buckets) > 0 else None)
        self.alpha_hash = (nn.Parameter(torch.zeros(1))
                           if int(hash_buckets) > 0 else None)
        self.norm_out = nn.LayerNorm(d)

    def encode_bits(self, input_bits: torch.Tensor) -> torch.Tensor:
        x0 = self.bit_encoder(input_bits.float())
        x = x0
        for blk in self.local_blocks:
            x = blk(x)
        x = self.patch_scale(x)
        if self.hash_mem is not None:
            hf = F.dropout(self.hash_proj(self.hash_mem(input_bits)), p=0.3,
                           training=self.training)
            x = x + self.alpha_hash * hf
        return self.norm_out(x + x0)


# ---------------------------------------------------------------------------
# Dense long-context neural branch (fresh, zero-impact integration)
# ---------------------------------------------------------------------------
class MultiScaleDilatedResidual(nn.Module):
    """Zero-impact multi-scale causal depthwise-dilated + window residual."""
    def __init__(self, dim: int, dilations: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
                 windows: Tuple[int, ...] = (), mlp_hidden: int = 0,
                 film_context_dim: int = 0):
        super().__init__()
        self.dim = int(dim)
        self.dilations = tuple(int(d) for d in dilations)
        self.windows = tuple(int(w) for w in windows)
        self.mlp_hidden = int(mlp_hidden)
        self.film_context_dim = int(film_context_dim)
        self.norm = nn.LayerNorm(int(dim))
        self.convs = nn.ModuleList([
            nn.Conv1d(int(dim), int(dim), 3, groups=int(dim), dilation=d, bias=True)
            for d in self.dilations
        ])
        self.gates = nn.Parameter(torch.zeros(len(self.dilations), int(dim)))
        if self.windows:
            self.win_gates = nn.Parameter(torch.zeros(len(self.windows), int(dim)))
        else:
            self.win_gates = None
        if self.mlp_hidden > 0:
            self.mlp = SwiGLUMLP(int(dim), int(mlp_hidden))
            self.mlp_out = nn.Linear(int(dim), int(dim), bias=False)
            nn.init.zeros_(self.mlp_out.weight)
        else:
            self.mlp = None
            self.mlp_out = None
        if self.film_context_dim > 0:
            self.film = nn.Linear(int(film_context_dim), len(self.dilations), bias=True)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        else:
            self.film = None
        self.out_proj = nn.Linear(int(dim), int(dim), bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        T = x.shape[1]
        xn = self.norm(x)
        xt = xn.transpose(1, 2)
        acc = 0.0
        mod = self.film(context) if (self.film is not None and context is not None) else None
        for i, (d, conv) in enumerate(zip(self.dilations, self.convs)):
            pad = 2 * int(d)
            y = conv(F.pad(xt, (pad, 0)))[..., :T].transpose(1, 2)
            gl = self.gates[i].view(1, 1, -1)
            if mod is not None:
                gl = gl + mod[:, :, i:i + 1].to(gl.dtype)
            g = torch.sigmoid(gl)
            acc = acc + g * F.silu(y)
        if self.windows:
            xf = xn.float()
            cs = torch.cumsum(xf, dim=1)
            pos = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, T, 1)
            for wi, w in enumerate(self.windows):
                if w <= 0 or w > T:
                    avg = cs / pos
                else:
                    prev = cs[:, :-w, :]
                    shifted = cs.clone()
                    shifted[:, :w, :] = 0.0
                    shifted[:, w:, :] = shifted[:, w:, :] - prev
                    denom = pos.clamp(max=float(w))
                    avg = shifted / denom
                g = torch.sigmoid(self.win_gates[wi]).view(1, 1, -1)
                acc = acc + g * avg.to(x.dtype)
        if self.mlp_out is not None:
            acc = acc + self.mlp_out(self.mlp(acc))
        return self.out_proj(acc)


class DenseLongBlock(nn.Module):
    """Speed-optimized dense causal block: conv + GLA + SwiGLU, no frontier."""

    def __init__(self, dim: int, n_heads: int = 8, head_dim: int = 64,
                 mlp_hidden: int = 1792, conv_kernel: int = 5,
                 chunk: int = 256, gate_init: float = 0.1,
                 dropout: float = 0.0):
        super().__init__()
        self.dropout = float(dropout)
        self.norm_conv = nn.LayerNorm(dim)
        self.conv = CausalDWConv(dim, kernel=conv_kernel)
        self.alpha_conv = nn.Parameter(torch.full((1,), float(gate_init)))
        self.norm_mem = nn.LayerNorm(dim)
        self.mem = GatedLinearAttention(dim, n_heads=n_heads,
                                        head_dim=head_dim, chunk=chunk)
        self.alpha_mem = nn.Parameter(torch.full((1,), float(gate_init)))
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = SwiGLUMLP(dim, mlp_hidden)
        self.alpha_mlp = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dropout > 0.0:
            x = x + self.alpha_conv * F.dropout(
                self.conv(self.norm_conv(x)), p=self.dropout,
                training=self.training)
            x = x + self.alpha_mem * F.dropout(
                self.mem(self.norm_mem(x)), p=self.dropout,
                training=self.training)
            x = x + self.alpha_mlp * F.dropout(
                self.mlp(self.norm_mlp(x)), p=self.dropout,
                training=self.training)
        else:
            x = x + self.alpha_conv * self.conv(self.norm_conv(x))
            x = x + self.alpha_mem * self.mem(self.norm_mem(x))
            x = x + self.alpha_mlp * self.mlp(self.norm_mlp(x))
        return x


class LongContextBlock(nn.Module):
    """Lightweight slow-decay GLA + narrow SwiGLU block for deeper memory."""

    def __init__(self, dim: int, n_heads: int = 8, head_dim: int = 64,
                 mlp_hidden: int = 384, chunk: int = 256,
                 decay_bias_init: float = -6.5, gate_init: float = 0.0,
                 dropout: float = 0.0):
        super().__init__()
        self.dropout = float(dropout)
        self.norm_mem = nn.LayerNorm(dim)
        self.mem = GatedLinearAttention(
            dim, n_heads=n_heads, head_dim=head_dim, chunk=chunk,
            decay_bias_init=decay_bias_init)
        self.alpha_mem = nn.Parameter(torch.full((1,), float(gate_init)))
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = SwiGLUMLP(dim, mlp_hidden)
        self.alpha_mlp = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dropout > 0.0:
            x = x + self.alpha_mem * F.dropout(
                self.mem(self.norm_mem(x)), p=self.dropout,
                training=self.training)
            x = x + self.alpha_mlp * F.dropout(
                self.mlp(self.norm_mlp(x)), p=self.dropout,
                training=self.training)
        else:
            x = x + self.alpha_mem * self.mem(self.norm_mem(x))
            x = x + self.alpha_mlp * self.mlp(self.norm_mlp(x))
        return x


class DenseLongContextBranch(nn.Module):
    """Fresh dense long-context byte encoder (GLA + conv + SwiGLU stack).

    Reads the observed byte stream as bits and produces a zero-initialized
    residual in the bit-core hidden space.  Keeping the output projection
    zero-initialized makes the branch exactly zero-impact until trained.
    The block stack omits inactive delta/MoE/orthogonal frontier branches so
    every parameter is active and forward/backward stay fast.
    """

    def __init__(self, dim: int = 768, n_layers: int = 8,
                 n_heads: int = 8, head_dim: int = 64,
                 mlp_hidden: int = 1792, conv_kernel: int = 5,
                 chunk: int = 256, out_dim: int = 1024,
                 use_frontier: bool = True, gate_init: float = 0.1,
                 mode: str = "hidden", head_hid: int = 256,
                 dropout: float = 0.0,
                 long_ctx_layers: int = 0,
                 long_ctx_mlp_hidden: int = 384,
                 long_ctx_decay_bias: float = -6.5,
                 retrieval_inject: bool = False,
                 retrieval_channels: int = 0,
                 retrieval_channel_mask: Optional[Tuple[float, ...]] = None,
                 retrieval_hist_lags: int = 1,
                 per_bit_gate: bool = False,
                 dilation_residual_layers: int = 0,
                 dilation_residual_windows: Tuple[int, ...] = (),
                 dilation_residual_mlp_hidden: int = 0,
                 dilation_retr_film: bool = False,
                 inblock_dilation: bool = False,
                 core_inject: bool = False,
                 core_inject_dim: int = 0):
        super().__init__()
        if mode not in ("hidden", "logits"):
            raise ValueError(f"unknown dense long-branch mode: {mode}")
        self.mode = str(mode)
        self.config = dict(
            dim=int(dim), n_layers=int(n_layers), n_heads=int(n_heads),
            head_dim=int(head_dim), mlp_hidden=int(mlp_hidden),
            conv_kernel=int(conv_kernel), chunk=int(chunk),
            out_dim=int(out_dim), use_frontier=False,
            gate_init=float(gate_init), mode=self.mode,
            head_hid=int(head_hid), dropout=float(dropout),
            long_ctx_layers=int(long_ctx_layers),
            long_ctx_mlp_hidden=int(long_ctx_mlp_hidden),
            long_ctx_decay_bias=float(long_ctx_decay_bias),
            retrieval_inject=bool(retrieval_inject),
            retrieval_channels=int(retrieval_channels),
            retrieval_hist_lags=max(1, int(retrieval_hist_lags)),
            per_bit_gate=bool(per_bit_gate),
            dilation_residual_layers=int(dilation_residual_layers),
            dilation_residual_windows=tuple(int(w) for w in dilation_residual_windows),
            dilation_residual_mlp_hidden=int(dilation_residual_mlp_hidden),
            dilation_retr_film=bool(dilation_retr_film),
            inblock_dilation=bool(inblock_dilation),
            core_inject=bool(core_inject),
            core_inject_dim=int(core_inject_dim))
        self.bit_encoder = nn.Sequential(
            nn.Linear(8, int(dim)), nn.GELU(),
            nn.Linear(int(dim), int(dim)), nn.LayerNorm(int(dim)),
        )
        self.blocks = nn.ModuleList([
            DenseLongBlock(int(dim), n_heads=int(n_heads),
                           head_dim=int(head_dim), mlp_hidden=int(mlp_hidden),
                           conv_kernel=int(conv_kernel), chunk=int(chunk),
                           gate_init=float(gate_init),
                           dropout=float(dropout))
            for _ in range(int(n_layers))
        ])
        self.long_blocks = nn.ModuleList([
            LongContextBlock(int(dim), n_heads=int(n_heads),
                             head_dim=int(head_dim),
                             mlp_hidden=int(long_ctx_mlp_hidden),
                             chunk=int(chunk),
                             decay_bias_init=float(long_ctx_decay_bias),
                             gate_init=0.0, dropout=float(dropout))
            for _ in range(int(long_ctx_layers))
        ])
        n_gates = int(n_layers) + int(long_ctx_layers)
        if bool(retrieval_inject) and int(retrieval_channels) > 0:
            rc = int(retrieval_channels)
            self.retr_norm = nn.LayerNorm(rc * 8)
            self.retr_proj = nn.Linear(rc * 8, int(dim), bias=False)
            nn.init.zeros_(self.retr_proj.weight)
            self.retr_gates = nn.Parameter(torch.ones(n_gates))
            self.retr_bit_proj = nn.Linear(rc, int(head_hid), bias=False)
            nn.init.zeros_(self.retr_bit_proj.weight)
            self.retr_lag_proj = None
            if int(retrieval_hist_lags) > 1:
                self.retr_lag_proj = nn.ModuleList([
                    nn.Linear(rc * 8, int(dim), bias=False)
                    for _ in range(int(retrieval_hist_lags) - 1)
                ])
                for lin in self.retr_lag_proj:
                    nn.init.zeros_(lin.weight)
            if retrieval_channel_mask is not None:
                rmask = tuple(float(x) for x in retrieval_channel_mask)
                if len(rmask) != rc:
                    raise ValueError("branch retrieval mask length mismatch")
            else:
                rmask = tuple([1.0] * rc)
            self.register_buffer(
                "retrieval_channel_mask",
                torch.tensor(rmask, dtype=torch.float32),
                persistent=False)
        else:
            self.retr_norm = None
            self.retr_proj = None
            self.retr_gates = None
            self.retr_bit_proj = None
            self.retr_lag_proj = None
            self.retrieval_channel_mask = None
        self.norm_out = nn.LayerNorm(int(dim))
        if self.mode == "logits":
            self.out_proj = None
            self.bit_head = ConditionalBitHead(int(dim), hid=int(head_hid))
            # Gate is zero at init so the residual is exactly zero-impact;
            # the nonzero fresh head ensures d(loss)/d(gate) is never dead.
            self.res_gate = nn.Parameter(torch.zeros(1))
            self.out_alpha = nn.Parameter(torch.ones(1))
        else:
            self.out_proj = nn.Linear(int(dim), int(out_dim), bias=False)
            nn.init.zeros_(self.out_proj.weight)
            self.bit_head = None
            self.res_gate = None
            self.out_alpha = nn.Parameter(torch.ones(1))
        if self.mode == "logits" and bool(per_bit_gate):
            self.res_gate_bits = nn.Parameter(torch.zeros(8))
            self.res_bias_bits = nn.Parameter(torch.zeros(8))
        else:
            self.res_gate_bits = None
            self.res_bias_bits = None
        if self.mode == "logits" and int(dilation_residual_layers) > 0:
            self.dilation_residual = MultiScaleDilatedResidual(
                int(dim), windows=tuple(int(w) for w in dilation_residual_windows),
                mlp_hidden=int(dilation_residual_mlp_hidden),
                film_context_dim=(int(dim) if bool(dilation_retr_film) else 0))
        else:
            self.dilation_residual = None
        if self.mode == "logits" and bool(inblock_dilation):
            self.inblock_dilation = MultiScaleDilatedResidual(int(dim))
        else:
            self.inblock_dilation = None
        if bool(core_inject) and int(core_inject_dim) > 0:
            self.core_inject_proj = nn.Linear(int(core_inject_dim), int(dim), bias=False)
            nn.init.zeros_(self.core_inject_proj.weight)
        else:
            self.core_inject_proj = None

    def _masked_retrieval(self, retr_logits: Optional[torch.Tensor],
                          retr_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if retr_logits is None or self.retr_proj is None:
            return None
        r = retr_logits.float()
        if r.ndim == 3:
            r = r.unsqueeze(-2).expand(
                r.shape[0], r.shape[1],
                int(self.config["retrieval_channels"]), r.shape[2])
        r = r * self.retrieval_channel_mask.view(1, 1, -1, 1)
        if retr_mask is not None:
            r = r * retr_mask.float().view(r.shape[0], r.shape[1], 1, 1)
        return r

    def encode_hidden(self, input_bits: torch.Tensor,
                      retr_logits: Optional[torch.Tensor] = None,
                      retr_mask: Optional[torch.Tensor] = None,
                      side_hidden: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.bit_encoder(input_bits.float())
        if side_hidden is not None and self.core_inject_proj is not None:
            x = x + self.core_inject_proj(side_hidden.float()).to(x.dtype)
        retr_emb = None
        r = self._masked_retrieval(retr_logits, retr_mask)
        if r is not None:
            # Use only retrieval features from the previous target byte for
            # the byte-level hidden stack; current-byte conditional bit logits
            # must never enter the shared hidden state (they encode target
            # prefix bits and would leak future bits within the byte).
            zero = torch.zeros_like(r[:, :1])
            r_hist = torch.cat([zero, r[:, :-1]], dim=1)
            r_flat = r_hist.reshape(r_hist.shape[0], r_hist.shape[1], -1)
            retr_emb = self.retr_proj(
                self.retr_norm(r_flat)).to(x.dtype)
            if self.retr_lag_proj is not None:
                T_r = r.shape[1]
                for j, lin in enumerate(self.retr_lag_proj, start=2):
                    shift = min(j, T_r)
                    z = torch.zeros_like(r[:, :shift])
                    r_lag = torch.cat([z, r[:, :-shift]], dim=1)
                    rl_flat = r_lag.reshape(r_lag.shape[0], r_lag.shape[1], -1)
                    retr_emb = retr_emb + lin(
                        self.retr_norm(rl_flat)).to(x.dtype)
        n_base = len(self.blocks)
        for i, blk in enumerate(self.blocks):
            if retr_emb is not None:
                x = x + self.retr_gates[i] * retr_emb
            x = blk(x)
            if self.inblock_dilation is not None:
                x = x + self.inblock_dilation(x)
        for j, blk in enumerate(self.long_blocks):
            if retr_emb is not None:
                x = x + self.retr_gates[n_base + j] * retr_emb
            x = blk(x)
            if self.inblock_dilation is not None:
                x = x + self.inblock_dilation(x)
        if self.dilation_residual is not None:
            x = x + self.dilation_residual(x, context=retr_emb)
        return self.norm_out(x)

    def encode_bits(self, input_bits: torch.Tensor) -> torch.Tensor:
        if self.mode != "hidden":
            raise RuntimeError("encode_bits hidden mode called on logit branch")
        return self.out_alpha * self.out_proj(self.encode_hidden(input_bits))

    def logits_from_hidden(self, h: torch.Tensor,
                           target_bits: torch.Tensor,
                           retr_logits: Optional[torch.Tensor] = None,
                           retr_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.mode != "logits":
            raise RuntimeError("logits_from_hidden called on hidden branch")
        side = None
        r = self._masked_retrieval(retr_logits, retr_mask)
        if r is not None and self.retr_bit_proj is not None:
            # Per-bit retrieval conditioning: bit b sees only retrieval
            # logits for bit b at this byte (never future bits of the byte).
            side = [self.retr_bit_proj(r[:, :, :, b]).to(h.dtype)
                    for b in range(8)]
        return self.out_alpha * self.bit_head(h, target_bits, side=side)

    def _apply_res_gate(self, logits: torch.Tensor) -> torch.Tensor:
        if self.res_gate_bits is not None:
            out = logits * (self.res_gate + self.res_gate_bits).view(1, 1, 8)
            if self.res_bias_bits is not None:
                out = out + self.res_bias_bits.view(1, 1, 8)
            return out
        return self.res_gate * logits

    def forward_logits(self, input_bits: torch.Tensor,
                       target_bits: Optional[torch.Tensor] = None,
                       retr_logits: Optional[torch.Tensor] = None,
                       retr_mask: Optional[torch.Tensor] = None,
                       side_hidden: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.mode != "logits":
            raise RuntimeError("forward_logits called on hidden branch")
        if target_bits is None:
            raise ValueError("logit branch requires target_bits for prefix conditioning")
        h = self.encode_hidden(input_bits, retr_logits, retr_mask, side_hidden=side_hidden)
        return self.logits_from_hidden(
            h, target_bits, retr_logits=retr_logits, retr_mask=retr_mask)

    def forward(self, input_bits: torch.Tensor,
                target_bits: Optional[torch.Tensor] = None,
                retr_logits: Optional[torch.Tensor] = None,
                retr_mask: Optional[torch.Tensor] = None,
                side_hidden: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.mode == "logits":
            return self._apply_res_gate(self.forward_logits(
                input_bits, target_bits, retr_logits, retr_mask, side_hidden=side_hidden))
        return self.encode_bits(input_bits)

    def forward_with_hidden(self, input_bits: torch.Tensor,
                            target_bits: torch.Tensor,
                            retr_logits: Optional[torch.Tensor] = None,
                            retr_mask: Optional[torch.Tensor] = None,
                            side_hidden: Optional[torch.Tensor] = None):
        if self.mode != "logits":
            raise RuntimeError("forward_with_hidden called on hidden branch")
        h = self.encode_hidden(input_bits, retr_logits, retr_mask, side_hidden=side_hidden)
        return (self._apply_res_gate(self.logits_from_hidden(
            h, target_bits, retr_logits=retr_logits, retr_mask=retr_mask)), h)


# ---------------------------------------------------------------------------
# Bit-core conditional residual fusion + orthogonality
# ---------------------------------------------------------------------------
class TemporalRetrievalBlock(nn.Module):
    """Causal bit-time dilated conv + SwiGLU block over retrieval signals."""

    def __init__(self, dim: int, kernel: int = 3,
                 dilations: Tuple[int, ...] = (1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.norm_conv = nn.LayerNorm(dim)
        self.conv = CausalDilatedDWConv(dim, kernel=kernel, dilations=dilations)
        self.alpha_conv = nn.Parameter(torch.zeros(1))
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = SwiGLUMLP(dim, dim * 2)
        self.alpha_mlp = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.alpha_conv * self.conv(self.norm_conv(x))
        x = x + self.alpha_mlp * self.mlp(self.norm_mlp(x))
        return x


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
                 wide_hid: int = 0,
                 temporal_dim: int = 0,
                 temporal_layers: int = 2,
                 temporal_dilations: Tuple[int, ...] = (1, 2, 4, 8, 16, 32),
                 temporal_kernel: int = 3,
                 temporal_long_dilations: Tuple[int, ...] = (),
                 temporal_long_layers: int = 0,
                 temporal_wide_dim: int = 0,
                 temporal_wide_layers: int = 2,
                 temporal_wide_dilations: Tuple[int, ...] = (1, 2, 4, 8, 16, 32),
                 temporal_wide_long_dilations: Tuple[int, ...] = (64, 128, 256, 512, 1024),
                 temporal_wide_long_layers: int = 2,
                 temporal_wide_kernel: int = 3,
                 temporal_ultra_dim: int = 0,
                 temporal_ultra_layers: int = 2,
                 temporal_ultra_dilations: Tuple[int, ...] = (1, 4, 16, 64, 256, 1024, 2048, 4096),
                 temporal_ultra_kernel: int = 3,
                 temporal_ultra_windows: Tuple[int, ...] = (64, 256, 1024, 4096),
                 long_dim: int = 0,
                 deep_hid: int = 0,
                 deep_extra_layers: int = 0,
                 rich_head_hid: int = 0,
                 rich_channels: int = 0,
                 hidden_dilation: bool = False):
        super().__init__()
        self.long_dim = int(long_dim)
        self.deep_hid = int(deep_hid)
        self.deep_extra_layers = int(deep_extra_layers)
        self.rich_head_hid = int(rich_head_hid)
        self.rich_channels = int(rich_channels)
        self.use_bayes_fusion = bool(use_bayes_fusion)
        self.fusion_hash_enabled = bool(fusion_hash_enabled)
        self.include_hash_memory = bool(include_hash_memory)
        self.wide_hid = int(wide_hid)
        self.temporal_dim = int(temporal_dim)
        self.temporal_layers = int(temporal_layers)
        self.temporal_dilations = tuple(int(x) for x in temporal_dilations)
        self.temporal_kernel = int(temporal_kernel)
        self.temporal_long_dilations = tuple(int(x) for x in temporal_long_dilations)
        self.temporal_long_layers = int(temporal_long_layers)
        self.temporal_wide_dim = int(temporal_wide_dim)
        self.temporal_wide_layers = int(temporal_wide_layers)
        self.temporal_wide_dilations = tuple(int(x) for x in temporal_wide_dilations)
        self.temporal_wide_long_dilations = tuple(int(x) for x in temporal_wide_long_dilations)
        self.temporal_wide_long_layers = int(temporal_wide_long_layers)
        self.temporal_wide_kernel = int(temporal_wide_kernel)
        self.temporal_ultra_dim = int(temporal_ultra_dim)
        self.temporal_ultra_layers = int(temporal_ultra_layers)
        self.temporal_ultra_dilations = tuple(int(x) for x in temporal_ultra_dilations)
        self.temporal_ultra_kernel = int(temporal_ultra_kernel)
        self.temporal_ultra_windows = tuple(int(x) for x in temporal_ultra_windows)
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
            wide_hid=int(wide_hid),
            temporal_dim=int(temporal_dim),
            temporal_layers=int(temporal_layers),
            temporal_dilations=list(int(x) for x in temporal_dilations),
            temporal_kernel=int(temporal_kernel),
            temporal_long_dilations=list(int(x) for x in temporal_long_dilations),
            temporal_long_layers=int(temporal_long_layers),
            temporal_wide_dim=int(temporal_wide_dim),
            temporal_wide_layers=int(temporal_wide_layers),
            temporal_wide_dilations=list(int(x) for x in temporal_wide_dilations),
            temporal_wide_long_dilations=list(int(x) for x in temporal_wide_long_dilations),
            temporal_wide_long_layers=int(temporal_wide_long_layers),
            temporal_wide_kernel=int(temporal_wide_kernel),
            temporal_ultra_dim=int(temporal_ultra_dim),
            temporal_ultra_layers=int(temporal_ultra_layers),
            temporal_ultra_dilations=list(int(x) for x in temporal_ultra_dilations),
            temporal_ultra_kernel=int(temporal_ultra_kernel),
            temporal_ultra_windows=list(int(x) for x in temporal_ultra_windows),
            long_dim=int(long_dim), deep_hid=int(deep_hid),
            rich_head_hid=int(rich_head_hid),
            rich_channels=int(rich_channels),
            hidden_dilation=bool(hidden_dilation))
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
        if self.long_dim > 0:
            self.long_proj = nn.Linear(int(self.long_dim), h, bias=False)
            nn.init.zeros_(self.long_proj.weight)
        else:
            self.long_proj = None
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
        if self.temporal_dim > 0:
            dt = self.temporal_dim
            temp_in_dim = self.n_retrieval_channels + 14
            self.temp_in_proj = nn.Linear(temp_in_dim, dt)
            self.temp_bit_emb = nn.Parameter(torch.zeros(8, dt))
            self.temp_in_norm = nn.LayerNorm(dt)
            self.temp_blocks = nn.ModuleList([
                TemporalRetrievalBlock(dt, kernel=self.temporal_kernel,
                                       dilations=self.temporal_dilations)
                for _ in range(max(1, self.temporal_layers))
            ])
            if self.temporal_long_dilations and self.temporal_long_layers > 0:
                self.temp_long_blocks = nn.ModuleList([
                    TemporalRetrievalBlock(dt, kernel=self.temporal_kernel,
                                           dilations=self.temporal_long_dilations)
                    for _ in range(self.temporal_long_layers)
                ])
            else:
                self.temp_long_blocks = None
            self.temp_input_proj = nn.Linear(8, dt, bias=False)
            nn.init.zeros_(self.temp_input_proj.weight)
            self.temp_u_proj = nn.Linear(h, dt, bias=False)
            nn.init.zeros_(self.temp_u_proj.weight)
            self.temp_out_norm = nn.LayerNorm(dt)
            self.temp_h_proj = nn.ModuleList([
                nn.Linear(dt, h, bias=False) for _ in range(8)
            ])
            for lin in self.temp_h_proj:
                nn.init.zeros_(lin.weight)
            self.temp_out = nn.ModuleList([nn.Linear(dt, 1) for _ in range(8)])
            for lin in self.temp_out:
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
            self.temp_attn = nn.ModuleList([
                nn.Linear(dt, 1 + self.n_retrieval_channels) for _ in range(8)
            ])
            for lin in self.temp_attn:
                nn.init.normal_(lin.weight, std=0.02)
                nn.init.zeros_(lin.bias)
            self.temp_attn_scale = nn.Parameter(torch.zeros(8))
        else:
            self.temp_in_proj = None
            self.temp_bit_emb = None
            self.temp_in_norm = None
            self.temp_blocks = None
            self.temp_long_blocks = None
            self.temp_input_proj = None
            self.temp_u_proj = None
            self.temp_out_norm = None
            self.temp_h_proj = None
            self.temp_out = None
            self.temp_attn = None
            self.temp_attn_scale = None
        if self.temporal_wide_dim > 0:
            dw = self.temporal_wide_dim
            temp_wide_in_dim = 2 * self.n_retrieval_channels + 14
            self.temp_wide_in_proj = nn.Linear(temp_wide_in_dim, dw)
            self.temp_wide_bit_emb = nn.Parameter(torch.zeros(8, dw))
            self.temp_wide_in_norm = nn.LayerNorm(dw)
            self.temp_wide_blocks = nn.ModuleList([
                TemporalRetrievalBlock(dw, kernel=self.temporal_wide_kernel,
                                       dilations=self.temporal_wide_dilations)
                for _ in range(max(1, self.temporal_wide_layers))
            ])
            if (self.temporal_wide_long_dilations
                    and self.temporal_wide_long_layers > 0):
                self.temp_wide_long_blocks = nn.ModuleList([
                    TemporalRetrievalBlock(
                        dw, kernel=self.temporal_wide_kernel,
                        dilations=self.temporal_wide_long_dilations)
                    for _ in range(self.temporal_wide_long_layers)
                ])
            else:
                self.temp_wide_long_blocks = None
            self.temp_wide_input_proj = nn.Linear(8, dw, bias=False)
            nn.init.zeros_(self.temp_wide_input_proj.weight)
            self.temp_wide_u_proj = nn.Linear(h, dw, bias=False)
            nn.init.zeros_(self.temp_wide_u_proj.weight)
            self.temp_wide_out_norm = nn.LayerNorm(dw)
            self.temp_wide_h_proj = nn.ModuleList([
                nn.Linear(dw, h, bias=False) for _ in range(8)
            ])
            for lin in self.temp_wide_h_proj:
                nn.init.zeros_(lin.weight)
            self.temp_wide_out = nn.ModuleList(
                [nn.Linear(dw, 1) for _ in range(8)])
            for lin in self.temp_wide_out:
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
            self.temp_wide_attn = nn.ModuleList([
                nn.Linear(dw, 1 + self.n_retrieval_channels) for _ in range(8)
            ])
            for lin in self.temp_wide_attn:
                nn.init.normal_(lin.weight, std=0.02)
                nn.init.zeros_(lin.bias)
            self.temp_wide_attn_scale = nn.Parameter(torch.zeros(8))
        else:
            self.temp_wide_in_proj = None
            self.temp_wide_bit_emb = None
            self.temp_wide_in_norm = None
            self.temp_wide_blocks = None
            self.temp_wide_long_blocks = None
            self.temp_wide_input_proj = None
            self.temp_wide_u_proj = None
            self.temp_wide_out_norm = None
            self.temp_wide_h_proj = None
            self.temp_wide_out = None
            self.temp_wide_attn = None
            self.temp_wide_attn_scale = None
        if self.temporal_ultra_dim > 0:
            du = self.temporal_ultra_dim
            temp_ultra_in_dim = 2 * self.n_retrieval_channels + 14
            self.temp_ultra_in_proj = nn.Linear(temp_ultra_in_dim, du)
            self.temp_ultra_bit_emb = nn.Parameter(torch.zeros(8, du))
            self.temp_ultra_in_norm = nn.LayerNorm(du)
            self.temp_ultra_blocks = nn.ModuleList([
                TemporalRetrievalBlock(du, kernel=self.temporal_ultra_kernel,
                                       dilations=self.temporal_ultra_dilations)
                for _ in range(max(1, self.temporal_ultra_layers))
            ])
            self.temp_ultra_input_proj = nn.Linear(8, du, bias=False)
            nn.init.zeros_(self.temp_ultra_input_proj.weight)
            self.temp_ultra_u_proj = nn.Linear(h, du, bias=False)
            nn.init.zeros_(self.temp_ultra_u_proj.weight)
            self.temp_ultra_win_proj = nn.ModuleList([
                nn.Linear(du, du, bias=False) for _ in range(len(self.temporal_ultra_windows))
            ])
            for lin in self.temp_ultra_win_proj:
                nn.init.zeros_(lin.weight)
            self.temp_ultra_out_norm = nn.LayerNorm(du)
            self.temp_ultra_h_proj = nn.ModuleList([
                nn.Linear(du, h, bias=False) for _ in range(8)
            ])
            for lin in self.temp_ultra_h_proj:
                nn.init.zeros_(lin.weight)
            self.temp_ultra_out = nn.ModuleList([nn.Linear(du, 1) for _ in range(8)])
            for lin in self.temp_ultra_out:
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
            self.temp_ultra_attn = nn.ModuleList([
                nn.Linear(du, 1 + self.n_retrieval_channels) for _ in range(8)
            ])
            for lin in self.temp_ultra_attn:
                nn.init.normal_(lin.weight, std=0.02)
                nn.init.zeros_(lin.bias)
            self.temp_ultra_attn_scale = nn.Parameter(torch.zeros(8))
        else:
            self.temp_ultra_in_proj = None
            self.temp_ultra_bit_emb = None
            self.temp_ultra_in_norm = None
            self.temp_ultra_blocks = None
            self.temp_ultra_input_proj = None
            self.temp_ultra_u_proj = None
            self.temp_ultra_win_proj = None
            self.temp_ultra_out_norm = None
            self.temp_ultra_h_proj = None
            self.temp_ultra_out = None
            self.temp_ultra_attn = None
            self.temp_ultra_attn_scale = None
        if self.deep_hid > 0:
            din = h + self.n_retrieval_channels + 1 + 1 + 8
            if self.temporal_dim > 0:
                din += self.temporal_dim
            if self.temporal_wide_dim > 0:
                din += self.temporal_wide_dim
            if self.temporal_ultra_dim > 0:
                din += self.temporal_ultra_dim
            if self.long_dim > 0:
                self.deep_long_proj = nn.Linear(self.long_dim, h, bias=False)
                din += h
            else:
                self.deep_long_proj = None
            self.deep_in_dim = int(din)
            dh = int(self.deep_hid)
            self.deep_net = nn.Sequential(
                nn.LayerNorm(self.deep_in_dim),
                nn.Linear(self.deep_in_dim, dh), nn.GELU(),
                nn.Linear(dh, dh), nn.GELU(),
                nn.Linear(dh, dh), nn.GELU(),
            )
            self.deep_out_w = nn.Parameter(torch.zeros(8, dh))
            self.deep_out_b = nn.Parameter(torch.zeros(8))
            self.deep_alpha = nn.Parameter(torch.ones(1))
            self.deep_extra = None
            if int(deep_extra_layers) > 0:
                self.deep_extra = nn.ModuleList([
                    nn.Sequential(
                        nn.LayerNorm(dh), nn.Linear(dh, dh), nn.GELU(),
                        nn.Linear(dh, dh))
                    for _ in range(int(deep_extra_layers))
                ])
                for blk in self.deep_extra:
                    nn.init.zeros_(blk[-1].weight)
                    nn.init.zeros_(blk[-1].bias)
        else:
            self.deep_long_proj = None
            self.deep_in_dim = 0
            self.deep_net = None
            self.deep_out_w = None
            self.deep_out_b = None
            self.deep_alpha = None
            self.deep_extra = None
        if self.rich_head_hid > 0 and self.rich_channels > 0:
            rdin = h + self.rich_channels + 1 + 1 + 8
            self.rich_in_dim = int(rdin)
            rh = int(self.rich_head_hid)
            self.rich_net = nn.Sequential(
                nn.LayerNorm(self.rich_in_dim),
                nn.Linear(self.rich_in_dim, rh), nn.GELU(),
                nn.Linear(rh, rh), nn.GELU(),
                nn.Linear(rh, rh), nn.GELU(),
            )
            self.rich_out_w = nn.Parameter(torch.zeros(8, rh))
            self.rich_out_b = nn.Parameter(torch.zeros(8))
            self.rich_alpha = nn.Parameter(torch.ones(1))
        else:
            self.rich_in_dim = 0
            self.rich_net = None
            self.rich_out_w = None
            self.rich_out_b = None
            self.rich_alpha = None
        self.hidden_dilation = (MultiScaleDilatedResidual(h)
                                if bool(hidden_dilation) else None)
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

    def _temporal_features(self, retr: torch.Tensor, core_logits: torch.Tensor,
                           target_prefix: torch.Tensor,
                           mask: torch.Tensor,
                           input_bits: Optional[torch.Tensor] = None,
                           u_hidden: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Build strictly bit-causal temporal retrieval state [B,T,8,dt]."""
        B, T, R, _ = retr.shape
        dtype = retr.dtype
        mask_f = mask.to(dtype)
        zero_stats = torch.zeros((B, T, 4), device=retr.device, dtype=dtype)
        feats = []
        for b in range(8):
            rb = retr[..., b] * mask_f.unsqueeze(-1)
            cb = core_logits[..., b].to(dtype).unsqueeze(-1)
            p = torch.zeros_like(target_prefix, dtype=dtype)
            if b > 0:
                p[..., :b] = target_prefix[..., :b].to(dtype)
            if R > 0:
                mean = rb.mean(dim=-1, keepdim=True)
                var = (rb * rb).mean(dim=-1, keepdim=True) - mean * mean
                std = var.clamp_min(0.0).sqrt()
                mx = rb.amax(dim=-1, keepdim=True)
                mn = rb.amin(dim=-1, keepdim=True)
                stats = torch.cat([mean, std, mx, mn], dim=-1)
            else:
                stats = zero_stats
            feats.append(torch.cat([
                rb, cb, mask_f.unsqueeze(-1), p, stats
            ], dim=-1))
        # Flatten byte-major bit-time order: step (t,b) precedes (t,b+1).
        f = torch.stack(feats, dim=2).reshape(B, T * 8, -1)
        x = self.temp_in_proj(f)
        bit_emb = (self.temp_bit_emb.to(x.dtype).view(1, 8, -1)
                   .expand(B, T, 8, -1).reshape(B, T * 8, -1))
        x = self.temp_in_norm(x + bit_emb)
        if input_bits is not None and self.temp_input_proj is not None:
            ip = self.temp_input_proj(input_bits.to(x.dtype))
            x = x + (ip.unsqueeze(2).expand(B, T, 8, -1)
                     .reshape(B, T * 8, -1))
        if u_hidden is not None and self.temp_u_proj is not None:
            up = self.temp_u_proj(u_hidden.to(x.dtype))
            x = x + (up.unsqueeze(2).expand(B, T, 8, -1)
                     .reshape(B, T * 8, -1))
        for blk in self.temp_blocks:
            x = blk(x)
        if self.temp_long_blocks is not None:
            for blk in self.temp_long_blocks:
                x = blk(x)
        x = self.temp_out_norm(x)
        return x.reshape(B, T, 8, -1)

    def _temporal_wide_features(self, retr: torch.Tensor,
                                core_logits: torch.Tensor,
                                target_prefix: torch.Tensor,
                                mask: torch.Tensor,
                                input_bits: Optional[torch.Tensor] = None,
                                u_hidden: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Wider causal bit-time temporal branch with probability channel features."""
        B, T, R, _ = retr.shape
        dtype = retr.dtype
        mask_f = mask.to(dtype)
        zero_stats = torch.zeros((B, T, 4), device=retr.device, dtype=dtype)
        feats = []
        for b in range(8):
            rb = retr[..., b] * mask_f.unsqueeze(-1)
            prob_b = torch.sigmoid(rb) * mask_f.unsqueeze(-1)
            cb = core_logits[..., b].to(dtype).unsqueeze(-1)
            p = torch.zeros_like(target_prefix, dtype=dtype)
            if b > 0:
                p[..., :b] = target_prefix[..., :b].to(dtype)
            if R > 0:
                mean = rb.mean(dim=-1, keepdim=True)
                var = (rb * rb).mean(dim=-1, keepdim=True) - mean * mean
                std = var.clamp_min(0.0).sqrt()
                mx = rb.amax(dim=-1, keepdim=True)
                mn = rb.amin(dim=-1, keepdim=True)
                stats = torch.cat([mean, std, mx, mn], dim=-1)
            else:
                stats = zero_stats
            feats.append(torch.cat([
                rb, prob_b, cb, mask_f.unsqueeze(-1), p, stats
            ], dim=-1))
        f = torch.stack(feats, dim=2).reshape(B, T * 8, -1)
        x = self.temp_wide_in_proj(f)
        bit_emb = (self.temp_wide_bit_emb.to(x.dtype).view(1, 8, -1)
                   .expand(B, T, 8, -1).reshape(B, T * 8, -1))
        x = self.temp_wide_in_norm(x + bit_emb)
        if input_bits is not None and self.temp_wide_input_proj is not None:
            ip = self.temp_wide_input_proj(input_bits.to(x.dtype))
            x = x + (ip.unsqueeze(2).expand(B, T, 8, -1)
                     .reshape(B, T * 8, -1))
        if u_hidden is not None and self.temp_wide_u_proj is not None:
            up = self.temp_wide_u_proj(u_hidden.to(x.dtype))
            x = x + (up.unsqueeze(2).expand(B, T, 8, -1)
                     .reshape(B, T * 8, -1))
        for blk in self.temp_wide_blocks:
            x = blk(x)
        if self.temp_wide_long_blocks is not None:
            for blk in self.temp_wide_long_blocks:
                x = blk(x)
        x = self.temp_wide_out_norm(x)
        return x.reshape(B, T, 8, -1)

    def _temporal_ultra_features(self, retr: torch.Tensor,
                                 core_logits: torch.Tensor,
                                 target_prefix: torch.Tensor,
                                 mask: torch.Tensor,
                                 input_bits: Optional[torch.Tensor] = None,
                                 u_hidden: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Long-context temporal branch with ultra-long dilations + causal windows."""
        B, T, R, _ = retr.shape
        dtype = retr.dtype
        mask_f = mask.to(dtype)
        zero_stats = torch.zeros((B, T, 4), device=retr.device, dtype=dtype)
        feats = []
        for b in range(8):
            rb = retr[..., b] * mask_f.unsqueeze(-1)
            prob_b = torch.sigmoid(rb) * mask_f.unsqueeze(-1)
            cb = core_logits[..., b].to(dtype).unsqueeze(-1)
            p = torch.zeros_like(target_prefix, dtype=dtype)
            if b > 0:
                p[..., :b] = target_prefix[..., :b].to(dtype)
            if R > 0:
                mean = rb.mean(dim=-1, keepdim=True)
                var = (rb * rb).mean(dim=-1, keepdim=True) - mean * mean
                std = var.clamp_min(0.0).sqrt()
                mx = rb.amax(dim=-1, keepdim=True)
                mn = rb.amin(dim=-1, keepdim=True)
                stats = torch.cat([mean, std, mx, mn], dim=-1)
            else:
                stats = zero_stats
            feats.append(torch.cat([
                rb, prob_b, cb, mask_f.unsqueeze(-1), p, stats
            ], dim=-1))
        f = torch.stack(feats, dim=2).reshape(B, T * 8, -1)
        x = self.temp_ultra_in_proj(f)
        bit_emb = (self.temp_ultra_bit_emb.to(x.dtype).view(1, 8, -1)
                   .expand(B, T, 8, -1).reshape(B, T * 8, -1))
        x = self.temp_ultra_in_norm(x + bit_emb)
        if input_bits is not None and self.temp_ultra_input_proj is not None:
            ip = self.temp_ultra_input_proj(input_bits.to(x.dtype))
            x = x + (ip.unsqueeze(2).expand(B, T, 8, -1)
                     .reshape(B, T * 8, -1))
        if u_hidden is not None and self.temp_ultra_u_proj is not None:
            up = self.temp_ultra_u_proj(u_hidden.to(x.dtype))
            x = x + (up.unsqueeze(2).expand(B, T, 8, -1)
                     .reshape(B, T * 8, -1))
        for blk in self.temp_ultra_blocks:
            x = blk(x)
        if self.temporal_ultra_windows and self.temp_ultra_win_proj is not None:
            xf = x.float()
            L = xf.shape[1]
            cs = torch.cumsum(xf, dim=1)
            pos = torch.arange(1, L + 1, device=x.device, dtype=torch.float32).view(1, L, 1)
            for wi, w in enumerate(self.temporal_ultra_windows):
                if w <= 0 or w > L:
                    avg = cs / pos
                else:
                    prev = cs[:, :-w, :]
                    shifted = cs.clone()
                    shifted[:, :w, :] = 0.0
                    shifted[:, w:, :] = shifted[:, w:, :] - prev
                    denom = pos.clamp(max=float(w))
                    avg = shifted / denom
                x = x + self.temp_ultra_win_proj[wi](avg.to(x.dtype))
        x = self.temp_ultra_out_norm(x)
        return x.reshape(B, T, 8, -1)

    def forward_projected(self, pc: torch.Tensor, pn: torch.Tensor,
                          pb: torch.Tensor, target_prefix: torch.Tensor,
                          core_logits: torch.Tensor,
                          retr_logits: Optional[torch.Tensor] = None,
                          retr_mask: Optional[torch.Tensor] = None,
                          hash_feat: Optional[torch.Tensor] = None,
                          input_bits: Optional[torch.Tensor] = None,
                          long_hidden: Optional[torch.Tensor] = None) -> torch.Tensor:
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
        if self.long_proj is not None and long_hidden is not None:
            u = u + self.long_proj(long_hidden).to(u.dtype)
        if self.hidden_dilation is not None:
            u = u + self.hidden_dilation(u)
        if hash_feat is not None and self.fusion_hash_enabled:
            u = u + self.alpha_hash * hash_feat.to(u.dtype)
        temp_ctx = (self._temporal_features(
            retr, core_logits, target_prefix, mask,
            input_bits=input_bits, u_hidden=u)
            if self.temporal_dim > 0 else None)
        temp_wide_ctx = (self._temporal_wide_features(
            retr, core_logits, target_prefix, mask,
            input_bits=input_bits, u_hidden=u)
            if self.temporal_wide_dim > 0 else None)
        temp_ultra_ctx = (self._temporal_ultra_features(
            retr, core_logits, target_prefix, mask,
            input_bits=input_bits, u_hidden=u)
            if self.temporal_ultra_dim > 0 else None)
        deep_long = None
        if self.deep_net is not None and self.deep_long_proj is not None:
            if long_hidden is not None:
                deep_long = self.deep_long_proj(long_hidden).to(u.dtype)
            else:
                deep_long = torch.zeros(
                    (B, T, u.shape[-1]), device=u.device, dtype=u.dtype)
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
            ctx_b = None
            if temp_ctx is not None:
                ctx_b = temp_ctx[:, :, b, :]
                z = z + self.temp_h_proj[b](ctx_b).to(z.dtype)
            ctxw_b = None
            if temp_wide_ctx is not None:
                ctxw_b = temp_wide_ctx[:, :, b, :]
                z = z + self.temp_wide_h_proj[b](ctxw_b).to(z.dtype)
            ctxu_b = None
            if temp_ultra_ctx is not None:
                ctxu_b = temp_ultra_ctx[:, :, b, :]
                z = z + self.temp_ultra_h_proj[b](ctxu_b).to(z.dtype)
            feat = self.net(z)
            delta = (feat * self.out_w[b].view(1, 1, -1)).sum(-1) + self.out_b[b]
            if ctx_b is not None:
                delta = delta + self.temp_out[b](ctx_b).to(delta.dtype).squeeze(-1)
            if ctxw_b is not None:
                delta = delta + self.temp_wide_out[b](ctxw_b).to(delta.dtype).squeeze(-1)
            if ctxu_b is not None:
                delta = delta + self.temp_ultra_out[b](ctxu_b).to(delta.dtype).squeeze(-1)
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
            if ctx_b is not None and R > 0:
                scores = self.temp_attn[b](ctx_b)
                scores_retr = scores[..., 1:].masked_fill(
                    (mask.unsqueeze(-1) <= 0.0).expand_as(scores[..., 1:]), -1e4)
                scores = torch.cat([scores[..., :1], scores_retr], dim=-1)
                w = torch.softmax(scores.float(), dim=-1).to(base_b.dtype)
                experts = torch.cat([
                    core_logits[..., b:b + 1].to(w.dtype),
                    retr[..., :, b].to(w.dtype),
                ], dim=-1)
                mix = (w * experts).sum(-1)
                base_b = base_b + self.temp_attn_scale[b].to(base_b.dtype) * (
                    mix - core_logits[..., b].to(base_b.dtype))
            if ctxw_b is not None and R > 0:
                scoresw = self.temp_wide_attn[b](ctxw_b)
                scoresw_retr = scoresw[..., 1:].masked_fill(
                    (mask.unsqueeze(-1) <= 0.0).expand_as(scoresw[..., 1:]), -1e4)
                scoresw = torch.cat([scoresw[..., :1], scoresw_retr], dim=-1)
                ww = torch.softmax(scoresw.float(), dim=-1).to(base_b.dtype)
                expertsw = torch.cat([
                    core_logits[..., b:b + 1].to(ww.dtype),
                    retr[..., :, b].to(ww.dtype),
                ], dim=-1)
                mixw = (ww * expertsw).sum(-1)
                base_b = base_b + self.temp_wide_attn_scale[b].to(base_b.dtype) * (
                    mixw - core_logits[..., b].to(base_b.dtype))
            if ctxu_b is not None and R > 0:
                scoresu = self.temp_ultra_attn[b](ctxu_b)
                scoresu_retr = scoresu[..., 1:].masked_fill(
                    (mask.unsqueeze(-1) <= 0.0).expand_as(scoresu[..., 1:]), -1e4)
                scoresu = torch.cat([scoresu[..., :1], scoresu_retr], dim=-1)
                wu = torch.softmax(scoresu.float(), dim=-1).to(base_b.dtype)
                expertsu = torch.cat([
                    core_logits[..., b:b + 1].to(wu.dtype),
                    retr[..., :, b].to(wu.dtype),
                ], dim=-1)
                mixu = (wu * expertsu).sum(-1)
                base_b = base_b + self.temp_ultra_attn_scale[b].to(base_b.dtype) * (
                    mixu - core_logits[..., b].to(base_b.dtype))
            if self.deep_net is not None:
                parts = [
                    z,
                    retr[..., :, b].to(z.dtype),
                    core_logits[..., b:b + 1].to(z.dtype),
                    mask.unsqueeze(-1).to(z.dtype),
                    p.to(z.dtype),
                ]
                if ctx_b is not None:
                    parts.append(ctx_b.to(z.dtype))
                if ctxw_b is not None:
                    parts.append(ctxw_b.to(z.dtype))
                if ctxu_b is not None:
                    parts.append(ctxu_b.to(z.dtype))
                if self.deep_long_proj is not None:
                    parts.append(deep_long.to(z.dtype))
                fd = self.deep_net(torch.cat(parts, dim=-1))
                if self.deep_extra is not None:
                    fe = fd
                    for blk in self.deep_extra:
                        fe = fe + blk(fe)
                    fd = fe
                dd = ((fd * self.deep_out_w[b].to(fd.dtype).view(1, 1, -1)).sum(-1)
                      + self.deep_out_b[b].to(fd.dtype))
                dd = 4.0 * torch.tanh(dd.float() / 4.0)
                base_b = (base_b
                          + self.deep_alpha.to(base_b.dtype)
                          * dd.to(base_b.dtype))
            if self.rich_net is not None and R >= self.rich_channels:
                rich_part = retr[..., R - self.rich_channels:R, b].to(z.dtype)
                r_in = torch.cat([
                    z,
                    rich_part,
                    core_logits[..., b:b + 1].to(z.dtype),
                    mask.unsqueeze(-1).to(z.dtype),
                    p.to(z.dtype),
                ], dim=-1)
                rf = self.rich_net(r_in)
                rd = ((rf * self.rich_out_w[b].to(rf.dtype).view(1, 1, -1)).sum(-1)
                      + self.rich_out_b[b].to(rf.dtype))
                rd = 4.0 * torch.tanh(rd.float() / 4.0)
                base_b = (base_b
                          + self.rich_alpha.to(base_b.dtype)
                          * rd.to(base_b.dtype))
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
def byte_logits_to_conditional_bit_logits(byte_logits: torch.Tensor,
                                          target_bits: torch.Tensor) -> torch.Tensor:
    """Convert [B,T,256] next-byte logits to [B,T,8] conditional bit logits.

    Bit b conditions only on target prefix bits < b, matching the bit-first
    conditional head.  This lets a next-byte definition memory feed the same
    conditional-bit path as the rest of the model.
    """
    B, T, V = byte_logits.shape
    if V != 256:
        raise ValueError(f"expected 256 byte classes, got {V}")
    lp = F.log_softmax(byte_logits.float(), dim=-1)
    tb = (target_bits > 0.5).long()
    prefix = torch.zeros((B, T), device=byte_logits.device, dtype=torch.long)
    outs = []
    for b in range(8):
        half = 1 << (7 - b)
        g = lp.view(B, T, 1 << b, 2, half)
        idx = prefix.view(B, T, 1, 1, 1).expand(B, T, 1, 2, half)
        sel = g.gather(2, idx).squeeze(2)  # [B,T,2,half]
        lse0 = torch.logsumexp(sel[:, :, 0, :], dim=-1)
        lse1 = torch.logsumexp(sel[:, :, 1, :], dim=-1)
        outs.append(lse1 - lse0)
        if b < 7:
            prefix = (prefix << 1) | tb[:, :, b]
    return torch.stack(outs, dim=-1)


class ActiveDefinitionMemory(nn.Module):
    """Persistent content-addressed definition memory with active writes.

    Each slot stores a normalized projected context key and a 256-way next-byte
    logit value.  Reading performs top-k cosine attention over Written slots,
    converts the retrieved next-byte distribution into conditional bit logits,
    and adds a per-bit gated residual to the unified bit path.  ``read_gate``
    is zero-initialized for exact zero-impact checkpoint upgrades.

    ``write_entries`` actively stores (context key, target byte) entries into
    free slots, or updates low-usage slots using EMA when full.  Calling it on
    WordNet definition contexts seeds the architecture with explicit stored
    definitions while base model weights stay frozen.
    """

    def __init__(self, query_dim: int = 1024, slots: int = 8192,
                 key_dim: int = 128, topk: int = 8, value_dim: int = 256,
                 chunk: int = 256, concept_capacity: int = 0):
        super().__init__()
        self.query_dim = int(query_dim)
        self.slots = int(slots)
        self.key_dim = int(key_dim)
        self.topk = int(topk)
        self.value_dim = int(value_dim)
        self.chunk = int(chunk)
        self.concept_capacity = int(concept_capacity)
        self.config = dict(
            query_dim=self.query_dim, slots=self.slots, key_dim=self.key_dim,
            topk=self.topk, value_dim=self.value_dim, chunk=self.chunk,
            concept_capacity=self.concept_capacity)
        self.query_proj = nn.Linear(self.query_dim, self.key_dim, bias=False)
        nn.init.normal_(self.query_proj.weight,
                        std=1.0 / math.sqrt(float(self.query_dim)))
        self.keys = nn.Parameter(torch.randn(self.slots, self.key_dim) * 0.02)
        self.values = nn.Parameter(torch.zeros(self.slots, self.value_dim))
        self.read_gate = nn.Parameter(torch.zeros(8))
        self.log_temp = nn.Parameter(torch.tensor(math.log(8.0)))
        self.trust_proj = nn.Linear(self.query_dim, 1, bias=True)
        nn.init.zeros_(self.trust_proj.weight)
        nn.init.zeros_(self.trust_proj.bias)
        self.sim_scale = nn.Parameter(torch.zeros(1))
        self.sim_bias = nn.Parameter(torch.zeros(1))
        # Causal multi-window query superposition (zero-init = exact v70 parity).
        self.superpos_windows = (8, 32, 128)
        self.superpos_gates = nn.Parameter(torch.zeros(len(self.superpos_windows)))
        # Unknown/novelty slot and semantic superposition fallback (zero-init).
        self.unknown_proj = nn.Linear(self.query_dim, 1, bias=True)
        nn.init.zeros_(self.unknown_proj.weight)
        nn.init.zeros_(self.unknown_proj.bias)
        self.unknown_mix = nn.Parameter(torch.zeros(1))
        self.unknown_value = nn.Parameter(torch.zeros(self.value_dim))
        self.novelty_conf_scale = nn.Parameter(torch.zeros(1))
        self.novelty_sim_scale = nn.Parameter(torch.zeros(1))
        self.novelty_entropy_scale = nn.Parameter(torch.zeros(1))
        self.novelty_margin_scale = nn.Parameter(torch.zeros(1))
        self.novelty_rawsim_scale = nn.Parameter(torch.zeros(1))
        self.novelty_concept_scale = nn.Parameter(torch.zeros(1))
        self.register_buffer("collapse_threshold", torch.tensor(0.5))
        self.register_buffer("slot_used", torch.zeros(self.slots))
        self.register_buffer("slot_writes", torch.zeros(self.slots))
        self.register_buffer("slot_protected", torch.zeros(self.slots))
        if self.concept_capacity > 0:
            self.concept_keys = nn.Parameter(
                torch.zeros(self.concept_capacity, self.key_dim))
            self.register_buffer("concept_used",
                                 torch.zeros(self.concept_capacity))
            self.register_buffer("slot_concept",
                                 torch.full((self.slots,), -1.0))
            self.concept_unknown_logit = nn.Parameter(torch.zeros(1))
            self.concept_unknown_proj = nn.Linear(self.query_dim, 1, bias=True)
            nn.init.zeros_(self.concept_unknown_proj.weight)
            nn.init.zeros_(self.concept_unknown_proj.bias)
            self.concept_gate = nn.Parameter(torch.zeros(8))
            self.concept_log_temp = nn.Parameter(torch.tensor(math.log(8.0)))
            self.concept_trust_proj = nn.Linear(self.query_dim, 1, bias=True)
            nn.init.zeros_(self.concept_trust_proj.weight)
            nn.init.zeros_(self.concept_trust_proj.bias)
            self.concept_sim_scale = nn.Parameter(torch.zeros(1))
            self.concept_sim_bias = nn.Parameter(torch.zeros(1))
        # Protected exact-definition slots keep their stored values during
        # gradient training; unprotected slots remain trainable.
        self.keys.register_hook(
            lambda grad: grad * (1.0 - self.slot_protected.to(grad.dtype)).view(-1, 1))
        self.values.register_hook(
            lambda grad: grad * (1.0 - self.slot_protected.to(grad.dtype)).view(-1, 1))

    def encode_keys(self, h_core: torch.Tensor) -> torch.Tensor:
        q = self.query_proj(h_core.float())
        return F.normalize(q, dim=-1, eps=1e-6)

    @torch.no_grad()
    def evict_unprotected_slots(self, count: int,
                                max_writes: Optional[int] = None) -> int:
        """Clear up to ``count`` unprotected slots (least-written first)."""
        if count <= 0 or self.slots <= 0:
            return 0
        eligible = ((self.slot_used > 0) & (self.slot_protected <= 0)).nonzero(
            as_tuple=False).view(-1)
        if max_writes is not None:
            keep = self.slot_writes[eligible] <= float(max_writes)
            eligible = eligible[keep]
        if int(eligible.numel()) <= 0:
            return 0
        scores = self.slot_writes.data[eligible]
        _, sub = torch.topk(scores, k=min(int(count), int(eligible.numel())),
                            largest=False)
        idx = eligible[sub]
        self.keys.data[idx].zero_()
        self.values.data[idx].zero_()
        self.slot_used.data[idx] = 0.0
        self.slot_writes.data[idx] = 0.0
        self.slot_protected.data[idx] = 0.0
        if self.concept_capacity > 0:
            self.slot_concept.data[idx] = -1.0
        return int(idx.numel())

    @torch.no_grad()
    def write_entries(self, h_core: torch.Tensor, targets: torch.Tensor,
                      target_strength: float = 4.0, eta: float = 1.0,
                      max_entries: Optional[int] = None,
                      protect: bool = False,
                      concept_id: Optional[int] = None,
                      return_slots: bool = False,
                      policy: str = "evict_unprotected"):
        """Actively write context->next-byte entries into persistent slots.

        Free slots are always used first.  If more entries must be written,
        ``policy='evict_unprotected'`` may overwrite only unprotected slots
        (least-written first), while ``policy='reject'`` refuses overflow.
        Protected exact-definition slots are never overwritten.
        """
        if self.slots <= 0:
            return 0
        h = h_core.reshape(-1, h_core.shape[-1])
        y = targets.reshape(-1).long()
        if max_entries is not None and int(max_entries) < int(h.shape[0]):
            h = h[:int(max_entries)]
            y = y[:int(max_entries)]
        n = int(h.shape[0])
        if n <= 0:
            return 0
        keys = self.encode_keys(h).detach().float()
        vals = torch.zeros((n, self.value_dim), device=keys.device,
                           dtype=torch.float32)
        vals.scatter_(1, y.view(-1, 1).to(keys.device),
                      float(target_strength))
        free = (self.slot_used <= 0).nonzero(as_tuple=False).view(-1)
        n_free = min(n, int(free.numel()))
        written = 0
        all_idx = []
        # Only slots occupied before this call may be evicted by overflow; newly
        # filled free slots are never self-evicted in the same call.
        evict_order = ((self.slot_protected <= 0) & (self.slot_used > 0)).nonzero(
            as_tuple=False).view(-1)
        if int(evict_order.numel()) > 0:
            scores_all = self.slot_writes.data[evict_order]
            _, sort_sub = torch.sort(scores_all, stable=True)
            evict_order = evict_order[sort_sub]
        if n_free > 0:
            idx = free[:n_free]
            self.keys.data[idx] = keys[:n_free].to(self.keys.dtype)
            self.values.data[idx] = vals[:n_free].to(self.values.dtype)
            self.slot_used.data[idx] = 1.0
            self.slot_writes.data[idx] = 1.0
            if protect:
                self.slot_protected.data[idx] = 1.0
            if concept_id is not None and self.concept_capacity > 0:
                self.slot_concept.data[idx] = float(concept_id)
            all_idx.append(idx)
            written += n_free
        rem = n - n_free
        if rem > 0 and policy != "reject" and int(evict_order.numel()) > 0:
            rk = keys[n_free:]
            rv = vals[n_free:]
            used_evict = 0
            for start in range(0, rem, 128):
                avail = int(evict_order.numel()) - used_evict
                if avail <= 0:
                    break
                bk = rk[start:start + 128]
                bv = rv[start:start + 128]
                k = min(int(bk.shape[0]), avail)
                idx = evict_order[used_evict:used_evict + k]
                used_evict += k
                bk = bk[:k]
                bv = bv[:k]
                oldk = self.keys.data[idx].float()
                newk = F.normalize((1.0 - float(eta)) * oldk
                                   + float(eta) * bk.float(),
                                   dim=-1, eps=1e-6)
                self.keys.data[idx] = newk.to(self.keys.dtype)
                oldv = self.values.data[idx].float()
                self.values.data[idx] = (
                    (1.0 - float(eta)) * oldv + float(eta) * bv.float()
                ).to(self.values.dtype)
                self.slot_writes.data[idx] += 1.0
                self.slot_used.data[idx] = 1.0
                if protect:
                    self.slot_protected.data[idx] = 1.0
                if concept_id is not None and self.concept_capacity > 0:
                    self.slot_concept.data[idx] = float(concept_id)
                all_idx.append(idx)
                written += k
        if return_slots:
            return int(written), (torch.cat(all_idx) if all_idx else torch.zeros(0, dtype=torch.long, device=h.device))
        return int(written)

    @torch.no_grad()
    def evict_unprotected_concept(self) -> Optional[int]:
        """Evict one concept whose slots are all unprotected, oldest/lowest writes first."""
        if self.concept_capacity <= 0:
            return None
        used = (self.concept_used > 0).nonzero(as_tuple=False).view(-1)
        best = None
        best_score = None
        for cid_t in used.tolist():
            idx = (self.slot_concept == float(cid_t)).nonzero(as_tuple=False).view(-1)
            if int(idx.numel()) <= 0:
                # Empty/stale concept bookkeeping can be recycled immediately.
                self.concept_used.data[cid_t] = 0.0
                self.concept_keys.data[cid_t].zero_()
                return int(cid_t)
            if bool((self.slot_protected[idx] > 0).any()):
                continue
            score = float(self.slot_writes[idx].sum().item())
            if best_score is None or score < best_score:
                best_score = score
                best = int(cid_t)
        if best is None:
            return None
        idx = (self.slot_concept == float(best)).nonzero(as_tuple=False).view(-1)
        self.keys.data[idx].zero_()
        self.values.data[idx].zero_()
        self.slot_used.data[idx] = 0.0
        self.slot_writes.data[idx] = 0.0
        self.slot_protected.data[idx] = 0.0
        self.slot_concept.data[idx] = -1.0
        self.concept_keys.data[best].zero_()
        self.concept_used.data[best] = 0.0
        return best

    @torch.no_grad()
    def write_definition_sequence(self, h_core: torch.Tensor, targets: torch.Tensor,
                                  protect: bool = True,
                                  target_strength: float = 4.0,
                                  eta: float = 1.0,
                                  concept_id: Optional[int] = None,
                                  policy: str = "evict_unprotected",
                                  evict_unprotected_concept: bool = False):
        """Store one complete definition as a dynamically created concept group.

        A free concept id is allocated automatically; when the concept table is
        full, an unprotected concept can optionally be recycled, otherwise the
        write is refused without touching protected memory.
        """
        if self.concept_capacity > 0:
            if concept_id is None:
                free = (self.concept_used <= 0).nonzero(as_tuple=False).view(-1)
                if int(free.numel()) == 0:
                    if evict_unprotected_concept:
                        concept_id = self.evict_unprotected_concept()
                    if concept_id is None:
                        return None, 0
                else:
                    concept_id = int(free[0].item())
            cid = int(concept_id)
        else:
            cid = None
        written, idx = self.write_entries(
            h_core, targets, target_strength=target_strength, eta=eta,
            protect=protect, concept_id=cid, return_slots=True, policy=policy)
        if cid is not None and written > 0:
            k = self.encode_keys(h_core).reshape(-1, self.key_dim).mean(0).detach().float()
            self.concept_keys.data[cid] = F.normalize(k, dim=-1, eps=1e-6).to(self.concept_keys.dtype)
            self.concept_used.data[cid] = 1.0
        return cid, int(written)

    def _superpose_query(self, q_raw: torch.Tensor) -> torch.Tensor:
        T = q_raw.shape[1]
        q = q_raw
        cs = torch.cumsum(q_raw, dim=1)
        pos = torch.arange(1, T + 1, device=q_raw.device,
                           dtype=torch.float32).view(1, T, 1)
        for gi, w in enumerate(self.superpos_windows):
            if T <= w:
                ma = cs / pos
            else:
                shifted = cs.clone()
                shifted[:, :w, :] = 0.0
                shifted[:, w:, :] = shifted[:, w:, :] - cs[:, :-w, :]
                ma = shifted / pos.clamp(max=float(w))
            q = q + self.superpos_gates[gi] * ma
        if bool((self.superpos_gates != 0).any()):
            q = F.normalize(q, dim=-1, eps=1e-6)
        return q

    def _read_impl(self, h_core: torch.Tensor, target_bits: torch.Tensor,
                   want_state: bool = False, detach_state: bool = True):
        B, T, _ = h_core.shape
        zero = h_core.new_zeros((B, T, 8))
        if self.slots <= 0:
            return (zero, None) if want_state else zero
        valid = self.slot_used > 0
        k_valid = int(valid.sum().item())
        if k_valid <= 0:
            if want_state:
                st = {
                    'confidence': h_core.new_zeros((B, T)),
                    'unknown_mass': h_core.new_zeros((B, T)),
                    'entropy': h_core.new_zeros((B, T)),
                    'margin': h_core.new_zeros((B, T)),
                    'rawsim_top': h_core.new_zeros((B, T)),
                    'topv0': h_core.new_zeros((B, T)),
                    'top_slot': torch.zeros((B, T), dtype=torch.long,
                                            device=h_core.device),
                    'collapsed': torch.zeros((B, T), dtype=torch.bool,
                                             device=h_core.device),
                }
                return zero, st
            return zero
        k_eff = min(int(self.topk), self.slots, k_valid)
        q_raw = F.normalize(self.query_proj(h_core.float()), dim=-1, eps=1e-6)
        q_all = self._superpose_query(q_raw)
        keys = F.normalize(self.keys.float(), dim=-1, eps=1e-6)
        vals = self.values.float()
        temp = torch.exp(self.log_temp.clamp(-2.0, 5.0))
        chunk = max(1, int(self.chunk))
        outs = []
        st_conf, st_unk, st_ent, st_top, st_col = [], [], [], [], []
        st_margin, st_rawsim, st_topv0 = [], [], []
        st_cconf, st_cunk, st_cent, st_ctop, st_ccol = [], [], [], [], []
        gate = self.read_gate.view(1, 1, 8).float()
        u_scale = self.unknown_mix
        thresh = self.collapse_threshold.float()
        concept_on = (self.concept_capacity > 0
                      and int((self.concept_used > 0).sum().item()) > 0)
        if concept_on:
            ck = F.normalize(self.concept_keys.float(), dim=-1, eps=1e-6)
            cvalid = self.concept_used > 0
            temp_c = torch.exp(self.concept_log_temp.clamp(-2.0, 5.0))
            cgate = self.concept_gate.view(1, 1, 8).float()
            C = self.concept_capacity
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            hc = h_core[:, s:e].float()
            scores = torch.matmul(q_all[:, s:e], keys.t()).float() * temp
            if k_eff < self.slots:
                scores = scores.masked_fill((~valid).view(1, 1, -1), -1e9)
            topv, topi = torch.topk(scores, k=k_eff, dim=-1)
            w = torch.softmax(topv.float(), dim=-1)
            selected = vals[topi]
            bl = (w.unsqueeze(-1) * selected).sum(dim=-2)
            bit = byte_logits_to_conditional_bit_logits(bl, target_bits[:, s:e])
            conf = w.max(dim=-1).values
            ent = -(w.clamp_min(1e-12) * w.clamp_min(1e-12).log()
                    ).sum(dim=-1) / math.log(float(k_eff))
            if k_eff > 1:
                top2 = w.topk(k=2, dim=-1).values
                margin = top2[:, :, 0] - top2[:, :, 1]
            else:
                margin = conf
            rawsim_top = topv[:, :, 0].float() / temp
            cs = pcat = pknown = punk = None
            if concept_on:
                cs = torch.matmul(q_all[:, s:e], ck.t()).float() * temp_c
                if bool((~cvalid).any()):
                    cs = cs.masked_fill((~cvalid).view(1, 1, -1), -1e9)
                cu = (self.concept_unknown_proj(hc).squeeze(-1)
                      + self.concept_unknown_logit)
                pcat = torch.softmax(torch.cat([cs, cu.unsqueeze(-1)], dim=-1), dim=-1)
                pknown = pcat[..., :C]
                punk = pcat[..., -1]
            u_raw = u_scale
            u_scale_raw = u_raw + (u_raw.clamp(min=0.0, max=1.0) - u_raw).detach()
            nov_feat = (self.novelty_conf_scale * (conf - 0.25)
                        + self.novelty_sim_scale * (topv[:, :, 0].float() - 0.5)
                        + self.novelty_entropy_scale * (ent - 0.5)
                        + self.novelty_margin_scale * (margin - 0.25)
                        + self.novelty_rawsim_scale * (rawsim_top - 0.5)
                        + self.novelty_concept_scale * ((punk - 0.5) if concept_on
                                                       else torch.zeros_like(conf)))
            u = (u_scale_raw * torch.sigmoid(
                self.unknown_proj(hc).squeeze(-1) + nov_feat))
            ubyte = self.unknown_value.view(1, 1, self.value_dim).expand(
                B, e - s, self.value_dim)
            ubit = byte_logits_to_conditional_bit_logits(
                ubyte, target_bits[:, s:e])
            bit = bit + u.unsqueeze(-1) * (ubit - bit)
            trust_logit = (self.trust_proj(hc).squeeze(-1)
                           + topv[:, :, 0].float() * self.sim_scale
                           + self.sim_bias)
            trust = torch.sigmoid(trust_logit).unsqueeze(-1)
            res = bit * (gate * trust).to(bit.dtype)
            if concept_on:
                cid = self.slot_concept[topi].long()
                validc = (cid >= 0) & (cid < C)
                cid_safe = cid.clamp(0, C - 1)
                pc = torch.gather(pknown, 2, cid_safe)
                wc = w * pc * validc.to(w.dtype)
                denom = wc.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                wcn = wc / denom
                blc = (wcn.unsqueeze(-1) * selected).sum(dim=-2)
                bitc = byte_logits_to_conditional_bit_logits(blc, target_bits[:, s:e])
                cconf_raw = pknown.max(dim=-1).values
                top_c = pknown.topk(k=min(4, C), dim=-1).values
                cconf = top_c[:, :, 0] / top_c.sum(dim=-1).clamp_min(1e-12)
                ctrust_logit = (self.concept_trust_proj(hc).squeeze(-1)
                                + cconf_raw * self.concept_sim_scale
                                + self.concept_sim_bias)
                ctrust = torch.sigmoid(ctrust_logit).unsqueeze(-1)
                rc = bitc * (1.0 - punk.unsqueeze(-1)) * (
                    cgate * ctrust).to(bitc.dtype)
                res = res + rc
                if want_state:
                    cent = -(pcat.clamp_min(1e-12) * pcat.clamp_min(1e-12).log()
                             ).sum(dim=-1) / math.log(float(C + 1))
                    st_cconf.append(cconf.detach() if detach_state else cconf)
                    st_cunk.append(punk.detach() if detach_state else punk)
                    st_cent.append(cent.detach() if detach_state else cent)
                    st_ctop.append(pknown.argmax(dim=-1).detach())
                    st_ccol.append((cconf >= thresh).detach())
            outs.append(res)
            if want_state:
                st_conf.append(conf.detach() if detach_state else conf)
                st_unk.append(u.detach() if detach_state else u)
                st_ent.append(ent.detach() if detach_state else ent)
                st_margin.append(margin.detach() if detach_state else margin)
                st_rawsim.append(rawsim_top.detach() if detach_state else rawsim_top)
                st_topv0.append(topv[:, :, 0].float().detach()
                                if detach_state else topv[:, :, 0].float())
                st_top.append(topi[:, :, 0].detach())
                st_col.append((conf >= thresh).detach())
        residual = torch.cat(outs, dim=1).to(h_core.dtype)
        if want_state:
            st = {
                'confidence': torch.cat(st_conf, dim=1),
                'unknown_mass': torch.cat(st_unk, dim=1),
                'entropy': torch.cat(st_ent, dim=1),
                'margin': torch.cat(st_margin, dim=1),
                'rawsim_top': torch.cat(st_rawsim, dim=1),
                'topv0': torch.cat(st_topv0, dim=1),
                'top_slot': torch.cat(st_top, dim=1),
                'collapsed': torch.cat(st_col, dim=1),
            }
            if concept_on:
                st.update({
                    'concept_confidence': torch.cat(st_cconf, dim=1),
                    'concept_unknown_mass': torch.cat(st_cunk, dim=1),
                    'concept_entropy': torch.cat(st_cent, dim=1),
                    'top_concept': torch.cat(st_ctop, dim=1),
                    'concept_collapsed': torch.cat(st_ccol, dim=1),
                })
            return residual, st
        return residual

    def read(self, h_core: torch.Tensor, target_bits: torch.Tensor) -> torch.Tensor:
        """Return gated conditional-bit residual read from top-k memory slots."""
        return self._read_impl(h_core, target_bits, want_state=False)

    def read_state(self, h_core: torch.Tensor, target_bits: torch.Tensor,
                   detach_state: bool = True):
        """Return residual and semantic-superposition/collapse diagnostics."""
        return self._read_impl(h_core, target_bits, want_state=True,
                               detach_state=detach_state)



class ActiveConceptLexicon(nn.Module):
    """Compact many-concept definition lexicon with hierarchical retrieval.

    Each concept owns a pooled normalized key plus a fixed small member table
    (one context key and target-byte id per stored definition position).  The
    member keys are dense parameters; target bytes are stored as compact
    buffers so hundreds of thousands of concepts fit inside the dense budget.
    A read first scores all concept keys, keeps the top concepts, then scores
    only their member tables, producing conditional-bit logits from the
    retrieved target bytes.  ``read_gate`` is zero-initialized so an upgrade
    from an older checkpoint is an exact zero-impact identity until trained.
    """

    def __init__(self, query_dim: int = 1024, concepts: int = 262144,
                 members: int = 24, key_dim: int = 48,
                 top_concepts: int = 32, top_members: int = 8,
                 chunk: int = 64):
        super().__init__()
        self.query_dim = int(query_dim)
        self.concepts = int(concepts)
        self.members = int(members)
        self.key_dim = int(key_dim)
        self.top_concepts = int(top_concepts)
        self.top_members = int(top_members)
        self.chunk = int(chunk)
        self.config = dict(query_dim=self.query_dim, concepts=self.concepts,
                           members=self.members, key_dim=self.key_dim,
                           top_concepts=self.top_concepts,
                           top_members=self.top_members, chunk=self.chunk)
        self.query_proj = nn.Linear(self.query_dim, self.key_dim, bias=False)
        nn.init.normal_(self.query_proj.weight,
                        std=1.0 / math.sqrt(float(self.query_dim)))
        # Dense normalized member keys; concept keys are pooled member keys.
        self.member_keys = nn.Parameter(
            torch.zeros(self.concepts, self.members, self.key_dim))
        self.concept_keys = nn.Parameter(
            torch.zeros(self.concepts, self.key_dim))
        self.register_buffer("concept_used", torch.zeros(self.concepts))
        self.register_buffer("member_targets",
                             torch.full((self.concepts, self.members), -1.0))
        self.register_buffer("member_valid",
                             torch.zeros(self.concepts, self.members))
        self.read_gate = nn.Parameter(torch.zeros(8))
        self.log_temp = nn.Parameter(torch.tensor(math.log(8.0)))
        self.member_log_temp = nn.Parameter(torch.tensor(math.log(8.0)))
        self.trust_proj = nn.Linear(self.query_dim, 1, bias=True)
        nn.init.zeros_(self.trust_proj.weight)
        nn.init.zeros_(self.trust_proj.bias)
        self.sim_scale = nn.Parameter(torch.zeros(1))
        self.sim_bias = nn.Parameter(torch.zeros(1))
        self.concept_unknown_logit = nn.Parameter(torch.zeros(1))
        self.concept_unknown_proj = nn.Linear(self.query_dim, 1, bias=True)
        nn.init.zeros_(self.concept_unknown_proj.weight)
        nn.init.zeros_(self.concept_unknown_proj.bias)
        self.register_buffer("collapse_threshold", torch.tensor(0.5))

    def encode_keys(self, h_core: torch.Tensor) -> torch.Tensor:
        q = self.query_proj(h_core.float())
        return F.normalize(q, dim=-1, eps=1e-6)

    def num_used(self) -> int:
        return int((self.concept_used > 0).sum().item())

    def free_concept_count(self) -> int:
        return int((self.concept_used <= 0).sum().item())

    @torch.no_grad()
    def write_concepts_batch(self, keys: torch.Tensor, targets: torch.Tensor,
                             concept_ids=None):
        """Write [B,P,K] normalized member keys and [B,P] target bytes."""
        keys = keys.float()
        targets = targets.float()
        if keys.ndim != 3 or keys.shape[1] != self.members or keys.shape[2] != self.key_dim:
            raise ValueError("keys must be [B,members,key_dim]")
        if targets.shape != (keys.shape[0], self.members):
            raise ValueError("targets must be [B,members]")
        B = int(keys.shape[0])
        if concept_ids is None:
            free = (self.concept_used <= 0).nonzero(as_tuple=False).view(-1)
            if int(free.numel()) < B:
                raise RuntimeError("not enough free concepts")
            ids = free[:B]
        else:
            ids = torch.as_tensor(concept_ids, device=self.concept_used.device, dtype=torch.long).view(-1)
            if int(ids.numel()) != B:
                raise ValueError("concept_ids length mismatch")
        if bool((self.concept_used[ids] > 0).any()):
            raise RuntimeError("attempt to overwrite a used concept")
        kn = F.normalize(keys, dim=-1, eps=1e-6)
        valid = (targets >= 0).to(torch.float32)
        self.member_keys.data[ids] = kn.to(self.member_keys.dtype)
        self.member_targets.data[ids] = targets.to(self.member_targets.dtype)
        self.member_valid.data[ids] = valid.to(self.member_valid.dtype)
        ck = F.normalize(kn.mean(dim=1), dim=-1, eps=1e-6)
        self.concept_keys.data[ids] = ck.to(self.concept_keys.dtype)
        self.concept_used.data[ids] = 1.0
        return int(B), ids.cpu().tolist()

    @torch.no_grad()
    def write_full_definition(self, h_core: torch.Tensor, targets: torch.Tensor,
                              policy: str = "reject", max_concepts=None):
        """Create enough contiguous-concept chunks to cover every byte position."""
        if self.concepts <= 0:
            return [], 0
        h = h_core.reshape(-1, self.query_dim)
        y = targets.reshape(-1).long()
        T = min(int(h.shape[0]), int(y.shape[0]))
        if T <= 0:
            return [], 0
        h = h[:T]
        y = y[:T]
        P = int(self.members)
        n_chunks = (T + P - 1) // P
        if max_concepts is not None:
            n_chunks = min(n_chunks, int(max_concepts))
        free = (self.concept_used <= 0).nonzero(as_tuple=False).view(-1)
        avail = int(free.numel())
        if avail <= 0:
            return [], 0
        if policy == "reject" and avail < n_chunks:
            return [], 0
        n_chunks = min(n_chunks, avail)
        ids = free[:n_chunks]
        q = self.encode_keys(h)  # [T,K]
        keys_pad = torch.zeros((n_chunks, P, self.key_dim),
                               device=h.device, dtype=torch.float32)
        tgt_pad = torch.full((n_chunks, P), -1.0,
                             device=h.device, dtype=torch.float32)
        used_n = 0
        for ci in range(n_chunks):
            lo = ci * P
            hi = min(T, lo + P)
            n = hi - lo
            keys_pad[ci, :n] = q[lo:hi]
            tgt_pad[ci, :n] = y[lo:hi].float()
            used_n += n
        self.write_concepts_batch(keys_pad, tgt_pad, concept_ids=ids)
        return ids.cpu().tolist(), int(used_n)

    @torch.no_grad()
    def write_definition_sequence(self, h_core: torch.Tensor, targets: torch.Tensor,
                                  positions=None, concept_id=None,
                                  policy: str = "reject", **kwargs):
        """Dynamically create a concept and store up to ``members`` positions."""
        if self.concepts <= 0:
            return None, 0
        h = h_core.reshape(-1, self.query_dim)
        y = targets.reshape(-1).long()
        T = min(int(h.shape[0]), int(y.shape[0]))
        if T <= 0:
            return None, 0
        h = h[:T]
        y = y[:T]
        if positions is None:
            if T <= self.members:
                pos = list(range(T))
            else:
                pos = sorted(set(int(x) for x in torch.linspace(
                    0, T - 1, steps=self.members).round().tolist()))
                pos = pos[:self.members]
        else:
            pos = [int(x) for x in positions if 0 <= int(x) < T][:self.members]
        if not pos:
            return None, 0
        if concept_id is None:
            free = (self.concept_used <= 0).nonzero(as_tuple=False).view(-1)
            if int(free.numel()) <= 0:
                return None, 0
            cid = int(free[0].item())
        else:
            cid = int(concept_id)
            if bool(self.concept_used[cid] > 0):
                return None, 0
        idx = torch.tensor(pos, device=h.device, dtype=torch.long)
        keys = self.encode_keys(h[idx])  # [n,K]
        n = int(idx.numel())
        self.member_keys.data[cid].zero_()
        self.member_keys.data[cid, :n] = keys.to(self.member_keys.dtype)
        self.member_targets.data[cid].fill_(-1.0)
        self.member_targets.data[cid, :n] = y[idx].float().to(self.member_targets.dtype)
        self.member_valid.data[cid].zero_()
        self.member_valid.data[cid, :n] = 1.0
        self.concept_keys.data[cid] = F.normalize(
            keys.float().mean(0), dim=-1, eps=1e-6).to(self.concept_keys.dtype)
        self.concept_used.data[cid] = 1.0
        return cid, n

    def _empty_state(self, B: int, T: int, dev):
        z = torch.zeros((B, T), device=dev)
        zb = torch.zeros((B, T), device=dev, dtype=torch.bool)
        return {
            'confidence': z.clone(), 'unknown_mass': z.clone(),
            'entropy': z.clone(), 'concept_confidence': z.clone(),
            'concept_unknown_mass': z.clone(), 'concept_entropy': z.clone(),
            'top_concept': torch.zeros((B, T), dtype=torch.long, device=dev),
            'collapsed': zb.clone(), 'concept_collapsed': zb.clone(),
        }

    def _read_impl(self, h_core: torch.Tensor, target_bits: torch.Tensor,
                   want_state: bool = False, detach_state: bool = True):
        B, T, _ = h_core.shape
        zero = h_core.new_zeros((B, T, 8))
        if self.concepts <= 0:
            return (zero, None) if want_state else zero
        n_used = self.num_used()
        if n_used <= 0:
            if want_state:
                return zero, self._empty_state(B, T, h_core.device)
            return zero
        gate = self.read_gate.view(1, 1, 8).float()
        if (not self.training) and (not want_state) and bool((gate == 0).all().item()):
            return zero
        used = self.concept_used > 0
        q_raw = F.normalize(self.query_proj(h_core.float()), dim=-1, eps=1e-6)
        ck = F.normalize(self.concept_keys.float(), dim=-1, eps=1e-6)
        temp_c = torch.exp(self.log_temp.clamp(-2.0, 5.0))
        temp_m = torch.exp(self.member_log_temp.clamp(-2.0, 5.0))
        chunk = max(1, int(self.chunk))
        top_c_k = min(int(self.top_concepts), max(1, n_used))
        top_m_k = max(1, int(self.top_members))
        thresh = self.collapse_threshold.float()
        outs = []
        st_conf, st_unk, st_ent, st_top, st_col = [], [], [], [], []
        st_cconf, st_cunk, st_cent, st_ctop, st_ccol = [], [], [], [], []
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            t = e - s
            hc = h_core[:, s:e].float()
            q = q_raw[:, s:e]
            cs = torch.matmul(q, ck.t()).float() * temp_c
            if n_used < self.concepts:
                cs = cs.masked_fill((~used).view(1, 1, -1), -1e9)
            cu = self.concept_unknown_proj(hc).squeeze(-1) + self.concept_unknown_logit
            top_cs, top_ci = torch.topk(cs, k=top_c_k, dim=-1)
            lse_c = torch.logsumexp(cs, dim=-1)
            log_denom = torch.logaddexp(lse_c, cu)
            top_pc = torch.exp(torch.gather(cs, -1, top_ci) - log_denom.unsqueeze(-1))
            punk = torch.exp(cu - log_denom)
            cconf_raw = top_pc[:, :, 0]
            top4 = torch.topk(top_pc, k=min(4, top_c_k), dim=-1).values
            cconf = top4[:, :, 0] / top4.sum(dim=-1).clamp_min(1e-12)
            # Gather candidate member keys for the top concepts.
            mk = self.member_keys[top_ci].float()  # [B,t,Kc,P,K]
            mk = F.normalize(mk, dim=-1, eps=1e-6)
            mv = self.member_valid[top_ci] > 0
            ms = (mk * q[:, :, None, None, :]).sum(dim=-1) * temp_m
            ms = ms.masked_fill(~mv, -1e9)
            P = int(self.members)
            flat_scores = ms.reshape(B, t, top_c_k * P)
            km = min(top_m_k, top_c_k * P)
            top_ms, top_idx = torch.topk(flat_scores, k=km, dim=-1)
            flat_targets = self.member_targets[top_ci].float().reshape(B, t, top_c_k * P)
            sel_target = torch.gather(flat_targets, 2, top_idx)
            flat_valid = mv.reshape(B, t, top_c_k * P)
            sel_valid = torch.gather(flat_valid, 2, top_idx)
            cand_k = torch.arange(top_c_k, device=h_core.device).view(1, 1, top_c_k, 1)
            cand_k = cand_k.expand(B, t, top_c_k, P).reshape(B, t, top_c_k * P)
            sel_k = torch.gather(cand_k, 2, top_idx)
            sel_pc = torch.gather(top_pc, 2, sel_k)
            w = torch.softmax(top_ms.float(), dim=-1)
            wc = w * sel_pc * sel_valid.to(w.dtype)
            denom = wc.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            wcn = wc / denom
            bl = h_core.new_zeros((B, t, 256), dtype=torch.float32)
            tgt_idx = sel_target.clamp(0, 255).long()
            bl.scatter_add_(2, tgt_idx, (wcn * 4.0).to(bl.dtype))
            bit = byte_logits_to_conditional_bit_logits(bl, target_bits[:, s:e])
            trust_logit = (self.trust_proj(hc).squeeze(-1)
                           + cconf_raw * self.sim_scale + self.sim_bias)
            trust = torch.sigmoid(trust_logit).unsqueeze(-1)
            res = bit * (1.0 - punk.unsqueeze(-1)) * (gate * trust).to(bit.dtype)
            outs.append(res)
            if want_state:
                p_rest = (1.0 - top_pc.sum(dim=-1) - punk).clamp_min(0.0)
                probs = torch.cat([top_pc, punk.unsqueeze(-1),
                                   p_rest.unsqueeze(-1)], dim=-1).clamp_min(1e-12)
                cent = -(probs * probs.log()).sum(dim=-1) / math.log(float(top_c_k + 2))
                mconf = wcn.max(dim=-1).values
                st_conf.append(mconf.detach() if detach_state else mconf)
                st_unk.append(punk.detach() if detach_state else punk)
                st_ent.append(cent.detach() if detach_state else cent)
                st_top.append(top_ci[:, :, 0].detach())
                st_col.append((mconf >= thresh).detach())
                st_cconf.append(cconf.detach() if detach_state else cconf)
                st_cunk.append(punk.detach() if detach_state else punk)
                st_cent.append(cent.detach() if detach_state else cent)
                st_ctop.append(top_ci[:, :, 0].detach())
                st_ccol.append((cconf >= thresh).detach())
        residual = torch.cat(outs, dim=1).to(h_core.dtype)
        if want_state:
            st = {
                'confidence': torch.cat(st_conf, dim=1),
                'unknown_mass': torch.cat(st_unk, dim=1),
                'entropy': torch.cat(st_ent, dim=1),
                'top_concept': torch.cat(st_top, dim=1),
                'collapsed': torch.cat(st_col, dim=1),
                'concept_confidence': torch.cat(st_cconf, dim=1),
                'concept_unknown_mass': torch.cat(st_cunk, dim=1),
                'concept_entropy': torch.cat(st_cent, dim=1),
                'concept_top_concept': torch.cat(st_ctop, dim=1),
                'concept_collapsed': torch.cat(st_ccol, dim=1),
            }
            return residual, st
        return residual

    def read(self, h_core: torch.Tensor, target_bits: torch.Tensor) -> torch.Tensor:
        return self._read_impl(h_core, target_bits, want_state=False)

    def read_state(self, h_core: torch.Tensor, target_bits: torch.Tensor,
                   detach_state: bool = True):
        return self._read_impl(h_core, target_bits, want_state=True,
                               detach_state=detach_state)


class SymbioticHierarchy(nn.Module):
    """Multilayer word -> sense -> definition -> metadata memory hierarchy.

    Each level is stored as its own tensor/vector table:
      * word layer: separate surface and lemma key vectors, word->sense pointers;
      * sense layer: sense key vectors + pointers to compact definition chunk
        tables owned by ``definition_lexicon`` (hierarchical top-sense ->
        top-chunk -> top-member read);
      * metadata layer: four separate field key tables (POS, domain/lexname,
        relation summary, quality) plus relation-type vectors and edge buffer.

    All layers query in parallel from the shared core hidden state.  A small
    recurrent refinement loop then cross-conditions the sense queries with the
    word summary + word->sense pointer hint and the metadata queries with the
    sense summary + sense->metadata gather.  Independent zero-init residual
    gates and trust heads let the controller combine layers symbiotically while
    preserving exact zero-impact upgrade parity until trained.
    """

    def __init__(self, query_dim: int = 1024, words: int = 32768,
                 senses: int = 65536, meta_fields: int = 4,
                 word_dim: int = 16, sense_dim: int = 48, meta_dim: int = 16,
                 max_senses_per_word: int = 4, max_chunks_per_sense: int = 24,
                 top_words: int = 8, top_senses: int = 4, top_chunks: int = 4,
                 top_members: int = 8, chunk: int = 64, loops: int = 2,
                 lexicon_key_dim: int = 48, relation_types: int = 32,
                 max_relation_edges: int = 500000):
        super().__init__()
        self.query_dim = int(query_dim)
        self.words = int(words)
        self.senses = int(senses)
        self.meta_fields = int(meta_fields)
        if self.meta_fields != 4:
            raise ValueError("SymbioticHierarchy currently supports 4 metadata fields")
        self.word_dim = int(word_dim)
        self.sense_dim = int(sense_dim)
        self.meta_dim = int(meta_dim)
        self.max_senses_per_word = int(max_senses_per_word)
        self.max_chunks_per_sense = int(max_chunks_per_sense)
        self.top_words = int(top_words)
        self.top_senses = int(top_senses)
        self.top_chunks = int(top_chunks)
        self.top_members = int(top_members)
        self.chunk = int(chunk)
        self.loops = max(1, int(loops))
        self.lexicon_key_dim = int(lexicon_key_dim)
        self.relation_types = int(relation_types)
        self.max_relation_edges = int(max_relation_edges)
        self.config = dict(
            query_dim=self.query_dim, words=self.words, senses=self.senses,
            meta_fields=self.meta_fields, word_dim=self.word_dim,
            sense_dim=self.sense_dim, meta_dim=self.meta_dim,
            max_senses_per_word=self.max_senses_per_word,
            max_chunks_per_sense=self.max_chunks_per_sense,
            top_words=self.top_words, top_senses=self.top_senses,
            top_chunks=self.top_chunks, top_members=self.top_members,
            chunk=self.chunk, loops=self.loops,
            lexicon_key_dim=self.lexicon_key_dim,
            relation_types=self.relation_types,
            max_relation_edges=self.max_relation_edges)

        # Level 0: word/lexeme vectors (separate surface and lemma tables).
        self.word_surface_keys = nn.Parameter(torch.zeros(self.words, self.word_dim))
        self.word_lemma_keys = nn.Parameter(torch.zeros(self.words, self.word_dim))
        self.register_buffer("word_valid", torch.zeros(self.words))
        self.register_buffer("word_to_sense_ids",
                             torch.full((self.words, self.max_senses_per_word), -1.0))
        self.register_buffer("word_to_sense_mask",
                             torch.zeros(self.words, self.max_senses_per_word))

        # Level 1: sense vectors + pointer to definition chunks in the lexicon.
        self.sense_keys = nn.Parameter(torch.zeros(self.senses, self.sense_dim))
        self.register_buffer("sense_valid", torch.zeros(self.senses))
        self.register_buffer("sense_chunk_ids",
                             torch.full((self.senses, self.max_chunks_per_sense), -1.0))
        self.register_buffer("sense_chunk_mask",
                             torch.zeros(self.senses, self.max_chunks_per_sense))

        # Level 2: four separate metadata field tables per sense.
        self.meta_pos_keys = nn.Parameter(torch.zeros(self.senses, self.meta_dim))
        self.meta_domain_keys = nn.Parameter(torch.zeros(self.senses, self.meta_dim))
        self.meta_relation_keys = nn.Parameter(torch.zeros(self.senses, self.meta_dim))
        self.meta_quality_keys = nn.Parameter(torch.zeros(self.senses, self.meta_dim))
        self.register_buffer("meta_valid", torch.zeros(self.senses, self.meta_fields))
        self.relation_type_keys = nn.Parameter(
            torch.zeros(self.relation_types, self.meta_dim))
        self.register_buffer("relation_edges",
                             torch.full((self.max_relation_edges, 3), -1.0))

        # Query/read projections for each level/field.
        self.word_surface_proj = nn.Linear(self.query_dim, self.word_dim, bias=False)
        self.word_lemma_proj = nn.Linear(self.query_dim, self.word_dim, bias=False)
        self.sense_proj = nn.Linear(self.query_dim, self.sense_dim, bias=False)
        self.sense_to_chunk_query = nn.Linear(
            self.sense_dim, self.lexicon_key_dim, bias=False)
        if self.sense_dim == self.lexicon_key_dim:
            nn.init.eye_(self.sense_to_chunk_query.weight)
        self.meta_projs = nn.ModuleList([
            nn.Linear(self.query_dim, self.meta_dim, bias=False)
            for _ in range(self.meta_fields)])
        for proj in (self.word_surface_proj, self.word_lemma_proj,
                     self.sense_proj):
            nn.init.normal_(proj.weight, std=1.0 / math.sqrt(float(self.query_dim)))
        if self.sense_dim != self.lexicon_key_dim:
            nn.init.normal_(self.sense_to_chunk_query.weight,
                            std=1.0 / math.sqrt(float(self.query_dim)))
        for proj in self.meta_projs:
            nn.init.normal_(proj.weight, std=1.0 / math.sqrt(float(self.query_dim)))

        # Output/controller heads (all gates zero-init = exact zero impact).
        self.word_out_proj = nn.Linear(2 * self.word_dim, 8, bias=False)
        self.meta_out_proj = nn.Linear(self.meta_fields * self.meta_dim, 8, bias=False)
        self.word_gate = nn.Parameter(torch.zeros(8))
        self.sense_gate = nn.Parameter(torch.zeros(8))
        self.meta_gate = nn.Parameter(torch.zeros(8))
        self.word_trust_proj = nn.Linear(self.query_dim, 1, bias=True)
        self.sense_trust_proj = nn.Linear(self.query_dim, 1, bias=True)
        self.meta_trust_proj = nn.Linear(self.query_dim, 1, bias=True)
        for tp in (self.word_trust_proj, self.sense_trust_proj, self.meta_trust_proj):
            nn.init.zeros_(tp.weight); nn.init.zeros_(tp.bias)
        self.word_sim_scale = nn.Parameter(torch.zeros(1))
        self.word_sim_bias = nn.Parameter(torch.zeros(1))
        self.sense_sim_scale = nn.Parameter(torch.zeros(1))
        self.sense_sim_bias = nn.Parameter(torch.zeros(1))
        self.word_unknown_proj = nn.Linear(self.query_dim, 1, bias=True)
        self.word_unknown_logit = nn.Parameter(torch.zeros(1))
        self.sense_unknown_proj = nn.Linear(self.query_dim, 1, bias=True)
        self.sense_unknown_logit = nn.Parameter(torch.zeros(1))
        self.meta_unknown_proj = nn.Linear(self.query_dim, 1, bias=True)
        self.meta_unknown_logit = nn.Parameter(torch.zeros(1))
        for up in (self.word_unknown_proj, self.sense_unknown_proj,
                   self.meta_unknown_proj):
            nn.init.zeros_(up.weight); nn.init.zeros_(up.bias)
        self.temp_word = nn.Parameter(torch.tensor(math.log(8.0)))
        self.temp_sense = nn.Parameter(torch.tensor(math.log(8.0)))
        self.temp_chunk = nn.Parameter(torch.tensor(math.log(8.0)))
        self.temp_member = nn.Parameter(torch.tensor(math.log(8.0)))
        self.temp_meta = nn.Parameter(torch.tensor(math.log(8.0)))

        # Parallel-pass -> refined-pass cross-level conditioning (zero-init).
        self.loop_word_to_sense = nn.Linear(2 * self.word_dim, self.sense_dim, bias=False)
        self.loop_hint_to_sense = nn.Linear(self.sense_dim, self.sense_dim, bias=False)
        self.loop_word_to_meta = nn.Linear(2 * self.word_dim, self.meta_dim, bias=False)
        self.loop_sense_to_meta = nn.Linear(self.sense_dim, self.meta_dim, bias=False)
        for lp in (self.loop_word_to_sense, self.loop_hint_to_sense,
                   self.loop_word_to_meta, self.loop_sense_to_meta):
            nn.init.zeros_(lp.weight)
        self.loop_alpha = nn.Parameter(torch.zeros(1))
        self.register_buffer("collapse_threshold", torch.tensor(0.5))

    def _meta_field_params(self):
        return (self.meta_pos_keys, self.meta_domain_keys,
                self.meta_relation_keys, self.meta_quality_keys)

    def num_words(self) -> int:
        return int((self.word_valid > 0).sum().item())

    def num_senses(self) -> int:
        return int((self.sense_valid > 0).sum().item())

    @torch.no_grad()
    def populate_word(self, word_id: int, surface_vec: torch.Tensor,
                      lemma_vec: torch.Tensor, valid: bool = True):
        self.word_surface_keys.data[word_id] = F.normalize(
            surface_vec.float(), dim=-1, eps=1e-6).to(self.word_surface_keys.dtype)
        self.word_lemma_keys.data[word_id] = F.normalize(
            lemma_vec.float(), dim=-1, eps=1e-6).to(self.word_lemma_keys.dtype)
        self.word_valid.data[word_id] = 1.0 if valid else 0.0

    @torch.no_grad()
    def set_word_senses(self, word_id: int, sense_ids):
        ids = [int(x) for x in sense_ids][:self.max_senses_per_word]
        self.word_to_sense_ids.data[word_id].fill_(-1.0)
        self.word_to_sense_mask.data[word_id].zero_()
        for j, sid in enumerate(ids):
            self.word_to_sense_ids.data[word_id, j] = float(sid)
            self.word_to_sense_mask.data[word_id, j] = 1.0

    @torch.no_grad()
    def populate_sense(self, sense_id: int, key_vec: torch.Tensor,
                       chunk_ids, valid: bool = True):
        self.sense_keys.data[sense_id] = F.normalize(
            key_vec.float(), dim=-1, eps=1e-6).to(self.sense_keys.dtype)
        self.sense_valid.data[sense_id] = 1.0 if valid else 0.0
        ids = [int(x) for x in chunk_ids][:self.max_chunks_per_sense]
        self.sense_chunk_ids.data[sense_id].fill_(-1.0)
        self.sense_chunk_mask.data[sense_id].zero_()
        for j, cid in enumerate(ids):
            self.sense_chunk_ids.data[sense_id, j] = float(cid)
            self.sense_chunk_mask.data[sense_id, j] = 1.0

    @torch.no_grad()
    def populate_meta(self, sense_id: int, pos_vec=None, domain_vec=None,
                      relation_vec=None, quality_vec=None):
        for fidx, (param, vec) in enumerate(zip(
                self._meta_field_params(),
                (pos_vec, domain_vec, relation_vec, quality_vec))):
            if vec is None:
                self.meta_valid.data[sense_id, fidx] = 0.0
                param.data[sense_id].zero_()
            else:
                param.data[sense_id] = F.normalize(
                    vec.float(), dim=-1, eps=1e-6).to(param.dtype)
                self.meta_valid.data[sense_id, fidx] = 1.0

    @torch.no_grad()
    def set_relation_edges(self, edges):
        self.relation_edges.data.fill_(-1.0)
        n = min(int(edges.shape[0]) if hasattr(edges, "shape") else len(edges),
                self.max_relation_edges)
        if n > 0:
            e = torch.as_tensor(edges[:n], dtype=torch.float32)
            self.relation_edges.data[:n] = e

    def _word_head(self, h: torch.Tensor, want_state=False):
        B, T, _ = h.shape
        qs = F.normalize(self.word_surface_proj(h.float()), dim=-1, eps=1e-6)
        ql = F.normalize(self.word_lemma_proj(h.float()), dim=-1, eps=1e-6)
        ks = F.normalize(self.word_surface_keys.float(), dim=-1, eps=1e-6)
        kl = F.normalize(self.word_lemma_keys.float(), dim=-1, eps=1e-6)
        valid = self.word_valid > 0
        n_valid = int(valid.sum().item())
        if n_valid <= 0:
            return h.new_zeros((B, T, 2 * self.word_dim)), h.new_zeros((B, T, 8)), {
                'confidence': h.new_zeros((B, T)), 'entropy': h.new_zeros((B, T)),
                'unknown': h.new_ones((B, T)), 'top_ids': torch.zeros(
                    (B, T), dtype=torch.long, device=h.device),
                'top_weights': h.new_zeros((B, T, 1)), 'n_valid': 0,
            }
        temp = torch.exp(self.temp_word.clamp(-2.0, 5.0))
        scores = (torch.matmul(qs, ks.t()) + torch.matmul(ql, kl.t())).float() * temp
        if n_valid < self.words:
            scores = scores.masked_fill((~valid).view(1, 1, -1), -1e9)
        k = min(self.top_words, n_valid)
        top_scores, top_idx = torch.topk(scores, k=k, dim=-1)
        uw = (self.word_unknown_proj(h).squeeze(-1) + self.word_unknown_logit)
        lse = torch.logsumexp(scores, dim=-1)
        log_denom = torch.logaddexp(lse, uw)
        top_post = torch.exp(top_scores - log_denom.unsqueeze(-1))
        punk = torch.exp(uw - log_denom)
        w_sum = top_post.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        w_norm = top_post / w_sum
        vs = torch.einsum('btk,btkd->btd', w_norm, ks[top_idx])
        vl = torch.einsum('btk,btkd->btd', w_norm, kl[top_idx])
        vec = torch.cat([vs, vl], dim=-1)
        conf = top_post[:, :, 0]
        # normalized top distribution entropy for diagnostics
        ent = -(w_norm.clamp_min(1e-12) * w_norm.clamp_min(1e-12).log()).sum(-1)
        ent = ent / math.log(float(k))
        trust_logit = (self.word_trust_proj(h).squeeze(-1)
                       + conf * self.word_sim_scale + self.word_sim_bias)
        trust = torch.sigmoid(trust_logit).unsqueeze(-1)
        out = self.word_out_proj(vec).float() * (1.0 - punk.unsqueeze(-1)) * (
            self.word_gate.view(1, 1, 8).float() * trust).to(vec.dtype)
        state = {
            'confidence': conf, 'entropy': ent, 'unknown': punk,
            'top_ids': top_idx, 'top_weights': w_norm,
            'top_post': top_post, 'n_valid': n_valid,
        }
        return vec, out, state

    def _word_sense_hint(self, word_state):
        top_ids = word_state['top_ids']
        top_w = word_state['top_weights']
        B, T, K = top_ids.shape
        if word_state.get('n_valid', 0) <= 0:
            return None
        ids = self.word_to_sense_ids[top_ids].long()  # [B,T,K,Smax]
        mask = self.word_to_sense_mask[top_ids] > 0
        ids = ids.clamp(0, self.senses - 1)
        sk = F.normalize(self.sense_keys.float(), dim=-1, eps=1e-6)
        gathered = sk[ids]  # [B,T,K,Smax,sense_dim]
        w = top_w.unsqueeze(-1) * mask.to(top_w.dtype)  # [B,T,K,Smax]
        hint = (gathered * w.unsqueeze(-1)).sum(dim=2).sum(dim=2)
        return hint

    def _sense_head(self, h, q_sense, lexicon, want_state=False):
        B, T, _ = h.shape
        if lexicon is None or lexicon.concepts <= 0:
            return (h.new_zeros((B, T, 8)), h.new_zeros((B, T, self.sense_dim)),
                    {'confidence': h.new_zeros((B, T)),
                     'entropy': h.new_zeros((B, T)),
                     'unknown': h.new_ones((B, T)),
                     'top_ids': torch.zeros((B, T), dtype=torch.long, device=h.device),
                     'top_weights': h.new_zeros((B, T, 1)),
                     'top_chunk_ids': torch.zeros((B, T, 1), dtype=torch.long, device=h.device),
                     'byte_logits': None})
        valid = self.sense_valid > 0
        n_valid = int(valid.sum().item())
        if n_valid <= 0:
            return (h.new_zeros((B, T, 8)), h.new_zeros((B, T, self.sense_dim)),
                    {'confidence': h.new_zeros((B, T)),
                     'entropy': h.new_zeros((B, T)),
                     'unknown': h.new_ones((B, T)),
                     'top_ids': torch.zeros((B, T), dtype=torch.long, device=h.device),
                     'top_weights': h.new_zeros((B, T, 1)),
                     'top_chunk_ids': torch.zeros((B, T, 1), dtype=torch.long, device=h.device),
                     'byte_logits': None})
        q_sense = F.normalize(q_sense.float(), dim=-1, eps=1e-6)
        sk = F.normalize(self.sense_keys.float(), dim=-1, eps=1e-6)
        temp_s = torch.exp(self.temp_sense.clamp(-2.0, 5.0))
        scores = torch.matmul(q_sense, sk.t()).float() * temp_s
        if n_valid < self.senses:
            scores = scores.masked_fill((~valid).view(1, 1, -1), -1e9)
        ks = min(self.top_senses, n_valid)
        top_scores, top_idx = torch.topk(scores, k=ks, dim=-1)
        uw = self.sense_unknown_proj(h).squeeze(-1) + self.sense_unknown_logit
        lse = torch.logsumexp(scores, dim=-1)
        log_denom = torch.logaddexp(lse, uw)
        top_post = torch.exp(top_scores - log_denom.unsqueeze(-1))
        punk = torch.exp(uw - log_denom)
        w_sum = top_post.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        w_sense = top_post / w_sum
        sense_vec = torch.einsum('btk,btkd->btd', w_sense, sk[top_idx])
        # Sense -> definition-chunk pointer table in the existing lexicon.
        chunk_ids = self.sense_chunk_ids[top_idx].long()  # [B,T,Ks,Mc]
        chunk_mask = self.sense_chunk_mask[top_idx] > 0
        valid_chunks = chunk_mask & (chunk_ids >= 0) & (chunk_ids < lexicon.concepts)
        chunk_safe = chunk_ids.clamp(0, lexicon.concepts - 1)
        ckeys = F.normalize(lexicon.concept_keys.float(), dim=-1, eps=1e-6)
        cand_ck = ckeys[chunk_safe]  # [B,T,Ks,Mc,Klex]
        q_chunk = F.normalize(self.sense_to_chunk_query(q_sense.float()), dim=-1, eps=1e-6)
        temp_c = torch.exp(self.temp_chunk.clamp(-2.0, 5.0))
        c_scores = (cand_ck * q_chunk[:, :, None, None, :]).sum(-1).float() * temp_c
        c_scores = c_scores.masked_fill(~valid_chunks, -1e9)
        flat_cs = c_scores.reshape(B, T, ks * self.max_chunks_per_sense)
        n_cand = ks * self.max_chunks_per_sense
        kc = min(self.top_chunks, n_cand)
        top_cs, top_ci_flat = torch.topk(flat_cs, k=kc, dim=-1)
        flat_ids = chunk_ids.reshape(B, T, n_cand)
        flat_mask = valid_chunks.reshape(B, T, n_cand)
        selected_chunks = torch.gather(flat_ids, 2, top_ci_flat)  # [B,T,Kc]
        selected_cmask = torch.gather(flat_mask, 2, top_ci_flat)
        flat_sw = w_sense.unsqueeze(-1).expand(B, T, ks, self.max_chunks_per_sense)
        sel_sw = torch.gather(flat_sw.reshape(B, T, n_cand), 2, top_ci_flat)
        # Gather only the selected chunks' member tables from the lexicon.
        sel_chunks_safe = selected_chunks.clamp(0, lexicon.concepts - 1)
        mkeys = lexicon.member_keys[sel_chunks_safe].float()  # [B,T,Kc,Pm,Klex]
        mkeys = F.normalize(mkeys, dim=-1, eps=1e-6)
        mvalid = lexicon.member_valid[sel_chunks_safe] > 0
        mvalid = mvalid & (selected_chunks >= 0).unsqueeze(-1) & selected_cmask.unsqueeze(-1)
        temp_m = torch.exp(self.temp_member.clamp(-2.0, 5.0))
        m_scores = (mkeys * q_chunk[:, :, None, None, :]).sum(-1).float() * temp_m
        m_scores = m_scores.masked_fill(~mvalid, -1e9)
        P = int(lexicon.members)
        flat_ms = m_scores.reshape(B, T, kc * P)
        km = min(self.top_members, kc * P)
        top_ms, top_mi = torch.topk(flat_ms, k=km, dim=-1)
        mtargets = lexicon.member_targets[sel_chunks_safe].float().reshape(B, T, kc * P)
        sel_targets = torch.gather(mtargets, 2, top_mi)
        flat_mvalid = mvalid.reshape(B, T, kc * P)
        sel_mvalid = torch.gather(flat_mvalid, 2, top_mi)
        flat_owner_w = sel_sw.unsqueeze(-1).expand(B, T, kc, P).reshape(B, T, kc * P)
        sel_owner_w = torch.gather(flat_owner_w, 2, top_mi)
        w_m = torch.softmax(top_ms.float(), dim=-1) * sel_owner_w * sel_mvalid.to(top_ms.dtype)
        w_m = w_m / w_m.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        bl = h.new_zeros((B, T, 256), dtype=torch.float32)
        tgt_idx = sel_targets.clamp(0, 255).long()
        bl.scatter_add_(2, tgt_idx, (w_m * 4.0).to(bl.dtype))
        # target_bits handled by caller for chunking; return byte logits and masks
        conf = top_post[:, :, 0]
        ent = -(w_sense.clamp_min(1e-12) * w_sense.clamp_min(1e-12).log()).sum(-1)
        ent = ent / math.log(float(ks))
        trust_logit = (self.sense_trust_proj(h).squeeze(-1)
                       + conf * self.sense_sim_scale + self.sense_sim_bias)
        trust = torch.sigmoid(trust_logit).unsqueeze(-1)
        state = {
            'confidence': conf, 'entropy': ent, 'unknown': punk,
            'top_ids': top_idx, 'top_weights': w_sense,
            'top_post': top_post, 'byte_logits': bl,
            'top_chunk_ids': selected_chunks, 'member_weights': w_m,
            'member_targets': sel_targets, 'member_valid': sel_mvalid,
            'trust': trust, 'n_valid': n_valid,
        }
        return None, sense_vec, state

    def _meta_head(self, h, q_fields, extra_summary=None):
        B, T, _ = h.shape
        valid = self.meta_valid > 0
        field_keys = [F.normalize(p.float(), dim=-1, eps=1e-6)
                      for p in self._meta_field_params()]
        temp = torch.exp(self.temp_meta.clamp(-2.0, 5.0))
        vecs, confs, ents, tops = [], [], [], []
        for fidx in range(self.meta_fields):
            q = F.normalize(q_fields[fidx].float(), dim=-1, eps=1e-6)
            keys = field_keys[fidx]
            fvalid = valid[:, fidx]
            n_valid = int(fvalid.sum().item())
            scores = torch.matmul(q, keys.t()).float() * temp
            if n_valid <= 0:
                vecs.append(h.new_zeros((B, T, self.meta_dim)))
                confs.append(h.new_zeros((B, T)))
                ents.append(h.new_zeros((B, T)))
                tops.append(torch.zeros((B, T), dtype=torch.long, device=h.device))
                continue
            if n_valid < self.senses:
                scores = scores.masked_fill((~fvalid).view(1, 1, -1), -1e9)
            k = min(4, n_valid)
            top_s, top_i = torch.topk(scores, k=k, dim=-1)
            lse = torch.logsumexp(scores, dim=-1)
            # Softmax posterior over top-k field entries.
            w = torch.softmax(top_s, dim=-1)
            v = torch.einsum('btk,btkd->btd', w, keys[top_i])
            conf = torch.exp(top_s[:, :, 0] - lse)
            ent = -(w.clamp_min(1e-12) * w.clamp_min(1e-12).log()).sum(-1)
            ent = ent / math.log(float(k))
            vecs.append(v)
            confs.append(conf)
            ents.append(ent)
            tops.append(top_i[:, :, 0])
        meta_vec = torch.cat(vecs, dim=-1)  # [B,T,F*md]
        if extra_summary is not None:
            meta_vec = meta_vec + extra_summary
        punk = torch.sigmoid(self.meta_unknown_proj(h).squeeze(-1)
                             + self.meta_unknown_logit)
        conf_avg = torch.stack(confs, dim=-1).mean(-1)
        ent_avg = torch.stack(ents, dim=-1).mean(-1)
        trust_logit = self.meta_trust_proj(h).squeeze(-1)
        trust = torch.sigmoid(trust_logit).unsqueeze(-1)
        out = self.meta_out_proj(meta_vec).float() * (1.0 - punk.unsqueeze(-1)) * (
            self.meta_gate.view(1, 1, 8).float() * trust).to(meta_vec.dtype)
        state = {
            'confidence': conf_avg, 'entropy': ent_avg, 'unknown': punk,
            'top_sense': tops[0], 'field_confidence': torch.stack(confs, -1),
            'field_entropy': torch.stack(ents, -1),
            'field_top_sense': torch.stack(tops, -1),
            'trust': trust,
        }
        return meta_vec, out, state

    def _sense_meta_hint(self, sense_state):
        top_ids = sense_state['top_ids']
        w = sense_state['top_weights']
        B, T, K = top_ids.shape
        keys_list = [F.normalize(p.float(), dim=-1, eps=1e-6)
                     for p in self._meta_field_params()]
        out = []
        for fidx in range(self.meta_fields):
            fvalid = self.meta_valid[:, fidx] > 0
            gathered = keys_list[fidx][top_ids]  # [B,T,K,md]
            ww = w * fvalid[top_ids].to(w.dtype)
            out.append((gathered * ww.unsqueeze(-1)).sum(dim=2))
        return torch.cat(out, dim=-1)

    def _empty_state(self, B: int, T: int, dev):
        z = torch.zeros((B, T), device=dev)
        zi = torch.zeros((B, T), dtype=torch.long, device=dev)
        zb = torch.zeros((B, T), dtype=torch.bool, device=dev)
        return {
            'word_confidence': z.clone(), 'word_entropy': z.clone(),
            'word_unknown_mass': z.clone(), 'word_top_id': zi.clone(),
            'word_collapsed': zb.clone(),
            'sense_confidence': z.clone(), 'sense_entropy': z.clone(),
            'sense_unknown_mass': z.clone(), 'sense_top_id': zi.clone(),
            'sense_collapsed': zb.clone(),
            'meta_confidence': z.clone(), 'meta_entropy': z.clone(),
            'meta_unknown_mass': z.clone(), 'meta_top_sense': zi.clone(),
            'meta_collapsed': zb.clone(),
            'loop_alpha': torch.zeros((), device=dev),
        }

    def _read_impl(self, h_core: torch.Tensor, target_bits: torch.Tensor,
                   lexicon=None, want_state: bool = False,
                   detach_state: bool = True):
        B, T, _ = h_core.shape
        zero = h_core.new_zeros((B, T, 8))
        if self.num_words() <= 0 or self.num_senses() <= 0 or lexicon is None:
            if want_state:
                return zero, self._empty_state(B, T, h_core.device)
            return zero
        gates_zero = (bool((self.word_gate == 0).all().item())
                      and bool((self.sense_gate == 0).all().item())
                      and bool((self.meta_gate == 0).all().item()))
        if (not self.training) and (not want_state) and gates_zero:
            return zero
        outs = []
        st_word, st_sense, st_meta = [], [], []
        loop_alpha = self.loop_alpha
        for s0 in range(0, T, max(1, int(self.chunk))):
            e0 = min(T, s0 + max(1, int(self.chunk)))
            hc = h_core[:, s0:e0].float()
            tg = target_bits[:, s0:e0]
            tlen = e0 - s0
            # Parallel pass 0.
            wvec0, wres0, ws0 = self._word_head(hc)
            qs0 = F.normalize(self.sense_proj(hc), dim=-1, eps=1e-6)
            _, svec0, ss0 = self._sense_head(hc, qs0, lexicon)
            if ss0['byte_logits'] is not None:
                sbit0 = byte_logits_to_conditional_bit_logits(
                    ss0['byte_logits'], tg)
                stress0 = torch.sigmoid(self.sense_trust_proj(hc).squeeze(-1)
                                        + ss0['confidence'] * self.sense_sim_scale
                                        + self.sense_sim_bias).unsqueeze(-1)
                sres0 = sbit0 * (1.0 - ss0['unknown'].unsqueeze(-1)) * (
                    self.sense_gate.view(1, 1, 8).float() * stress0).to(sbit0.dtype)
            else:
                sres0 = hc.new_zeros((B, tlen, 8))
            qf0 = [F.normalize(proj(hc), dim=-1, eps=1e-6)
                   for proj in self.meta_projs]
            mvec0, mres0, ms0 = self._meta_head(hc, qf0)
            res = wres0 + sres0 + mres0
            # Cognitive refinement loop: cross-level conditioning and pointer gather.
            if self.loops > 1:
                hint = self._word_sense_hint(ws0)
                loop_cond = self.loop_word_to_sense(wvec0)
                if hint is not None:
                    loop_cond = loop_cond + self.loop_hint_to_sense(hint)
                qs1 = F.normalize(qs0 + loop_cond, dim=-1, eps=1e-6)
                _, svec1, ss1 = self._sense_head(hc, qs1, lexicon)
                if ss1['byte_logits'] is not None:
                    sbit1 = byte_logits_to_conditional_bit_logits(
                        ss1['byte_logits'], tg)
                    stress1 = torch.sigmoid(
                        self.sense_trust_proj(hc).squeeze(-1)
                        + ss1['confidence'] * self.sense_sim_scale
                        + self.sense_sim_bias).unsqueeze(-1)
                    sres1 = sbit1 * (1.0 - ss1['unknown'].unsqueeze(-1)) * (
                        self.sense_gate.view(1, 1, 8).float() * stress1).to(sbit1.dtype)
                else:
                    sres1 = hc.new_zeros((B, tlen, 8))
                meta_hint = self._sense_meta_hint(ss0)
                cond_m = (self.loop_sense_to_meta(svec1).unsqueeze(2)
                          + self.loop_word_to_meta(wvec0).unsqueeze(2))
                qmm = torch.stack(qf0, dim=2) + cond_m
                qf1 = [F.normalize(qmm[:, :, fidx], dim=-1, eps=1e-6)
                       for fidx in range(self.meta_fields)]
                mvec1, mres1, ms1 = self._meta_head(hc, qf1,
                                                    extra_summary=meta_hint)
                res = res + loop_alpha * (sres1 + mres1)
            else:
                ss1 = ss0; ms1 = ms0
            outs.append(res)
            if want_state:
                thresh = self.collapse_threshold.float()
                st_word.append({
                    'confidence': ws0['confidence'].detach() if detach_state else ws0['confidence'],
                    'entropy': ws0['entropy'].detach() if detach_state else ws0['entropy'],
                    'unknown': ws0['unknown'].detach() if detach_state else ws0['unknown'],
                    'top_id': ws0['top_ids'][:, :, 0].detach(),
                })
                st_sense.append({
                    'confidence': ss0['confidence'].detach() if detach_state else ss0['confidence'],
                    'entropy': ss0['entropy'].detach() if detach_state else ss0['entropy'],
                    'unknown': ss0['unknown'].detach() if detach_state else ss0['unknown'],
                    'top_id': ss0['top_ids'][:, :, 0].detach(),
                })
                st_meta.append({
                    'confidence': ms0['confidence'].detach() if detach_state else ms0['confidence'],
                    'entropy': ms0['entropy'].detach() if detach_state else ms0['entropy'],
                    'unknown': ms0['unknown'].detach() if detach_state else ms0['unknown'],
                    'top_sense': ms0['top_sense'].detach(),
                })
        residual = torch.cat(outs, dim=1).to(h_core.dtype)
        if want_state:
            def cat_key(lst, key):
                return torch.cat([x[key] for x in lst], dim=1)
            thresh = self.collapse_threshold.float()
            wc = cat_key(st_word, 'confidence')
            sc = cat_key(st_sense, 'confidence')
            mc = cat_key(st_meta, 'confidence')
            st = {
                'word_confidence': wc, 'word_entropy': cat_key(st_word, 'entropy'),
                'word_unknown_mass': cat_key(st_word, 'unknown'),
                'word_top_id': cat_key(st_word, 'top_id'),
                'word_collapsed': (wc >= thresh),
                'sense_confidence': sc, 'sense_entropy': cat_key(st_sense, 'entropy'),
                'sense_unknown_mass': cat_key(st_sense, 'unknown'),
                'sense_top_id': cat_key(st_sense, 'top_id'),
                'sense_collapsed': (sc >= thresh),
                'meta_confidence': mc, 'meta_entropy': cat_key(st_meta, 'entropy'),
                'meta_unknown_mass': cat_key(st_meta, 'unknown'),
                'meta_top_sense': cat_key(st_meta, 'top_sense'),
                'meta_collapsed': (mc >= thresh),
                'loop_alpha': loop_alpha.detach() if detach_state else loop_alpha,
            }
            return residual, st
        return residual

    def read(self, h_core: torch.Tensor, target_bits: torch.Tensor,
             lexicon=None) -> torch.Tensor:
        return self._read_impl(h_core, target_bits, lexicon=lexicon,
                               want_state=False)

    def read_state(self, h_core: torch.Tensor, target_bits: torch.Tensor,
                   lexicon=None, detach_state: bool = True):
        return self._read_impl(h_core, target_bits, lexicon=lexicon,
                               want_state=True, detach_state=detach_state)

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
                 fusion_wide_hid: int = 0,
                 fusion_temporal_dim: int = 0,
                 fusion_temporal_layers: int = 2,
                 fusion_temporal_dilations: Tuple[int, ...] = (1, 2, 4, 8, 16, 32),
                 fusion_temporal_kernel: int = 3,
                 fusion_temporal_long_dilations: Tuple[int, ...] = (),
                 fusion_temporal_long_layers: int = 0,
                 fusion_temporal_wide_dim: int = 0,
                 fusion_temporal_wide_layers: int = 2,
                 fusion_temporal_wide_dilations: Tuple[int, ...] = (1, 2, 4, 8, 16, 32),
                 fusion_temporal_wide_long_dilations: Tuple[int, ...] = (64, 128, 256, 512, 1024),
                 fusion_temporal_wide_long_layers: int = 2,
                 fusion_temporal_wide_kernel: int = 3,
                 fusion_temporal_ultra_dim: int = 0,
                 fusion_temporal_ultra_layers: int = 2,
                 fusion_temporal_ultra_dilations: Tuple[int, ...] = (1, 4, 16, 64, 256, 1024, 2048, 4096),
                 fusion_temporal_ultra_kernel: int = 3,
                 fusion_temporal_ultra_windows: Tuple[int, ...] = (64, 256, 1024, 4096),
                 fusion_deep_hid: int = 0,
                 fusion_deep_extra_layers: int = 0,
                 fusion_rich_head_hid: int = 0,
                 fusion_rich_channels: int = 0,
                 long_branch_dim: int = 0,
                 long_branch_layers: int = 8,
                 long_branch_heads: int = 8,
                 long_branch_head_dim: int = 64,
                 long_branch_mlp_hidden: int = 1536,
                 long_branch_conv_kernel: int = 5,
                 long_branch_chunk: int = 256,
                 long_branch_use_frontier: bool = True,
                 long_branch_gate_init: float = 0.1,
                 long_branch_mode: str = "hidden",
                 long_branch_head_hid: int = 256,
                 long_branch_dropout: float = 0.0,
                 long_branch_long_ctx_layers: int = 0,
                 long_branch_long_ctx_mlp_hidden: int = 384,
                 long_branch_long_ctx_decay_bias: float = -6.5,
                 long_branch_retrieval_inject: bool = False,
                 long_branch_fuse_hidden: bool = False,
                 long_branch_retrieval_hist_lags: int = 1,
                 long_branch_per_bit_gate: bool = False,
                 long_branch_dilation_residual_layers: int = 0,
                 long_branch_dilation_residual_windows: Tuple[int, ...] = (),
                 long_branch_dilation_residual_mlp_hidden: int = 0,
                 long_branch_dilation_retr_film: bool = False,
                 long_branch_inblock_dilation: bool = False,
                 fusion_hidden_dilation: bool = False,
                 long_branch_core_inject: bool = False,
                 lora_rank: int = 0,
                 lora_alpha: float = 1.0,
                 lora_targets: str = "long_branch.blocks,long_branch.long_blocks,bit_core.blocks,fusion",
                 definition_memory_slots: int = 0,
                 definition_memory_key_dim: int = 128,
                 definition_memory_topk: int = 8,
                 definition_memory_value_dim: int = 256,
                 definition_memory_chunk: int = 256,
                 definition_memory2_slots: int = 0,
                 definition_memory2_key_dim: int = 128,
                 definition_memory2_topk: int = 8,
                 definition_memory2_value_dim: int = 256,
                 definition_memory2_chunk: int = 256,
                 definition_memory_concept_capacity: int = 0,
                 definition_memory2_concept_capacity: int = 0,
                 definition_lexicon_concepts: int = 0,
                 definition_lexicon_members: int = 24,
                 definition_lexicon_key_dim: int = 48,
                 definition_lexicon_top_concepts: int = 32,
                 definition_lexicon_top_members: int = 8,
                 definition_lexicon_chunk: int = 64,
                 hierarchy_words: int = 0,
                 hierarchy_senses: int = 0,
                 hierarchy_meta_fields: int = 4,
                 hierarchy_word_dim: int = 16,
                 hierarchy_sense_dim: int = 48,
                 hierarchy_meta_dim: int = 16,
                 hierarchy_max_senses_per_word: int = 4,
                 hierarchy_max_chunks_per_sense: int = 24,
                 hierarchy_top_words: int = 8,
                 hierarchy_top_senses: int = 4,
                 hierarchy_top_chunks: int = 4,
                 hierarchy_top_members: int = 8,
                 hierarchy_chunk: int = 64,
                 hierarchy_loops: int = 2,
                 hierarchy_lexicon_key_dim: int = 48,
                 hierarchy_relation_types: int = 32,
                 hierarchy_max_relation_edges: int = 500000):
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
            fusion_temporal_dim=int(fusion_temporal_dim),
            fusion_temporal_layers=int(fusion_temporal_layers),
            fusion_temporal_dilations=tuple(int(x) for x in fusion_temporal_dilations),
            fusion_temporal_kernel=int(fusion_temporal_kernel),
            fusion_temporal_long_dilations=tuple(int(x) for x in fusion_temporal_long_dilations),
            fusion_temporal_long_layers=int(fusion_temporal_long_layers),
            fusion_temporal_wide_dim=int(fusion_temporal_wide_dim),
            fusion_temporal_wide_layers=int(fusion_temporal_wide_layers),
            fusion_temporal_wide_dilations=tuple(
                int(x) for x in fusion_temporal_wide_dilations),
            fusion_temporal_wide_long_dilations=tuple(
                int(x) for x in fusion_temporal_wide_long_dilations),
            fusion_temporal_wide_long_layers=int(fusion_temporal_wide_long_layers),
            fusion_temporal_wide_kernel=int(fusion_temporal_wide_kernel),
            fusion_temporal_ultra_dim=int(fusion_temporal_ultra_dim),
            fusion_temporal_ultra_layers=int(fusion_temporal_ultra_layers),
            fusion_temporal_ultra_dilations=tuple(
                int(x) for x in fusion_temporal_ultra_dilations),
            fusion_temporal_ultra_kernel=int(fusion_temporal_ultra_kernel),
            fusion_temporal_ultra_windows=tuple(
                int(x) for x in fusion_temporal_ultra_windows),
            fusion_deep_hid=int(fusion_deep_hid),
            fusion_deep_extra_layers=int(fusion_deep_extra_layers),
            fusion_rich_head_hid=int(fusion_rich_head_hid),
            fusion_rich_channels=int(fusion_rich_channels),
            long_branch_dim=int(long_branch_dim),
            long_branch_layers=int(long_branch_layers),
            long_branch_heads=int(long_branch_heads),
            long_branch_head_dim=int(long_branch_head_dim),
            long_branch_mlp_hidden=int(long_branch_mlp_hidden),
            long_branch_conv_kernel=int(long_branch_conv_kernel),
            long_branch_chunk=int(long_branch_chunk),
            long_branch_use_frontier=bool(long_branch_use_frontier),
            long_branch_gate_init=float(long_branch_gate_init),
            long_branch_mode=str(long_branch_mode),
            long_branch_head_hid=int(long_branch_head_hid),
            long_branch_dropout=float(long_branch_dropout),
            long_branch_long_ctx_layers=int(long_branch_long_ctx_layers),
            long_branch_long_ctx_mlp_hidden=int(long_branch_long_ctx_mlp_hidden),
            long_branch_long_ctx_decay_bias=float(long_branch_long_ctx_decay_bias),
            long_branch_retrieval_inject=bool(long_branch_retrieval_inject),
            long_branch_fuse_hidden=bool(long_branch_fuse_hidden),
            long_branch_retrieval_hist_lags=max(1, int(long_branch_retrieval_hist_lags)),
            long_branch_per_bit_gate=bool(long_branch_per_bit_gate),
            long_branch_dilation_residual_layers=int(long_branch_dilation_residual_layers),
            long_branch_dilation_residual_windows=tuple(
                int(w) for w in long_branch_dilation_residual_windows),
            long_branch_dilation_residual_mlp_hidden=int(
                long_branch_dilation_residual_mlp_hidden),
            long_branch_dilation_retr_film=bool(long_branch_dilation_retr_film),
            long_branch_inblock_dilation=bool(long_branch_inblock_dilation),
            fusion_hidden_dilation=bool(fusion_hidden_dilation),
            long_branch_core_inject=bool(long_branch_core_inject),
            lora_rank=int(lora_rank),
            lora_alpha=float(lora_alpha),
            lora_targets=str(lora_targets),
            definition_memory_slots=int(definition_memory_slots),
            definition_memory_key_dim=int(definition_memory_key_dim),
            definition_memory_topk=int(definition_memory_topk),
            definition_memory_value_dim=int(definition_memory_value_dim),
            definition_memory_chunk=int(definition_memory_chunk),
            definition_memory2_slots=int(definition_memory2_slots),
            definition_memory2_key_dim=int(definition_memory2_key_dim),
            definition_memory2_topk=int(definition_memory2_topk),
            definition_memory2_value_dim=int(definition_memory2_value_dim),
            definition_memory2_chunk=int(definition_memory2_chunk),
            definition_memory_concept_capacity=int(definition_memory_concept_capacity),
            definition_memory2_concept_capacity=int(definition_memory2_concept_capacity),
            definition_lexicon_concepts=int(definition_lexicon_concepts),
            definition_lexicon_members=int(definition_lexicon_members),
            definition_lexicon_key_dim=int(definition_lexicon_key_dim),
            definition_lexicon_top_concepts=int(definition_lexicon_top_concepts),
            definition_lexicon_top_members=int(definition_lexicon_top_members),
            definition_lexicon_chunk=int(definition_lexicon_chunk),
            hierarchy_words=int(hierarchy_words),
            hierarchy_senses=int(hierarchy_senses),
            hierarchy_meta_fields=int(hierarchy_meta_fields),
            hierarchy_word_dim=int(hierarchy_word_dim),
            hierarchy_sense_dim=int(hierarchy_sense_dim),
            hierarchy_meta_dim=int(hierarchy_meta_dim),
            hierarchy_max_senses_per_word=int(hierarchy_max_senses_per_word),
            hierarchy_max_chunks_per_sense=int(hierarchy_max_chunks_per_sense),
            hierarchy_top_words=int(hierarchy_top_words),
            hierarchy_top_senses=int(hierarchy_top_senses),
            hierarchy_top_chunks=int(hierarchy_top_chunks),
            hierarchy_top_members=int(hierarchy_top_members),
            hierarchy_chunk=int(hierarchy_chunk),
            hierarchy_loops=int(hierarchy_loops),
            hierarchy_lexicon_key_dim=int(hierarchy_lexicon_key_dim),
            hierarchy_relation_types=int(hierarchy_relation_types),
            hierarchy_max_relation_edges=int(hierarchy_max_relation_edges),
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
        if int(long_branch_dim) > 0:
            self.long_branch = DenseLongContextBranch(
                dim=int(long_branch_dim), n_layers=int(long_branch_layers),
                n_heads=int(long_branch_heads), head_dim=int(long_branch_head_dim),
                mlp_hidden=int(long_branch_mlp_hidden),
                conv_kernel=int(long_branch_conv_kernel),
                chunk=int(long_branch_chunk),
                out_dim=(8 if str(long_branch_mode) == "logits"
                         else int(self.bit_core.config["d_model"])),
                use_frontier=bool(long_branch_use_frontier),
                gate_init=float(long_branch_gate_init),
                mode=str(long_branch_mode),
                head_hid=int(long_branch_head_hid),
                dropout=float(long_branch_dropout),
                long_ctx_layers=int(long_branch_long_ctx_layers),
                long_ctx_mlp_hidden=int(long_branch_long_ctx_mlp_hidden),
                long_ctx_decay_bias=float(long_branch_long_ctx_decay_bias),
                retrieval_inject=bool(long_branch_retrieval_inject),
                retrieval_channels=int(n_retrieval_channels),
                retrieval_channel_mask=retrieval_channel_mask,
                retrieval_hist_lags=int(long_branch_retrieval_hist_lags),
                per_bit_gate=bool(long_branch_per_bit_gate),
                dilation_residual_layers=int(long_branch_dilation_residual_layers),
                dilation_residual_windows=tuple(
                    int(w) for w in long_branch_dilation_residual_windows),
                dilation_residual_mlp_hidden=int(
                    long_branch_dilation_residual_mlp_hidden),
                dilation_retr_film=bool(long_branch_dilation_retr_film),
                inblock_dilation=bool(long_branch_inblock_dilation),
                core_inject=bool(long_branch_core_inject),
                core_inject_dim=int(self.bit_core.config["d_model"]))
        else:
            self.long_branch = None
        fusion_long_dim = (int(long_branch_dim)
                           if (bool(long_branch_fuse_hidden)
                               and int(long_branch_dim) > 0
                               and str(long_branch_mode) == "logits")
                           else 0)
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
            wide_hid=int(fusion_wide_hid),
            temporal_dim=int(fusion_temporal_dim),
            temporal_layers=int(fusion_temporal_layers),
            temporal_dilations=tuple(int(x) for x in fusion_temporal_dilations),
            temporal_kernel=int(fusion_temporal_kernel),
            temporal_long_dilations=tuple(int(x) for x in fusion_temporal_long_dilations),
            temporal_long_layers=int(fusion_temporal_long_layers),
            temporal_wide_dim=int(fusion_temporal_wide_dim),
            temporal_wide_layers=int(fusion_temporal_wide_layers),
            temporal_wide_dilations=tuple(int(x) for x in fusion_temporal_wide_dilations),
            temporal_wide_long_dilations=tuple(
                int(x) for x in fusion_temporal_wide_long_dilations),
            temporal_wide_long_layers=int(fusion_temporal_wide_long_layers),
            temporal_wide_kernel=int(fusion_temporal_wide_kernel),
            temporal_ultra_dim=int(fusion_temporal_ultra_dim),
            temporal_ultra_layers=int(fusion_temporal_ultra_layers),
            temporal_ultra_dilations=tuple(
                int(x) for x in fusion_temporal_ultra_dilations),
            temporal_ultra_kernel=int(fusion_temporal_ultra_kernel),
            temporal_ultra_windows=tuple(
                int(x) for x in fusion_temporal_ultra_windows),
            long_dim=fusion_long_dim,
            deep_hid=int(fusion_deep_hid),
            deep_extra_layers=int(fusion_deep_extra_layers),
            rich_head_hid=int(fusion_rich_head_hid),
            rich_channels=int(fusion_rich_channels),
            hidden_dilation=bool(fusion_hidden_dilation))
        if int(lora_rank) > 0:
            _targets = tuple(x.strip() for x in str(lora_targets).split(",") if x.strip())
            n_wrapped, n_lora = inject_lora_linear_modules(
                self, int(lora_rank), float(lora_alpha), _targets)
            print(f"LORA_INJECTED wrapped={n_wrapped} params={n_lora}", flush=True)
        self.definition_memory = (
            ActiveDefinitionMemory(
                query_dim=int(self.bit_core.config["d_model"]),
                slots=int(definition_memory_slots),
                key_dim=int(definition_memory_key_dim),
                topk=int(definition_memory_topk),
                value_dim=int(definition_memory_value_dim),
                chunk=int(definition_memory_chunk),
                concept_capacity=int(definition_memory_concept_capacity))
            if int(definition_memory_slots) > 0 else None)
        self.definition_memory2 = (
            ActiveDefinitionMemory(
                query_dim=int(self.bit_core.config["d_model"]),
                slots=int(definition_memory2_slots),
                key_dim=int(definition_memory2_key_dim),
                topk=int(definition_memory2_topk),
                value_dim=int(definition_memory2_value_dim),
                chunk=int(definition_memory2_chunk),
                concept_capacity=int(definition_memory2_concept_capacity))
            if int(definition_memory2_slots) > 0 else None)
        self.definition_lexicon = (
            ActiveConceptLexicon(
                query_dim=int(self.bit_core.config["d_model"]),
                concepts=int(definition_lexicon_concepts),
                members=int(definition_lexicon_members),
                key_dim=int(definition_lexicon_key_dim),
                top_concepts=int(definition_lexicon_top_concepts),
                top_members=int(definition_lexicon_top_members),
                chunk=int(definition_lexicon_chunk))
            if int(definition_lexicon_concepts) > 0 else None)
        self.hierarchy = (
            SymbioticHierarchy(
                query_dim=int(self.bit_core.config["d_model"]),
                words=int(hierarchy_words), senses=int(hierarchy_senses),
                meta_fields=int(hierarchy_meta_fields),
                word_dim=int(hierarchy_word_dim),
                sense_dim=int(hierarchy_sense_dim),
                meta_dim=int(hierarchy_meta_dim),
                max_senses_per_word=int(hierarchy_max_senses_per_word),
                max_chunks_per_sense=int(hierarchy_max_chunks_per_sense),
                top_words=int(hierarchy_top_words),
                top_senses=int(hierarchy_top_senses),
                top_chunks=int(hierarchy_top_chunks),
                top_members=int(hierarchy_top_members),
                chunk=int(hierarchy_chunk), loops=int(hierarchy_loops),
                lexicon_key_dim=int(hierarchy_lexicon_key_dim),
                relation_types=int(hierarchy_relation_types),
                max_relation_edges=int(hierarchy_max_relation_edges))
            if int(hierarchy_words) > 0 and int(hierarchy_senses) > 0 else None)

    def _fuse_from_core(self, h_core: torch.Tensor, core_logits: torch.Tensor,
                        input_bits: torch.Tensor, target_bits: torch.Tensor,
                        retr_logits: Optional[torch.Tensor],
                        retr_mask: Optional[torch.Tensor],
                        long_hidden: Optional[torch.Tensor] = None):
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
            hash_feat=hash_feat, input_bits=input_bits,
            long_hidden=long_hidden)
        if self.definition_memory is not None:
            final_logits = final_logits + self.definition_memory.read(
                h_core, target_bits)
        if self.definition_memory2 is not None:
            final_logits = final_logits + self.definition_memory2.read(
                h_core, target_bits)
        if self.definition_lexicon is not None:
            final_logits = final_logits + self.definition_lexicon.read(
                h_core, target_bits)
        if self.hierarchy is not None:
            final_logits = final_logits + self.hierarchy.read(
                h_core, target_bits, lexicon=self.definition_lexicon)
        return final_logits, {
            "core_logits": core_logits,
            "ortho_loss": self.fusion.orthogonal_loss(pc, pn, pb),
        }

    def forward_base_components(self, input_bits: torch.Tensor,
                                target_bits: torch.Tensor,
                                retr_logits: Optional[torch.Tensor] = None,
                                retr_mask: Optional[torch.Tensor] = None,
                                return_aux: bool = False,
                                long_hidden: Optional[torch.Tensor] = None):
        """Base unified path without the dense long-context branch."""
        h_core, core_logits = self.bit_core.forward_hidden_bits(
            input_bits, target_bits)
        final_logits, aux = self._fuse_from_core(
            h_core, core_logits, input_bits, target_bits, retr_logits, retr_mask,
            long_hidden=long_hidden)
        return (final_logits, aux) if return_aux else final_logits

    def forward_components(self, input_bits: torch.Tensor,
                           target_bits: torch.Tensor,
                           retr_logits: Optional[torch.Tensor] = None,
                           retr_mask: Optional[torch.Tensor] = None,
                           return_aux: bool = False):
        branch_mode = (self.long_branch.mode
                       if self.long_branch is not None else None)
        if branch_mode == "hidden":
            h_core, core_logits = self.bit_core.forward_hidden_bits(
                input_bits, target_bits)
            h_res = self.long_branch.encode_bits(input_bits)
            if self.training:
                h_res = F.dropout(h_res, p=0.1)
            h_core = h_core + h_res
            core_logits = self.bit_core.bit_head(h_core, target_bits)
            final_logits, aux = self._fuse_from_core(
                h_core, core_logits, input_bits, target_bits,
                retr_logits, retr_mask)
        else:
            branch_logits = None
            long_hidden = None
            if branch_mode == "logits":
                side_hidden = None
                if getattr(self.long_branch, "core_inject_proj", None) is not None:
                    h_core, core_logits = self.bit_core.forward_hidden_bits(
                        input_bits, target_bits)
                    side_hidden = h_core
                    branch_logits, long_hidden = self.long_branch.forward_with_hidden(
                        input_bits, target_bits,
                        retr_logits=retr_logits, retr_mask=retr_mask,
                        side_hidden=side_hidden)
                    final_logits, aux = self._fuse_from_core(
                        h_core, core_logits, input_bits, target_bits,
                        retr_logits, retr_mask, long_hidden=long_hidden)
                    final_logits = final_logits + branch_logits
                    return (final_logits, aux) if return_aux else final_logits
                if self.fusion.long_proj is not None:
                    branch_logits, long_hidden = self.long_branch.forward_with_hidden(
                        input_bits, target_bits,
                        retr_logits=retr_logits, retr_mask=retr_mask)
                else:
                    branch_logits = self.long_branch(
                        input_bits, target_bits,
                        retr_logits=retr_logits, retr_mask=retr_mask)
            final_logits, aux = self.forward_base_components(
                input_bits, target_bits, retr_logits=retr_logits,
                retr_mask=retr_mask, return_aux=True,
                long_hidden=long_hidden)
            if branch_mode == "logits":
                final_logits = final_logits + branch_logits
        return (final_logits, aux) if return_aux else final_logits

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
            branch_h = None
            if self.long_branch is not None:
                if self.long_branch.mode == "hidden":
                    hc = hc + self.long_branch.encode_bits(bits)[:, -1:, :]
                else:
                    branch_h = self.long_branch.encode_hidden(bits)[:, -1:, :]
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
                fl = self.fusion.forward_projected(
                    pc, pn, pb, prefix, cl, hash_feat=hash_feat,
                    input_bits=bits[:, -1:, :], long_hidden=branch_h)
                if branch_h is not None:
                    bl = self.long_branch.bit_head.logits_step(branch_h, prefix)
                    fl = fl + (self.long_branch.out_alpha
                               * self.long_branch.res_gate * bl)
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
    for name in ("bit_core", "notokenlm", "bytelm", "fusion", "long_branch",
                 "definition_memory", "definition_memory2",
                 "definition_lexicon", "hierarchy"):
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
                            fusion_wide_hid_override: Optional[int] = None,
                            fusion_temporal_dim_override: Optional[int] = None,
                            fusion_temporal_layers_override: Optional[int] = None,
                            fusion_temporal_dilations_override=None,
                            fusion_temporal_kernel_override: Optional[int] = None,
                            fusion_temporal_long_dilations_override=None,
                            fusion_temporal_long_layers_override: Optional[int] = None,
                            fusion_temporal_wide_dim_override: Optional[int] = None,
                            fusion_temporal_wide_layers_override: Optional[int] = None,
                            fusion_temporal_wide_dilations_override=None,
                            fusion_temporal_wide_long_dilations_override=None,
                            fusion_temporal_wide_long_layers_override: Optional[int] = None,
                            fusion_temporal_wide_kernel_override: Optional[int] = None,
                            fusion_temporal_ultra_dim_override: Optional[int] = None,
                            fusion_temporal_ultra_layers_override: Optional[int] = None,
                            fusion_temporal_ultra_dilations_override=None,
                            fusion_temporal_ultra_kernel_override: Optional[int] = None,
                            fusion_temporal_ultra_windows_override=None,
                            core_long_mem_buckets_override: Optional[int] = None,
                            core_long_mem_dim_override: Optional[int] = None,
                            core_long_mem_offsets_override=None,
                            core_long_mem_views_override: Optional[int] = None,
                            long_branch_dim_override: Optional[int] = None,
                            long_branch_layers_override: Optional[int] = None,
                            long_branch_heads_override: Optional[int] = None,
                            long_branch_head_dim_override: Optional[int] = None,
                            long_branch_mlp_hidden_override: Optional[int] = None,
                            long_branch_conv_kernel_override: Optional[int] = None,
                            long_branch_chunk_override: Optional[int] = None,
                            long_branch_use_frontier_override: Optional[bool] = None,
                            long_branch_gate_init_override: Optional[float] = None,
                            long_branch_mode_override: Optional[str] = None,
                            long_branch_head_hid_override: Optional[int] = None,
                            long_branch_dropout_override: Optional[float] = None,
                            long_branch_long_ctx_layers_override: Optional[int] = None,
                            long_branch_long_ctx_mlp_hidden_override: Optional[int] = None,
                            long_branch_long_ctx_decay_bias_override: Optional[float] = None,
                            long_branch_retrieval_inject_override: Optional[bool] = None,
                            long_branch_fuse_hidden_override: Optional[bool] = None):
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
    if core_long_mem_buckets_override is not None:
        cfg["core_config"]["long_mem_buckets"] = int(core_long_mem_buckets_override)
    if core_long_mem_dim_override is not None:
        cfg["core_config"]["long_mem_dim"] = int(core_long_mem_dim_override)
    if core_long_mem_offsets_override is not None:
        cfg["core_config"]["long_mem_offsets"] = [
            int(x) for x in core_long_mem_offsets_override]
    if core_long_mem_views_override is not None:
        cfg["core_config"]["long_mem_views"] = int(core_long_mem_views_override)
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
    if fusion_temporal_dim_override is not None:
        cfg["fusion_temporal_dim"] = int(fusion_temporal_dim_override)
    if fusion_temporal_layers_override is not None:
        cfg["fusion_temporal_layers"] = int(fusion_temporal_layers_override)
    if fusion_temporal_dilations_override is not None:
        cfg["fusion_temporal_dilations"] = [
            int(x) for x in fusion_temporal_dilations_override]
    if fusion_temporal_kernel_override is not None:
        cfg["fusion_temporal_kernel"] = int(fusion_temporal_kernel_override)
    if fusion_temporal_long_dilations_override is not None:
        cfg["fusion_temporal_long_dilations"] = [
            int(x) for x in fusion_temporal_long_dilations_override]
    if fusion_temporal_long_layers_override is not None:
        cfg["fusion_temporal_long_layers"] = int(fusion_temporal_long_layers_override)
    if fusion_temporal_wide_dim_override is not None:
        cfg["fusion_temporal_wide_dim"] = int(fusion_temporal_wide_dim_override)
    if fusion_temporal_wide_layers_override is not None:
        cfg["fusion_temporal_wide_layers"] = int(fusion_temporal_wide_layers_override)
    if fusion_temporal_wide_dilations_override is not None:
        cfg["fusion_temporal_wide_dilations"] = [
            int(x) for x in fusion_temporal_wide_dilations_override]
    if fusion_temporal_wide_long_dilations_override is not None:
        cfg["fusion_temporal_wide_long_dilations"] = [
            int(x) for x in fusion_temporal_wide_long_dilations_override]
    if fusion_temporal_wide_long_layers_override is not None:
        cfg["fusion_temporal_wide_long_layers"] = int(
            fusion_temporal_wide_long_layers_override)
    if fusion_temporal_wide_kernel_override is not None:
        cfg["fusion_temporal_wide_kernel"] = int(fusion_temporal_wide_kernel_override)
    if fusion_temporal_ultra_dim_override is not None:
        cfg["fusion_temporal_ultra_dim"] = int(fusion_temporal_ultra_dim_override)
    if fusion_temporal_ultra_layers_override is not None:
        cfg["fusion_temporal_ultra_layers"] = int(fusion_temporal_ultra_layers_override)
    if fusion_temporal_ultra_dilations_override is not None:
        cfg["fusion_temporal_ultra_dilations"] = [
            int(x) for x in fusion_temporal_ultra_dilations_override]
    if fusion_temporal_ultra_kernel_override is not None:
        cfg["fusion_temporal_ultra_kernel"] = int(fusion_temporal_ultra_kernel_override)
    if fusion_temporal_ultra_windows_override is not None:
        cfg["fusion_temporal_ultra_windows"] = [
            int(x) for x in fusion_temporal_ultra_windows_override]
    if long_branch_dim_override is not None:
        cfg["long_branch_dim"] = int(long_branch_dim_override)
    if long_branch_layers_override is not None:
        cfg["long_branch_layers"] = int(long_branch_layers_override)
    if long_branch_heads_override is not None:
        cfg["long_branch_heads"] = int(long_branch_heads_override)
    if long_branch_head_dim_override is not None:
        cfg["long_branch_head_dim"] = int(long_branch_head_dim_override)
    if long_branch_mlp_hidden_override is not None:
        cfg["long_branch_mlp_hidden"] = int(long_branch_mlp_hidden_override)
    if long_branch_conv_kernel_override is not None:
        cfg["long_branch_conv_kernel"] = int(long_branch_conv_kernel_override)
    if long_branch_chunk_override is not None:
        cfg["long_branch_chunk"] = int(long_branch_chunk_override)
    if long_branch_use_frontier_override is not None:
        cfg["long_branch_use_frontier"] = bool(long_branch_use_frontier_override)
    if long_branch_gate_init_override is not None:
        cfg["long_branch_gate_init"] = float(long_branch_gate_init_override)
    if long_branch_mode_override is not None:
        cfg["long_branch_mode"] = str(long_branch_mode_override)
    if long_branch_head_hid_override is not None:
        cfg["long_branch_head_hid"] = int(long_branch_head_hid_override)
    if long_branch_dropout_override is not None:
        cfg["long_branch_dropout"] = float(long_branch_dropout_override)
    if long_branch_long_ctx_layers_override is not None:
        cfg["long_branch_long_ctx_layers"] = int(
            long_branch_long_ctx_layers_override)
    if long_branch_long_ctx_mlp_hidden_override is not None:
        cfg["long_branch_long_ctx_mlp_hidden"] = int(
            long_branch_long_ctx_mlp_hidden_override)
    if long_branch_long_ctx_decay_bias_override is not None:
        cfg["long_branch_long_ctx_decay_bias"] = float(
            long_branch_long_ctx_decay_bias_override)
    if long_branch_retrieval_inject_override is not None:
        cfg["long_branch_retrieval_inject"] = bool(
            long_branch_retrieval_inject_override)
    if long_branch_fuse_hidden_override is not None:
        cfg["long_branch_fuse_hidden"] = bool(
            long_branch_fuse_hidden_override)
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
        fusion_temporal_dim=int(cfg.get("fusion_temporal_dim", 0)),
        fusion_temporal_layers=int(cfg.get("fusion_temporal_layers", 2)),
        fusion_temporal_dilations=tuple(
            cfg.get("fusion_temporal_dilations", (1, 2, 4, 8, 16, 32))),
        fusion_temporal_kernel=int(cfg.get("fusion_temporal_kernel", 3)),
        fusion_temporal_long_dilations=tuple(
            cfg.get("fusion_temporal_long_dilations", ())),
        fusion_temporal_long_layers=int(
            cfg.get("fusion_temporal_long_layers", 0)),
        fusion_temporal_wide_dim=int(cfg.get("fusion_temporal_wide_dim", 0)),
        fusion_temporal_wide_layers=int(cfg.get("fusion_temporal_wide_layers", 2)),
        fusion_temporal_wide_dilations=tuple(
            cfg.get("fusion_temporal_wide_dilations", (1, 2, 4, 8, 16, 32))),
        fusion_temporal_wide_long_dilations=tuple(
            cfg.get("fusion_temporal_wide_long_dilations",
                    (64, 128, 256, 512, 1024))),
        fusion_temporal_wide_long_layers=int(
            cfg.get("fusion_temporal_wide_long_layers", 2)),
        fusion_temporal_wide_kernel=int(
            cfg.get("fusion_temporal_wide_kernel", 3)),
        fusion_temporal_ultra_dim=int(cfg.get("fusion_temporal_ultra_dim", 0)),
        fusion_temporal_ultra_layers=int(cfg.get("fusion_temporal_ultra_layers", 2)),
        fusion_temporal_ultra_dilations=tuple(
            cfg.get("fusion_temporal_ultra_dilations",
                    (1, 4, 16, 64, 256, 1024, 2048, 4096))),
        fusion_temporal_ultra_kernel=int(
            cfg.get("fusion_temporal_ultra_kernel", 3)),
        fusion_temporal_ultra_windows=tuple(
            cfg.get("fusion_temporal_ultra_windows", (64, 256, 1024, 4096))),
        fusion_deep_hid=int(cfg.get("fusion_deep_hid", 0)),
        fusion_deep_extra_layers=int(cfg.get("fusion_deep_extra_layers", 0)),
        fusion_rich_head_hid=int(cfg.get("fusion_rich_head_hid", 0)),
        fusion_rich_channels=int(cfg.get("fusion_rich_channels", 0)),
        long_branch_dim=int(cfg.get("long_branch_dim", 0)),
        long_branch_layers=int(cfg.get("long_branch_layers", 8)),
        long_branch_heads=int(cfg.get("long_branch_heads", 8)),
        long_branch_head_dim=int(cfg.get("long_branch_head_dim", 64)),
        long_branch_mlp_hidden=int(cfg.get("long_branch_mlp_hidden", 1536)),
        long_branch_conv_kernel=int(cfg.get("long_branch_conv_kernel", 5)),
        long_branch_chunk=int(cfg.get("long_branch_chunk", 256)),
        long_branch_use_frontier=bool(cfg.get("long_branch_use_frontier", True)),
        long_branch_gate_init=float(cfg.get("long_branch_gate_init", 0.1)),
        long_branch_mode=str(cfg.get("long_branch_mode", "hidden")),
        long_branch_head_hid=int(cfg.get("long_branch_head_hid", 256)),
        long_branch_dropout=float(cfg.get("long_branch_dropout", 0.0)),
        long_branch_long_ctx_layers=int(cfg.get("long_branch_long_ctx_layers", 0)),
        long_branch_long_ctx_mlp_hidden=int(
            cfg.get("long_branch_long_ctx_mlp_hidden", 384)),
        long_branch_long_ctx_decay_bias=float(
            cfg.get("long_branch_long_ctx_decay_bias", -6.5)),
        long_branch_retrieval_inject=bool(
            cfg.get("long_branch_retrieval_inject", False)),
        long_branch_fuse_hidden=bool(
            cfg.get("long_branch_fuse_hidden", False)),
        definition_memory_slots=int(cfg.get("definition_memory_slots", 0)),
        definition_memory_key_dim=int(cfg.get("definition_memory_key_dim", 128)),
        definition_memory_topk=int(cfg.get("definition_memory_topk", 8)),
        definition_memory_value_dim=int(cfg.get("definition_memory_value_dim", 256)),
        definition_memory_chunk=int(cfg.get("definition_memory_chunk", 256)),
        definition_memory2_slots=int(cfg.get("definition_memory2_slots", 0)),
        definition_memory2_key_dim=int(cfg.get("definition_memory2_key_dim", 128)),
        definition_memory2_topk=int(cfg.get("definition_memory2_topk", 8)),
        definition_memory2_value_dim=int(cfg.get("definition_memory2_value_dim", 256)),
        definition_memory2_chunk=int(cfg.get("definition_memory2_chunk", 256)),
        definition_memory_concept_capacity=int(cfg.get("definition_memory_concept_capacity", 0)),
        definition_memory2_concept_capacity=int(cfg.get("definition_memory2_concept_capacity", 0)),
        definition_lexicon_concepts=int(cfg.get("definition_lexicon_concepts", 0)),
        definition_lexicon_members=int(cfg.get("definition_lexicon_members", 24)),
        definition_lexicon_key_dim=int(cfg.get("definition_lexicon_key_dim", 48)),
        definition_lexicon_top_concepts=int(cfg.get("definition_lexicon_top_concepts", 32)),
        definition_lexicon_top_members=int(cfg.get("definition_lexicon_top_members", 8)),
        definition_lexicon_chunk=int(cfg.get("definition_lexicon_chunk", 64)),
        hierarchy_words=int(cfg.get("hierarchy_words", 0)),
        hierarchy_senses=int(cfg.get("hierarchy_senses", 0)),
        hierarchy_meta_fields=int(cfg.get("hierarchy_meta_fields", 4)),
        hierarchy_word_dim=int(cfg.get("hierarchy_word_dim", 16)),
        hierarchy_sense_dim=int(cfg.get("hierarchy_sense_dim", 48)),
        hierarchy_meta_dim=int(cfg.get("hierarchy_meta_dim", 16)),
        hierarchy_max_senses_per_word=int(cfg.get("hierarchy_max_senses_per_word", 4)),
        hierarchy_max_chunks_per_sense=int(cfg.get("hierarchy_max_chunks_per_sense", 24)),
        hierarchy_top_words=int(cfg.get("hierarchy_top_words", 8)),
        hierarchy_top_senses=int(cfg.get("hierarchy_top_senses", 4)),
        hierarchy_top_chunks=int(cfg.get("hierarchy_top_chunks", 4)),
        hierarchy_top_members=int(cfg.get("hierarchy_top_members", 8)),
        hierarchy_chunk=int(cfg.get("hierarchy_chunk", 64)),
        hierarchy_loops=int(cfg.get("hierarchy_loops", 2)),
        hierarchy_lexicon_key_dim=int(cfg.get("hierarchy_lexicon_key_dim", 48)),
        hierarchy_relation_types=int(cfg.get("hierarchy_relation_types", 32)),
        hierarchy_max_relation_edges=int(cfg.get("hierarchy_max_relation_edges", 500000)),
        long_branch_retrieval_hist_lags=int(
            cfg.get("long_branch_retrieval_hist_lags", 1)),
        long_branch_per_bit_gate=bool(cfg.get("long_branch_per_bit_gate", False)),
        long_branch_dilation_residual_layers=int(
            cfg.get("long_branch_dilation_residual_layers", 0)),
        long_branch_dilation_residual_windows=tuple(
            int(w) for w in cfg.get("long_branch_dilation_residual_windows", ())),
        long_branch_dilation_residual_mlp_hidden=int(
            cfg.get("long_branch_dilation_residual_mlp_hidden", 0)),
        long_branch_dilation_retr_film=bool(cfg.get("long_branch_dilation_retr_film", False)),
        long_branch_inblock_dilation=bool(cfg.get("long_branch_inblock_dilation", False)),
        fusion_hidden_dilation=bool(cfg.get("fusion_hidden_dilation", False)),
        long_branch_core_inject=bool(cfg.get("long_branch_core_inject", False)),
        lora_rank=int(cfg.get("lora_rank", 0)),
        lora_alpha=float(cfg.get("lora_alpha", 1.0)),
        lora_targets=str(cfg.get("lora_targets", "long_branch.blocks,long_branch.long_blocks,bit_core.blocks,fusion")),
    )
    weights = dict(payload["weights"])
    if model.fusion.hash_mem is None:
        for k in list(weights.keys()):
            if (k.startswith("fusion.hash_mem.")
                    or k in ("fusion.hash_proj.weight", "fusion.alpha_hash")):
                weights.pop(k)
    for prefix in ("bit_core", "notokenlm", "bytelm"):
        mod = getattr(model, prefix)
        if getattr(mod, "hash_mem", None) is None:
            for k in list(weights.keys()):
                if (k.startswith(prefix + ".hash_mem.")
                        or k in (prefix + ".hash_proj.weight",
                                 prefix + ".alpha_hash")):
                    weights.pop(k)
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
    allowed_defmem_new = ("definition_memory.superpos_", "definition_memory.unknown_",
                          "definition_memory.slot_protected",
                          "definition_memory.collapse_threshold",
                          "definition_memory2.",
                          "definition_memory.novelty_", "definition_memory2.novelty_",
                          "definition_lexicon.", "hierarchy.")
    if unexpected or any(k not in allowed_missing
                         and not k.endswith(allowed_suffixes)
                         and not any(s in k for s in allowed_infixes)
                         and not k.startswith("fusion.wide_")
                         and not k.startswith("fusion.temp_")
                         and not k.startswith("bit_core.long_mem")
                         and not k.startswith("long_branch.")
                         and not k.startswith("fusion.long_proj")
                         and not k.startswith("fusion.deep_")
                         and not k.startswith("fusion.rich_")
                         and not k.startswith(allowed_defmem_new)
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
                             online_residual_mask=None,
                             online_residual_rich_ppm: bool = False,
                             online_residual_extra_channels=None,
                             online_residual_base_lr_mult: float = 1.0,
                             online_residual_bias_lr_mult: float = 1.0,
                             online_residual_grad_decay: float = 1.0):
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
            base_np = logits.detach().float().cpu().numpy()
            core_np = core_logits.detach().float().cpu().numpy()
            y_np = tgt.detach().float().cpu().numpy()
            r_np = None
            rmask_list = None
            if (online_residual_extra_channels is not None
                    and len(online_residual_extra_channels) > 0):
                if rl is None:
                    raise ValueError(
                        "online_residual_extra_channels requires retr_logits")
                flat_b = np.ascontiguousarray(arr.reshape(1, -1), dtype=np.uint8)
                zero_base = np.zeros((1, flat_b.shape[1], 40, 8),
                                     dtype=np.float32)
                rich = scan_rich_retrieval_extra(
                    flat_b, zero_base, base_mask=[1] * 40)
                rich_np = np.ascontiguousarray(rich[0, 1:, :, :][None],
                                               dtype=np.float32)
                old_np = rl.detach().float().cpu().numpy()
                comb = np.ascontiguousarray(
                    np.concatenate([old_np, rich_np], axis=2),
                    dtype=np.float32)
                sel = [int(c) for c in online_residual_extra_channels]
                if any(c < 0 or c >= comb.shape[2] for c in sel):
                    raise ValueError("online residual extra channel out of range")
                r_np = np.ascontiguousarray(comb[:, :, sel, :],
                                            dtype=np.float32)
                rmask_list = [1.0] * len(sel)
            elif online_residual_rich_ppm:
                flat_b = np.ascontiguousarray(arr.reshape(1, -1), dtype=np.uint8)
                zero_base = np.zeros((1, flat_b.shape[1], 40, 8),
                                     dtype=np.float32)
                rich = scan_rich_retrieval_extra(
                    flat_b, zero_base, base_mask=[1] * 40)
                r_np = np.ascontiguousarray(
                    rich[0, 1:, 0, :].reshape(1, -1, 1, 8).astype(np.float32))
                rmask_list = [1.0]
            elif rl is not None:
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
                initial_prev_byte=int(arr[0]),
                base_lr_mult=float(online_residual_base_lr_mult),
                bias_lr_mult=float(online_residual_bias_lr_mult),
                grad_decay=float(online_residual_grad_decay))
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


@torch.no_grad()
def evaluate_branch_train_calib_bpb(model: nn.Module, calib_bytes: np.ndarray,
                                    device="cuda") -> Tuple[float, list]:
    """Standalone train-calib BPB of the dense long-context logit branch."""
    if model.long_branch is None or model.long_branch.mode != "logits":
        raise ValueError("model has no logit-mode dense long branch")
    was_training = model.training
    model.eval()
    try:
        arr = np.asarray(calib_bytes, dtype=np.uint8).reshape(-1)
        seg_bytes = int(arr.size // 4)
        stream = torch.from_numpy(arr.astype(np.int64))[None].to(device)
        bits = bytes_to_bits_torch(stream)
        inp = bits[:, :-1]
        tgt = bits[:, 1:]
        logits = model.long_branch.forward_logits(inp, tgt).float()
        bce = F.binary_cross_entropy_with_logits(
            logits, tgt.float(), reduction="none").sum(-1)[0] / math.log(2.0)
        first = torch.full((1,), 8.0, device=logits.device)
        losses = torch.cat([first, bce], dim=0).reshape(4, seg_bytes)
        return (float(losses.mean().item()),
                [float(x) for x in losses.mean(dim=1).tolist()])
    finally:
        model.train(was_training)

# ===========================================================================
# Unified causal online context mixing front end
# (bit-level online mixer, count-level corpus/local mixer, prequential
# top-level residual mixer) and deterministic v7d feature builder.  All of
# these live in the single unified module; no separate runtime modules.
# ===========================================================================

# ---------------------------------------------------------------------------
# Causal bit-level online context mixer
# ---------------------------------------------------------------------------
_ONLINE_MIXER_CXX = r'''
#include <vector>
#include <unordered_map>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <omp.h>
using namespace std;
using u8 = uint8_t; using u32 = uint32_t; using u64 = uint64_t;

static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline u8 lower_ascii(u8 c) { return (c >= 'A' && c <= 'Z') ? (u8)(c + 32) : c; }

struct SmallCounts {
    vector<pair<u8, u32>> v;
    void add(u8 c) {
        for (auto &p : v) if (p.first == c) { if (p.second < 1000000000u) p.second++; return; }
        if (v.size() < 256) v.push_back({c, 1});
    }
};

static inline void byte_expert_logits(const SmallCounts& sc, u8 y, double beta,
                                      float* out8) {
    // Conditional bit logits from sparse byte counts + symmetric beta prior.
    // y supplies only prefix bits < b, so each output bit is causal.
    for (int b = 0; b < 8; b++) {
        int width = 1 << (8 - b);
        int pfx = (b == 0) ? 0 : ((int)y >> (8 - b));
        int lo = pfx * width, mid = lo + (width >> 1), hi = lo + width;
        double m0 = 0.0, m1 = 0.0;
        for (const auto& p : sc.v) {
            int v = (int)p.first;
            if (v >= lo && v < hi) {
                if (v < mid) m0 += (double)p.second; else m1 += (double)p.second;
            }
        }
        double tot = m0 + m1;
        double logit = 0.0;
        if (tot > 0.0) {
            double p1 = (m1 + beta) / (tot + 2.0 * beta);
            if (p1 < 1e-6) p1 = 1e-6; if (p1 > 1.0 - 1e-6) p1 = 1.0 - 1e-6;
            logit = log(p1 / (1.0 - p1));
            if (logit < -6.0) logit = -6.0; if (logit > 6.0) logit = 6.0;
        }
        out8[b] = (float)logit;
    }
}

static inline int byte_class(u8 c) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') return 0;
    if (c >= 'a' && c <= 'z') return 1;
    if (c >= 'A' && c <= 'Z') return 2;
    if (c >= '0' && c <= '9') return 3;
    return 4;
}

static const int N_BYTE_EXP = 8;
static const int N_BIT_EXP = 4;
static const int N_LOCAL_EXPERTS = 14; // 8 byte + 4 bit + 1 match + 1 bias
static const int BYTE_OFF[8][4] = {
    {1, 2, 3, 5}, {1, 3, 5, 7}, {2, 3, 4, 0}, {1, 4, 8, 0},
    {1, 2, 4, 8}, {1, 2, 3, 0}, {1, 0, 0, 0}, {1, 2, 0, 0}
};
static const int BYTE_LEN[8] = {4, 4, 3, 3, 4, 3, 1, 2};
static const int BYTE_LOWER[8] = {0, 0, 0, 0, 0, 1, 0, 0};
static const double BYTE_BETA[8] = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
static const int BIT_ORDERS[4] = {0, 1, 2, 3};
static const int MATCH_CANDS = 8;

static inline u64 bit_ctx_key(int om, int ord, int b, int pfx,
                              const u8* s, int t) {
    u64 h = (u64)((b << 8) | pfx);
    for (int j = 1; j <= ord; j++)
        h = h * 1000003ULL + (u64)s[t - j] + 1ULL;
    return mix64(h ^ ((u64)(om + 1) << 56));
}

static inline float bit_ctx_logit(
    const unordered_map<u64, pair<u32, u32>>& bm, int om, int ord,
    int b, int pfx, const u8* s, int t) {
    if (t < ord) return 0.0f;
    u64 h = bit_ctx_key(om, ord, b, pfx, s, t);
    auto it = bm.find(h);
    if (it == bm.end()) return 0.0f;
    double n0 = (double)it->second.first, n1 = (double)it->second.second;
    double p1 = (n1 + 0.5) / (n0 + n1 + 1.0);
    double lg = log(p1 / (1.0 - p1));
    if (lg < -5.0) lg = -5.0; if (lg > 5.0) lg = 5.0;
    return (float)lg;
}

struct MatchCands { int p[MATCH_CANDS]; int n = 0; };

extern "C" int sscf_online_mixer_scan(
    int N, int T, const unsigned char* queries,
    int n_base, const float* base_logits, const int* base_mask,
    int n_modes, const int* mode_buckets, const int* mode_bucket_kind,
    const double* mode_lr, const float* init_w,
    float* out_bits, int* out_meta) {
    if (N <= 0 || T <= 1 || n_modes <= 0) return 1;
    const int n_experts = n_base + N_LOCAL_EXPERTS;
    const int old_byte_base = n_base;
    const int old_bit_base = n_base + 6;
    const int match_expert_idx = n_base + 10;
    const int bias_expert_idx = n_base + 11;
    const int new_byte_base = n_base + 12;
    const double eps = 1e-5;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int row = 0; row < N; row++) {
        const u8* s = queries + (size_t)row * T;
        const float* brow = base_logits ? (base_logits + (size_t)row * T * n_base * 8) : nullptr;
        // Per-mode weight and AdaGrad accumulators:
        // [8 bits][bucket][n_experts]
        vector<vector<double>> W(n_modes), G2(n_modes);
        vector<int> WB(n_modes);
        for (int mi = 0; mi < n_modes; mi++) {
            if (mode_bucket_kind[mi] >= 100) { WB[mi] = 0; continue; }
            int B = max(1, min(32, mode_buckets[mi]));
            WB[mi] = B;
            size_t sz = (size_t)8 * B * n_experts;
            W[mi].assign(sz, 0.0);
            G2[mi].assign(sz, 1e-6);
            if (init_w) {
                for (int b = 0; b < 8; b++)
                    for (int bk = 0; bk < B; bk++)
                        for (int e = 0; e < n_experts; e++)
                            W[mi][((size_t)b * B + bk) * n_experts + e] =
                                (double)init_w[(size_t)b * n_experts + e];
            }
        }
        // Online local models
        vector<unordered_map<u64, SmallCounts>> byte_maps(N_BYTE_EXP);
        for (int m = 0; m < N_BYTE_EXP; m++) byte_maps[m].reserve(2048);
        vector<unordered_map<u64, pair<u32, u32>>> bit_maps(N_BIT_EXP);
        for (int m = 0; m < N_BIT_EXP; m++) bit_maps[m].reserve(4096);
        unordered_map<u64, MatchCands> match_map;
        match_map.reserve(2048);
        vector<float> x(n_experts);
        vector<float> byte_logit((size_t)N_BYTE_EXP * 8);
        int match_len_cur = 0;

        for (int t = 0; t < T; t++) {
            u8 y = s[t];
            // Compute local byte-context keys for this position (history only).
            u64 bkeys[N_BYTE_EXP];
            bool bvalid[N_BYTE_EXP];
            for (int m = 0; m < N_BYTE_EXP; m++) {
                int maxoff = 0;
                for (int j = 0; j < BYTE_LEN[m]; j++)
                    maxoff = max(maxoff, BYTE_OFF[m][j]);
                bvalid[m] = (t >= maxoff);
                u64 h = 0;
                if (bvalid[m]) {
                    for (int j = 0; j < BYTE_LEN[m]; j++) {
                        u8 c = s[t - BYTE_OFF[m][j]];
                        if (BYTE_LOWER[m]) c = lower_ascii(c);
                        h = h * 1000003ULL + (u64)c + 17ULL;
                    }
                    h = mix64(h ^ (u64)(m + 1) * 0x9e3779b97f4a7c15ULL);
                } else h = 0;
                bkeys[m] = h;
                if (bvalid[m]) {
                    auto it = byte_maps[m].find(h);
                    if (it != byte_maps[m].end())
                        byte_expert_logits(it->second, y, BYTE_BETA[m], &byte_logit[(size_t)m * 8]);
                    else
                        for (int b = 0; b < 8; b++) byte_logit[(size_t)m * 8 + b] = 0.0f;
                } else
                    for (int b = 0; b < 8; b++) byte_logit[(size_t)m * 8 + b] = 0.0f;
            }
            // Match model state from history only (pick longest of recent candidates).
            int match_pred = -1;
            match_len_cur = 0;
            if (t >= 4) {
                u64 h = 0;
                for (int j = 4; j >= 1; j--) h = h * 1315423911ULL + (u64)s[t - j] + 1ULL;
                auto it = match_map.find(h);
                if (it != match_map.end()) {
                    int best_p = -1, best_len = 0;
                    for (int ci = 0; ci < it->second.n; ci++) {
                        int p = it->second.p[ci];
                        if (p <= 0 || p >= t) continue;
                        int len = 4;
                        while (len < 128 && t - 1 - len >= 0 && p - 1 - len >= 0 &&
                               s[t - 1 - len] == s[p - 1 - len]) len++;
                        if (len > best_len) { best_len = len; best_p = p; }
                    }
                    if (best_p >= 0 && best_p < T) {
                        match_len_cur = best_len;
                        match_pred = (int)s[best_p];
                    }
                }
                MatchCands &mc = match_map[h];
                if (mc.n < MATCH_CANDS) mc.p[mc.n++] = t;
                else {
                    for (int ci = 1; ci < MATCH_CANDS; ci++) mc.p[ci - 1] = mc.p[ci];
                    mc.p[MATCH_CANDS - 1] = t;
                }
            }
            int pfx = 0;
            for (int b = 0; b < 8; b++) {
                int ybit = (y >> (7 - b)) & 1;
                // base experts
                int e = 0;
                for (int c = 0; c < n_base; c++, e++) {
                    float v = 0.0f;
                    if (brow && (!base_mask || base_mask[c])) {
                        v = brow[((size_t)t * n_base + c) * 8 + b];
                        if (!isfinite(v)) v = 0.0f;
                        if (v < -30.0f) v = -30.0f; if (v > 30.0f) v = 30.0f;
                    }
                    x[e] = v;
                }
                // original 6 local byte-context experts
                for (int m = 0; m < 6; m++) x[e++] = byte_logit[(size_t)m * 8 + b];
                // local bit-context experts (orders 0..3)
                for (int om = 0; om < N_BIT_EXP; om++, e++)
                    x[e] = bit_ctx_logit(bit_maps[om], om, BIT_ORDERS[om],
                                         b, pfx, s, t);
                // match expert
                if (match_pred >= 0) {
                    int pred = match_pred;
                    bool pref_ok = true;
                    for (int pb = 0; pb < b; pb++) {
                        int want = (pred >> (7 - pb)) & 1;
                        int got = (y >> (7 - pb)) & 1;
                        if (want != got) { pref_ok = false; break; }
                    }
                    if (pref_ok) {
                        double strength = min(6.0, 1.25 + 0.45 * (double)match_len_cur);
                        int pbit = (pred >> (7 - b)) & 1;
                        x[e++] = (float)(pbit ? strength : -strength);
                    } else x[e++] = 0.0f;
                } else x[e++] = 0.0f;
                // bias (kept at its historical index)
                x[e++] = 1.0f;
                // additional contiguous byte-context experts: order 1, order 2
                for (int m = 6; m < N_BYTE_EXP; m++)
                    x[e++] = byte_logit[(size_t)m * 8 + b];
                // prediction and causal update for every mode
                for (int mi = 0; mi < n_modes; mi++) {
                    int kind = mode_bucket_kind[mi];
                    if (kind >= 100) {
                        int ee = kind - 100;
                        if (ee < 0) ee = 0; if (ee >= n_experts) ee = n_experts - 1;
                        out_bits[(((size_t)mi * N + row) * T + t) * 8 + b] = x[ee];
                        continue;
                    }
                    int B = WB[mi];
                    int bk = 0;
                    if (kind == 1) {
                        int cls = (t > 0) ? byte_class(s[t - 1]) : 0;
                        bk = cls % B;
                    } else if (kind == 2) {
                        int cls = 0;
                        if (match_len_cur >= 4) cls = (match_len_cur < 7) ? 1 : ((match_len_cur < 13) ? 2 : 3);
                        bk = cls % B;
                    } else if (kind == 3) {
                        bk = ((t > 0) ? (byte_class(s[t - 1]) & 1) : 0) % B;
                    } else if (kind == 4) {
                        bk = ((t > 0) ? ((int)s[t - 1] & (B - 1)) : 0) % B;
                    } else if (kind == 5) {
                        int cls = (t > 0) ? byte_class(s[t - 1]) : 0;
                        int mt = (match_len_cur >= 4) ? 1 : 0;
                        bk = (cls + mt * 5) % B;
                    } else if (kind == 6) {
                        bk = ((t > 0) ? (((int)s[t - 1] >> 4) & 15) : 0) % B;
                    } else if (kind == 7) {
                        int cls = (t > 0) ? (byte_class(s[t - 1]) & 1) : 0;
                        int mt = (match_len_cur >= 4) ? 1 : 0;
                        bk = (cls + mt * 2) % B;
                    } else if (kind == 8) {
                        bk = pfx % B;
                    }
                    size_t base_idx = ((size_t)b * B + bk) * n_experts;
                    double* w = &W[mi][base_idx];
                    double* g2 = &G2[mi][base_idx];
                    double z = 0.0;
                    for (int ee = 0; ee < n_experts; ee++) z += w[ee] * (double)x[ee];
                    if (z > 15.0) z = 15.0; if (z < -15.0) z = -15.0;
                    out_bits[(((size_t)mi * N + row) * T + t) * 8 + b] = (float)z;
                    double p = 1.0 / (1.0 + exp(-z));
                    double err = (double)ybit - p;
                    double lr = mode_lr[mi];
                    for (int ee = 0; ee < n_experts; ee++) {
                        double xe = (double)x[ee];
                        g2[ee] += xe * xe;
                        double upd = lr * err * xe / sqrt(g2[ee] + eps);
                        double nw = w[ee] + upd;
                        if (nw > 12.0) nw = 12.0; if (nw < -12.0) nw = -12.0;
                        w[ee] = nw;
                    }
                }
                // Update bit-level context maps after predicting this bit.
                for (int om = 0; om < N_BIT_EXP; om++) {
                    int ord = BIT_ORDERS[om];
                    if (t < ord) continue;
                    u64 h = bit_ctx_key(om, ord, b, pfx, s, t);
                    auto &ab = bit_maps[om][h];
                    if (ybit) { if (ab.second < 1000000000u) ab.second++; }
                    else { if (ab.first < 1000000000u) ab.first++; }
                }
                pfx = (pfx << 1) | ybit;
            }
            // Update local byte context counts after observing full byte.
            for (int m = 0; m < N_BYTE_EXP; m++)
                if (bvalid[m]) byte_maps[m][bkeys[m]].add(y);
            if (out_meta) out_meta[(size_t)row * T + t] = match_len_cur;
        }
    }
    return 0;
}
'''

_ONLINE_MIXER_LIB = None


def _get_online_mixer_lib():
    global _ONLINE_MIXER_LIB
    if _ONLINE_MIXER_LIB is not None:
        return _ONLINE_MIXER_LIB
    tmp = Path(tempfile.mkdtemp(prefix="sscf_online_mix_"))
    src = tmp / "om.cpp"; so = tmp / "om.so"
    src.write_text(_ONLINE_MIXER_CXX)
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-fopenmp",
                    "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    lib.sscf_online_mixer_scan.restype = ctypes.c_int
    lib.sscf_online_mixer_scan.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    _ONLINE_MIXER_LIB = lib
    return lib


def scan_online_mixer(segments: np.ndarray, base_logits: np.ndarray,
                      mode_configs: Sequence[dict],
                      base_mask: Optional[Sequence[int]] = None,
                      init_weights: Optional[np.ndarray] = None,
                      uniform_base_init: bool = False):
    """Return (bits [M,N,T,8] float32, meta [N,T] int32 match lengths).

    For n_base=20 expert indices are 0..19 base, 20..25 original byte experts,
    26..29 bit experts, 30 match, 31 bias, 32 contiguous order-1, 33 order-2
    (new experts start at n_base+12).  Raw expert indices used by old configs
    therefore stay stable.  With ``uniform_base_init=True`` and no explicit
    ``init_weights``, all base channels start with equal weight 1/n_base,
    avoiding the cold-start 0-logit penalty.
    """
    segs = np.asarray(segments, dtype=np.uint8)
    if segs.ndim == 1:
        segs = segs[None, :]
    segs = np.ascontiguousarray(segs)
    N, T = segs.shape
    bl = np.ascontiguousarray(base_logits, dtype=np.float32)
    if bl.ndim != 4 or bl.shape[0] != N or bl.shape[1] != T or bl.shape[3] != 8:
        raise ValueError(f"base_logits must be [N,T,C,8], got {bl.shape}")
    n_base = int(bl.shape[2])
    if base_mask is None:
        bm = np.ones((n_base,), dtype=np.int32)
    else:
        bm = np.ascontiguousarray(np.asarray(base_mask, dtype=np.int32))
        if len(bm) != n_base:
            raise ValueError("base_mask length mismatch")
    n_modes = len(mode_configs)
    buckets = np.ascontiguousarray(np.array([int(c.get("buckets", 1)) for c in mode_configs], dtype=np.int32))
    kinds_list = []
    lrs_list = []
    for c in mode_configs:
        if "raw_expert" in c:
            kinds_list.append(100 + int(c["raw_expert"]))
            lrs_list.append(0.0)
        else:
            kinds_list.append(int(c.get("bucket_kind", 0)))
            lrs_list.append(float(c.get("lr", 0.08)))
    kinds = np.ascontiguousarray(np.array(kinds_list, dtype=np.int32))
    lrs = np.ascontiguousarray(np.array(lrs_list, dtype=np.float64))
    init = None
    n_experts = n_base + 14
    if init_weights is not None:
        iw = np.asarray(init_weights, dtype=np.float32)
        if iw.ndim == 1:
            iw = np.tile(iw[None, :], (8, 1))
        if iw.shape != (8, n_experts):
            raise ValueError(f"init_weights must be [8,{n_experts}] or [{n_experts}]")
        init = np.ascontiguousarray(iw, dtype=np.float32)
    elif uniform_base_init:
        iw = np.zeros((8, n_experts), dtype=np.float32)
        if n_base > 0:
            iw[:, :n_base] = 1.0 / float(n_base)
        init = np.ascontiguousarray(iw, dtype=np.float32)
    out = np.zeros((n_modes, N, T, 8), dtype=np.float32)
    meta = np.zeros((N, T), dtype=np.int32)
    rc = _get_online_mixer_lib().sscf_online_mixer_scan(
        int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
        int(n_base), ctypes.c_void_p(bl.ctypes.data),
        ctypes.c_void_p(bm.ctypes.data) if bm is not None else None,
        int(n_modes), ctypes.c_void_p(buckets.ctypes.data),
        ctypes.c_void_p(kinds.ctypes.data), ctypes.c_void_p(lrs.ctypes.data),
        ctypes.c_void_p(init.ctypes.data) if init is not None else None,
        ctypes.c_void_p(out.ctypes.data), ctypes.c_void_p(meta.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"online mixer scan failed rc={rc}")
    return out, meta


# ---------------------------------------------------------------------------
# Rich causal retrieval expert stack (PPM backoff + long/multi matches +
# extended byte/bit context maps + richer online logistic experts)
# ---------------------------------------------------------------------------
_RICH_RETRIEVAL_CXX = r'''
#include <vector>
#include <unordered_map>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <omp.h>
using namespace std;
using u8 = uint8_t; using u32 = uint32_t; using u64 = uint64_t;

static inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline u8 lower_ascii(u8 c) { return (c >= 'A' && c <= 'Z') ? (u8)(c + 32) : c; }
static inline int byte_class(u8 c) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') return 0;
    if (c >= 'a' && c <= 'z') return 1;
    if (c >= 'A' && c <= 'Z') return 2;
    if (c >= '0' && c <= '9') return 3;
    return 4;
}
struct SmallCounts {
    vector<pair<u8, u32>> v;
    void add(u8 c) {
        for (auto &p : v) if (p.first == c) { if (p.second < 1000000000u) p.second++; return; }
        if (v.size() < 256) v.push_back({c, 1});
    }
};
static inline void byte_expert_logits(const SmallCounts& sc, u8 y, double beta,
                                      float* out8) {
    for (int b = 0; b < 8; b++) {
        int width = 1 << (8 - b);
        int pfx = (b == 0) ? 0 : ((int)y >> (8 - b));
        int lo = pfx * width, mid = lo + (width >> 1), hi = lo + width;
        double m0 = 0.0, m1 = 0.0;
        for (const auto& p : sc.v) {
            int v = (int)p.first;
            if (v >= lo && v < hi) {
                if (v < mid) m0 += (double)p.second; else m1 += (double)p.second;
            }
        }
        double tot = m0 + m1;
        double logit = 0.0;
        if (tot > 0.0) {
            double p1 = (m1 + beta) / (tot + 2.0 * beta);
            if (p1 < 1e-6) p1 = 1e-6; if (p1 > 1.0 - 1e-6) p1 = 1.0 - 1e-6;
            logit = log(p1 / (1.0 - p1));
            if (logit < -6.0) logit = -6.0; if (logit > 6.0) logit = 6.0;
        }
        out8[b] = (float)logit;
    }
}

static const int N_BYTE_R = 16;
static const int BR_OFF[16][12] = {
    {1,0,0,0,0,0,0,0,0,0,0,0},
    {1,2,0,0,0,0,0,0,0,0,0,0},
    {1,2,3,0,0,0,0,0,0,0,0,0},
    {1,3,5,0,0,0,0,0,0,0,0,0},
    {1,2,4,8,0,0,0,0,0,0,0,0},
    {1,2,3,4,0,0,0,0,0,0,0,0},
    {1,0,0,0,0,0,0,0,0,0,0,0},
    {1,2,3,4,5,6,0,0,0,0,0,0},
    {1,2,3,4,5,6,7,8,0,0,0,0},
    {1,2,4,6,8,12,0,0,0,0,0,0},
    {2,3,4,0,0,0,0,0,0,0,0,0},
    {1,2,3,4,5,0,0,0,0,0,0,0},
    {1,2,3,4,5,6,7,8,10,12,0,0},
    {1,2,0,0,0,0,0,0,0,0,0,0},
    {1,2,3,0,0,0,0,0,0,0,0,0},
    {1,2,3,4,5,6,7,8,9,10,11,12}
};
static const int BR_LEN[16] = {1,2,3,3,4,4,1,6,8,6,3,5,10,2,3,12};
static const int BR_LOWER[16] = {1,1,1,1,1,1,0,1,1,1,1,1,1,0,0,1};
static const double BR_BETA[16] = {
    0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5
};
static const int BR_MAXOFF[16] = {1,2,3,5,8,4,1,6,8,12,4,5,12,2,3,12};

static const int N_BIT_R = 9;
static const int BIT_ORD_R[9] = {0,1,2,3,4,5,6,8,12};
static inline u64 rich_bit_key(int om, int ord, int b, int pfx,
                               const u8* s, int t) {
    u64 h = (u64)(((b & 7) << 8) | (pfx & 255));
    for (int j = 1; j <= ord; j++)
        h = h * 1000003ULL + (u64)s[t - j] + 1ULL;
    return mix64(h ^ ((u64)(om + 1) << 56));
}
static inline float rich_bit_logit(
    const unordered_map<u64, pair<u32, u32>>& bm, int om, int ord,
    int b, int pfx, const u8* s, int t) {
    if (t < ord) return 0.0f;
    u64 h = rich_bit_key(om, ord, b, pfx, s, t);
    auto it = bm.find(h);
    if (it == bm.end()) return 0.0f;
    double n0 = (double)it->second.first, n1 = (double)it->second.second;
    double p1 = (n1 + 0.5) / (n0 + n1 + 1.0);
    double lg = log(p1 / (1.0 - p1));
    if (lg < -5.0) lg = -5.0; if (lg > 5.0) lg = 5.0;
    return (float)lg;
}
static inline u64 rich_byte_key(int m, const u8* s, int t) {
    u64 h = (u64)(m + 1) * 0x9e3779b97f4a7c15ULL + 17ULL;
    int len = BR_LEN[m];
    for (int j = 0; j < len; j++) {
        u8 c = s[t - BR_OFF[m][j]];
        if (BR_LOWER[m]) c = lower_ascii(c);
        h = h * 1000003ULL + (u64)c + 17ULL + (u64)j * 131ULL;
    }
    return mix64(h ^ ((u64)(m + 1) << 52));
}
static inline u64 rich_ppm_key(int ord, const u8* s, int t) {
    u64 h = 1000003ULL + (u64)ord * 9176ULL;
    for (int j = 1; j <= ord; j++)
        h = h * 1000003ULL + (u64)s[t - j] + 1ULL;
    return mix64(h ^ ((u64)ord << 56));
}
struct MatchList { int p[16]; int n = 0; };
static inline void add_match(MatchList &ml, int pos, int cap) {
    if (ml.n < cap) ml.p[ml.n++] = pos;
    else {
        for (int i = 1; i < ml.n; i++) ml.p[i - 1] = ml.p[i];
        ml.p[ml.n - 1] = pos;
    }
}
struct MatchCand { int pred; int len; double w; };

extern "C" int sscf_rich_retrieval_scan(
    int N, int T, const unsigned char* queries,
    int R_base, const float* base_logits, const int* base_mask,
    int n_modes, const int* mode_buckets, const int* mode_kind,
    const double* mode_lr, const float* init_w,
    float* out_bits) {
    if (N <= 0 || T <= 1 || R_base <= 0 || n_modes <= 0) return 1;
    const int E_BYTE = R_base;
    const int E_BIT = E_BYTE + N_BYTE_R;
    const int E_PPM = E_BIT + N_BIT_R;
    const int E_MATCH = E_PPM + 1;
    const int E_MATCH_PROB = E_PPM + 2;
    const int E_BIAS = E_PPM + 3;
    const int n_experts = E_PPM + 4;
    const double eps = 1e-5;
    int active_base = 0;
    for (int c = 0; c < R_base; c++) if (!base_mask || base_mask[c]) active_base++;
    if (active_base <= 0) active_base = 1;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int row = 0; row < N; row++) {
        const u8* s = queries + (size_t)row * T;
        const float* brow = base_logits
            ? base_logits + (size_t)row * T * R_base * 8 : nullptr;
        vector<unordered_map<u64, SmallCounts>> byte_maps(N_BYTE_R);
        for (int m = 0; m < N_BYTE_R; m++) byte_maps[m].reserve(768);
        vector<unordered_map<u64, SmallCounts>> ppm_maps(9);
        for (int o = 1; o <= 8; o++) ppm_maps[o].reserve(1024);
        vector<unordered_map<u64, pair<u32, u32>>> bit_maps(N_BIT_R);
        for (int m = 0; m < N_BIT_R; m++) bit_maps[m].reserve(2048);
        unordered_map<u64, MatchList> match4_map, match8_map;
        match4_map.reserve(1024); match8_map.reserve(1024);

        vector<int> WB(n_modes, 0);
        vector<vector<double>> W(n_modes), G2(n_modes);
        for (int mi = 0; mi < n_modes; mi++) {
            if (mode_kind[mi] >= 100) continue;
            int B = max(1, min(32, mode_buckets[mi]));
            WB[mi] = B;
            size_t sz = (size_t)8 * B * n_experts;
            W[mi].assign(sz, 0.0);
            G2[mi].assign(sz, 1e-6);
            float *iw = init_w ? nullptr : nullptr;
            if (init_w) {
                for (int b = 0; b < 8; b++)
                    for (int bk = 0; bk < B; bk++)
                        for (int e = 0; e < n_experts; e++)
                            W[mi][((size_t)b * B + bk) * n_experts + e] =
                                (double)init_w[(size_t)b * n_experts + e];
            } else {
                for (int b = 0; b < 8; b++)
                    for (int bk = 0; bk < B; bk++)
                        for (int c = 0; c < R_base; c++)
                            if (!base_mask || base_mask[c])
                                W[mi][((size_t)b * B + bk) * n_experts + c] =
                                    1.0 / (double)active_base;
            }
        }
        vector<float> x(n_experts);
        vector<float> byte_logit((size_t)N_BYTE_R * 8);
        int match_len_cur = 0;

        for (int t = 0; t < T; t++) {
            u8 y = s[t];
            // Build history byte context keys for this position.
            u64 bkeys[N_BYTE_R];
            bool bvalid[N_BYTE_R];
            for (int m = 0; m < N_BYTE_R; m++) {
                bvalid[m] = (t >= BR_MAXOFF[m]);
                bkeys[m] = bvalid[m] ? rich_byte_key(m, s, t) : 0ULL;
                if (bvalid[m]) {
                    auto it = byte_maps[m].find(bkeys[m]);
                    if (it != byte_maps[m].end())
                        byte_expert_logits(it->second, y, BR_BETA[m],
                                           &byte_logit[(size_t)m * 8]);
                    else
                        for (int b = 0; b < 8; b++)
                            byte_logit[(size_t)m * 8 + b] = 0.0f;
                } else
                    for (int b = 0; b < 8; b++)
                        byte_logit[(size_t)m * 8 + b] = 0.0f;
            }
            // PPM history map pointers (orders 1..8).
            const SmallCounts* ppm_ptr[9] = {nullptr};
            for (int o = 1; o <= 8; o++) {
                if (t < o) continue;
                u64 k = rich_ppm_key(o, s, t);
                auto it = ppm_maps[o].find(k);
                if (it != ppm_maps[o].end()) ppm_ptr[o] = &it->second;
            }
            // Match candidates from hash-4 and hash-8 history maps.
            MatchCand cands[32];
            int nc = 0;
            int best_len = 0, best_pred = -1;
            double best_w = 0.0;
            auto collect_match = [&](unordered_map<u64, MatchList>& mp,
                                     u64 key, int base_len, int max_len) {
                auto it = mp.find(key);
                if (it == mp.end()) return;
                for (int ci = 0; ci < it->second.n; ci++) {
                    int p = it->second.p[ci];
                    if (p <= 0 || p >= t) continue;
                    int len = base_len;
                    while (len < max_len && t - 1 - len >= 0 &&
                           p - 1 - len >= 0 &&
                           s[t - 1 - len] == s[p - 1 - len]) len++;
                    if (len < base_len) continue;
                    int pred = (int)s[p];
                    double w = exp(0.16 * (double)min(len, 80));
                    bool dup = false;
                    for (int q = 0; q < nc; q++)
                        if (cands[q].pred == pred) { dup = true;
                            if (w > cands[q].w) cands[q].w = w;
                            if (len > cands[q].len) cands[q].len = len;
                            break; }
                    if (!dup && nc < 32) cands[nc++] = {pred, len, w};
                    if (len > best_len || (len == best_len && w > best_w)) {
                        best_len = len; best_pred = pred; best_w = w;
                    }
                }
            };
            u64 h4 = 0ULL, h8 = 0ULL;
            if (t >= 4) {
                for (int j = 4; j >= 1; j--)
                    h4 = h4 * 1315423911ULL + (u64)s[t - j] + 1ULL;
                h4 = mix64(h4 ^ 0x9e3779b97f4a7c15ULL);
                collect_match(match4_map, h4, 4, 256);
            }
            if (t >= 8) {
                for (int j = 8; j >= 1; j--)
                    h8 = h8 * 1315423911ULL + (u64)s[t - j] + 1ULL;
                h8 = mix64(h8 ^ 0xd6e8feb86659fd93ULL);
                collect_match(match8_map, h8, 8, 256);
            }
            match_len_cur = best_len;
            int pfx = 0;
            for (int b = 0; b < 8; b++) {
                int ybit = (y >> (7 - b)) & 1;
                int e = 0;
                for (int c = 0; c < R_base; c++, e++) {
                    float v = 0.0f;
                    if (brow && (!base_mask || base_mask[c])) {
                        v = brow[((size_t)t * R_base + c) * 8 + b];
                        if (!isfinite(v)) v = 0.0f;
                        if (v < -30.0f) v = -30.0f;
                        if (v > 30.0f) v = 30.0f;
                    }
                    x[e] = v;
                }
                for (int m = 0; m < N_BYTE_R; m++, e++)
                    x[e] = byte_logit[(size_t)m * 8 + b];
                for (int om = 0; om < N_BIT_R; om++, e++)
                    x[e] = rich_bit_logit(bit_maps[om], om, BIT_ORD_R[om],
                                          b, pfx, s, t);
                // Hierarchical PPM-bit interpolated expert.
                double ppm_p = 0.5;
                int width = 1 << (8 - b);
                int lo = pfx * width, mid = lo + (width >> 1), hi = lo + width;
                for (int o = 1; o <= 8; o++) {
                    if (!ppm_ptr[o]) continue;
                    double m0 = 0.0, m1 = 0.0;
                    for (const auto& pr : ppm_ptr[o]->v) {
                        int v = (int)pr.first;
                        if (v >= lo && v < hi) {
                            if (v < mid) m0 += (double)pr.second;
                            else m1 += (double)pr.second;
                        }
                    }
                    double alpha = 1.5;
                    ppm_p = (m1 + alpha * ppm_p) / (m0 + m1 + alpha);
                }
                if (ppm_p < 1e-5) ppm_p = 1e-5;
                if (ppm_p > 1.0 - 1e-5) ppm_p = 1.0 - 1e-5;
                double ppm_lg = log(ppm_p / (1.0 - ppm_p));
                if (ppm_lg < -6.0) ppm_lg = -6.0;
                if (ppm_lg > 6.0) ppm_lg = 6.0;
                x[e++] = (float)ppm_lg;
                // Single best match expert.
                float ms = 0.0f;
                if (best_pred >= 0) {
                    bool ok = true;
                    for (int pb = 0; pb < b; pb++) {
                        int want = (best_pred >> (7 - pb)) & 1;
                        int got = (y >> (7 - pb)) & 1;
                        if (want != got) { ok = false; break; }
                    }
                    if (ok) {
                        double strength = min(8.0, 1.0 + 0.42 * (double)best_len);
                        int pbit = (best_pred >> (7 - b)) & 1;
                        ms = (float)(pbit ? strength : -strength);
                    }
                }
                x[e++] = ms;
                // Multi-candidate weighted match expert.
                double mw0 = 0.0, mw1 = 0.0;
                for (int q = 0; q < nc; q++) {
                    bool ok = true;
                    for (int pb = 0; pb < b; pb++) {
                        int want = (cands[q].pred >> (7 - pb)) & 1;
                        int got = (y >> (7 - pb)) & 1;
                        if (want != got) { ok = false; break; }
                    }
                    if (!ok) continue;
                    int pbit = (cands[q].pred >> (7 - b)) & 1;
                    if (pbit) mw1 += cands[q].w; else mw0 += cands[q].w;
                }
                double mp_lg = 0.0;
                if (mw0 + mw1 > 0.0) {
                    double p1 = (mw1 + 0.5) / (mw0 + mw1 + 1.0);
                    if (p1 < 1e-5) p1 = 1e-5;
                    if (p1 > 1.0 - 1e-5) p1 = 1.0 - 1e-5;
                    mp_lg = log(p1 / (1.0 - p1));
                    if (mp_lg < -6.0) mp_lg = -6.0;
                    if (mp_lg > 6.0) mp_lg = 6.0;
                }
                x[e++] = (float)mp_lg;
                x[e++] = 1.0f;
                // Every mode predicts from x, then updates causally.
                for (int mi = 0; mi < n_modes; mi++) {
                    int kind = mode_kind[mi];
                    if (kind >= 100) {
                        int ee = kind - 100;
                        if (ee < 0) ee = 0;
                        if (ee >= n_experts) ee = n_experts - 1;
                        out_bits[(((size_t)mi * N + row) * T + t) * 8 + b] = x[ee];
                        continue;
                    }
                    int B = WB[mi];
                    int bk = 0;
                    int cls = (t > 0) ? byte_class(s[t - 1]) : 0;
                    if (kind == 1) {
                        bk = cls % B;
                    } else if (kind == 2) {
                        int mc = 0;
                        if (match_len_cur >= 4)
                            mc = (match_len_cur < 7) ? 1 :
                                 ((match_len_cur < 13) ? 2 : 3);
                        bk = mc % B;
                    } else if (kind == 5) {
                        int mt = (match_len_cur >= 4) ? 1 : 0;
                        bk = (cls + mt * 5) % B;
                    } else if (kind == 8) {
                        bk = pfx % B;
                    } else if (kind == 9) {
                        bk = (cls + (pfx & 7) * 5) % B;
                    } else {
                        bk = 0;
                    }
                    size_t si = ((size_t)b * B + bk) * n_experts;
                    double* w = &W[mi][si];
                    double* g2 = &G2[mi][si];
                    double z = 0.0;
                    for (int ee = 0; ee < n_experts; ee++) z += w[ee] * (double)x[ee];
                    if (z > 15.0) z = 15.0;
                    if (z < -15.0) z = -15.0;
                    out_bits[(((size_t)mi * N + row) * T + t) * 8 + b] = (float)z;
                    double p = 1.0 / (1.0 + exp(-z));
                    double err = (double)ybit - p;
                    double lr = mode_lr[mi];
                    for (int ee = 0; ee < n_experts; ee++) {
                        double xe = (double)x[ee];
                        g2[ee] += xe * xe;
                        double nw = w[ee] + lr * err * xe / sqrt(g2[ee] + eps);
                        if (nw > 12.0) nw = 12.0;
                        if (nw < -12.0) nw = -12.0;
                        w[ee] = nw;
                    }
                }
                // Update bit-context maps after observing this bit.
                for (int om = 0; om < N_BIT_R; om++) {
                    int ord = BIT_ORD_R[om];
                    if (t < ord) continue;
                    u64 k = rich_bit_key(om, ord, b, pfx, s, t);
                    auto &ab = bit_maps[om][k];
                    if (ybit) { if (ab.second < 1000000000u) ab.second++; }
                    else { if (ab.first < 1000000000u) ab.first++; }
                }
                pfx = (pfx << 1) | ybit;
            }
            // Update byte/PPM/match maps after observing the full byte.
            for (int m = 0; m < N_BYTE_R; m++)
                if (bvalid[m]) byte_maps[m][bkeys[m]].add(y);
            for (int o = 1; o <= 8; o++)
                if (t >= o) ppm_maps[o][rich_ppm_key(o, s, t)].add(y);
            if (t >= 4) add_match(match4_map[h4], t, 16);
            if (t >= 8) add_match(match8_map[h8], t, 16);
        }
    }
    return 0;
}
'''

_RICH_RETRIEVAL_LIB = None


def _get_rich_retrieval_lib():
    global _RICH_RETRIEVAL_LIB
    if _RICH_RETRIEVAL_LIB is not None:
        return _RICH_RETRIEVAL_LIB
    tmp = Path(tempfile.mkdtemp(prefix="sscf_rich_retrieval_"))
    src = tmp / "rr.cpp"; so = tmp / "rr.so"
    src.write_text(_RICH_RETRIEVAL_CXX)
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-fopenmp",
                    "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    lib.sscf_rich_retrieval_scan.restype = ctypes.c_int
    lib.sscf_rich_retrieval_scan.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    _RICH_RETRIEVAL_LIB = lib
    return lib


# Expert indices in the rich stack relative to R_base:
#   base experts: 0 .. R_base-1
#   extended byte contexts: R_base + 0..15
#   bit contexts: R_base + 16..24
#   PPM backoff: R_base + 25
#   single match: R_base + 26
#   weighted match: R_base + 27
#   bias: R_base + 28
RICH_N_EXTRA = 16
RICH_NAMES = [
    "rich_ppm_backoff",
    "rich_match_single",
    "rich_match_weighted",
    "rich_byte_order8",
    "rich_byte_order12",
    "rich_byte_raw3",
    "rich_mix_k1b5_lr03",
    "rich_mix_k1b5_lr05",
    "rich_mix_k1b8_lr04",
    "rich_mix_k2b4_lr05",
    "rich_mix_k5b8_lr05",
    "rich_mix_k8b8_lr04",
    "rich_mix_k9b8_lr04",
    "rich_mix_k1b10_lr04",
    "rich_mix_k5b12_lr03",
    "rich_mix_k2b8_lr07",
]


def _rich_configs_for_base(r_base: int = 40):
    off = int(r_base)
    return [
        dict(raw_expert=off + 25),                 # PPM backoff
        dict(raw_expert=off + 26),                 # single match
        dict(raw_expert=off + 27),                 # weighted match
        dict(raw_expert=off + 8),                  # byte order8
        dict(raw_expert=off + 12),                 # byte order12
        dict(raw_expert=off + 14),                 # raw byte order3
        dict(buckets=5, bucket_kind=1, lr=0.03),
        dict(buckets=5, bucket_kind=1, lr=0.05),
        dict(buckets=8, bucket_kind=1, lr=0.04),
        dict(buckets=4, bucket_kind=2, lr=0.05),
        dict(buckets=8, bucket_kind=5, lr=0.05),
        dict(buckets=8, bucket_kind=8, lr=0.04),
        dict(buckets=8, bucket_kind=9, lr=0.04),
        dict(buckets=10, bucket_kind=1, lr=0.04),
        dict(buckets=12, bucket_kind=5, lr=0.03),
        dict(buckets=8, bucket_kind=2, lr=0.07),
    ]


def scan_rich_retrieval_extra(segments: np.ndarray, base_logits: np.ndarray,
                              base_mask: Optional[Sequence[int]] = None):
    """Return extra causal features [N,T,RICH_N_EXTRA,8] from bytes + base40."""
    segs = np.asarray(segments, dtype=np.uint8)
    if segs.ndim == 1:
        segs = segs[None, :]
    segs = np.ascontiguousarray(segs)
    N, T = segs.shape
    bl = np.ascontiguousarray(base_logits, dtype=np.float32)
    if bl.ndim != 4 or bl.shape[0] != N or bl.shape[1] != T or bl.shape[3] != 8:
        raise ValueError(f"base_logits must be [N,T,R,8], got {bl.shape}")
    R_base = int(bl.shape[2])
    if base_mask is None:
        bm = np.ones((R_base,), dtype=np.int32)
    else:
        bm = np.ascontiguousarray(np.asarray(base_mask, dtype=np.int32))
        if len(bm) != R_base:
            raise ValueError("base_mask length mismatch")
    configs = _rich_configs_for_base(R_base)
    if len(configs) != RICH_N_EXTRA:
        raise RuntimeError("rich config count mismatch")
    buckets = np.ascontiguousarray(
        np.array([int(c.get("buckets", 1)) for c in configs], dtype=np.int32))
    kinds = np.ascontiguousarray(
        np.array([(100 + int(c["raw_expert"])) if "raw_expert" in c
                  else int(c.get("bucket_kind", 0)) for c in configs],
                 dtype=np.int32))
    lrs = np.ascontiguousarray(
        np.array([0.0 if "raw_expert" in c else float(c.get("lr", 0.05))
                  for c in configs], dtype=np.float64))
    n_experts = R_base + 29
    iw = np.zeros((8, n_experts), dtype=np.float32)
    active = int((bm > 0).sum())
    if active <= 0:
        active = 1
    for c in range(R_base):
        if bm[c]:
            iw[:, c] = 1.0 / float(active)
    init = np.ascontiguousarray(iw)
    out = np.zeros((RICH_N_EXTRA, N, T, 8), dtype=np.float32)
    rc = _get_rich_retrieval_lib().sscf_rich_retrieval_scan(
        int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
        int(R_base), ctypes.c_void_p(bl.ctypes.data),
        ctypes.c_void_p(bm.ctypes.data),
        int(RICH_N_EXTRA), ctypes.c_void_p(buckets.ctypes.data),
        ctypes.c_void_p(kinds.ctypes.data), ctypes.c_void_p(lrs.ctypes.data),
        ctypes.c_void_p(init.ctypes.data), ctypes.c_void_p(out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"rich retrieval scan failed rc={rc}")
    return np.ascontiguousarray(out.transpose(1, 2, 0, 3), dtype=np.float32)


# ---------------------------------------------------------------------------
# Frontier causal online meta-mixer + SSE/APM over causal expert channels
# ---------------------------------------------------------------------------

# Implement the real causal scan (the block above is kept minimal/placeholder
# only for ABI shape; real definition below replaces it at compile time).
_META_MIXER_CXX = r'''
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <omp.h>
using namespace std;
using u8 = uint8_t;

static inline int mm_byte_class(u8 c) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') return 0;
    if (c >= 'a' && c <= 'z') return 1;
    if (c >= 'A' && c <= 'Z') return 2;
    if (c >= '0' && c <= '9') return 3;
    return 4;
}
static inline double mm_clamp(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

extern "C" int sscf_meta_mixer_scan(
    int N, int T, const unsigned char* queries,
    int E, const float* feats, const int* expert_mask,
    double lr1, double lr2, double lr_apm, float* out) {
    if (N <= 0 || T <= 1 || E <= 0) return 1;
    const int NM = 4;
    static const int BK[4] = {5, 8, 16, 1};
    const int B2 = 8;
    const int APM_BINS = 33;
    const double eps = 1e-5;
    int active = 0;
    for (int e = 0; e < E; e++)
        if (!expert_mask || expert_mask[e]) active++;
    if (active <= 0) active = 1;

    #pragma omp parallel for schedule(dynamic, 1)
    for (int row = 0; row < N; row++) {
        const u8* srow = queries + (size_t)row * T;
        const float* frow = feats + (size_t)row * T * E * 8;
        vector<vector<double>> W(NM), G2(NM);
        for (int k = 0; k < NM; k++) {
            size_t sz = (size_t)8 * BK[k] * (E + 1);
            W[k].assign(sz, 0.0);
            G2[k].assign(sz, 1e-6);
            for (int b = 0; b < 8; b++)
                for (int bk = 0; bk < BK[k]; bk++)
                    for (int e = 0; e < E; e++)
                        if (!expert_mask || expert_mask[e])
                            W[k][((size_t)b * BK[k] + bk) * (E + 1) + e] =
                                1.0 / (double)active;
        }
        vector<double> W2((size_t)8 * B2 * (NM + 1), 0.0);
        vector<double> G22((size_t)8 * B2 * (NM + 1), 1e-6);
        for (int b = 0; b < 8; b++)
            for (int bk = 0; bk < B2; bk++)
                for (int k = 0; k < NM; k++)
                    W2[((size_t)b * B2 + bk) * (NM + 1) + k] = 1.0 / (double)NM;
        vector<double> P((size_t)8 * 5 * APM_BINS, 0.5);
        for (int c = 0; c < 8 * 5; c++)
            for (int i = 0; i < APM_BINS; i++) {
                double z = -8.0 + 16.0 * (double)i / (double)(APM_BINS - 1);
                P[(size_t)c * APM_BINS + i] = 1.0 / (1.0 + exp(-z));
            }
        vector<float> x(E + 1);
        int prev_byte = 0;
        for (int t = 0; t < T; t++) {
            const float* ft = frow + (size_t)t * E * 8;
            int prev_cls = mm_byte_class((u8)prev_byte);
            int pfx = 0;
            for (int b = 0; b < 8; b++) {
                for (int e = 0; e < E; e++) {
                    double v = 0.0;
                    if (!expert_mask || expert_mask[e]) {
                        v = (double)ft[(size_t)e * 8 + b];
                        if (!isfinite(v)) v = 0.0;
                        v = mm_clamp(v, -30.0, 30.0);
                    }
                    x[e] = (float)v;
                }
                x[E] = 1.0f;
                int bk[4];
                bk[0] = prev_cls % BK[0];
                bk[1] = (pfx & 7) % BK[1];
                bk[2] = (prev_byte & 15) % BK[2];
                bk[3] = 0;
                double z[4];
                for (int k = 0; k < NM; k++) {
                    size_t si = ((size_t)b * BK[k] + bk[k]) * (E + 1);
                    double* w = &W[k][si];
                    double zz = 0.0;
                    for (int ee = 0; ee <= E; ee++) zz += w[ee] * (double)x[ee];
                    z[k] = mm_clamp(zz, -15.0, 15.0);
                }
                int sec_bk = (prev_cls + (pfx & 1) * 5) % B2;
                double sint[5] = {z[0], z[1], z[2], z[3], 1.0};
                size_t si2 = ((size_t)b * B2 + sec_bk) * (NM + 1);
                double zmix = 0.0;
                for (int k = 0; k <= NM; k++) zmix += W2[si2 + k] * sint[k];
                zmix = mm_clamp(zmix, -15.0, 15.0);
                int actx = b * 5 + prev_cls;
                double* pt = &P[(size_t)actx * APM_BINS];
                double pos = (mm_clamp(zmix, -8.0, 8.0) + 8.0) * (double)(APM_BINS - 1) / 16.0;
                int i0 = (int)floor(pos);
                if (i0 < 0) i0 = 0;
                if (i0 >= APM_BINS - 1) i0 = APM_BINS - 2;
                double frac = pos - (double)i0;
                double p_apm = (1.0 - frac) * pt[i0] + frac * pt[i0 + 1];
                p_apm = mm_clamp(p_apm, 1e-5, 1.0 - 1e-5);
                double z_sse = mm_clamp(log(p_apm / (1.0 - p_apm)), -15.0, 15.0);
                out[(((size_t)0 * N + row) * T + t) * 8 + b] = (float)zmix;
                out[(((size_t)1 * N + row) * T + t) * 8 + b] = (float)z_sse;
                int ybit = (srow[t] >> (7 - b)) & 1;
                double y = (double)ybit;
                // Primary updates
                for (int k = 0; k < NM; k++) {
                    size_t si = ((size_t)b * BK[k] + bk[k]) * (E + 1);
                    double* w = &W[k][si];
                    double* g2 = &G2[k][si];
                    double p = 1.0 / (1.0 + exp(-z[k]));
                    double err = y - p;
                    for (int ee = 0; ee <= E; ee++) {
                        double xe = (double)x[ee];
                        g2[ee] += xe * xe;
                        double nw = w[ee] + lr1 * err * xe / sqrt(g2[ee] + eps);
                        w[ee] = mm_clamp(nw, -12.0, 12.0);
                    }
                }
                // Secondary update
                double ps = 1.0 / (1.0 + exp(-zmix));
                double err2 = y - ps;
                for (int k = 0; k <= NM; k++) {
                    double sv = sint[k];
                    G22[si2 + k] += sv * sv;
                    double nw = W2[si2 + k] + lr2 * err2 * sv / sqrt(G22[si2 + k] + eps);
                    W2[si2 + k] = mm_clamp(nw, -12.0, 12.0);
                }
                // APM update (interpolated bins)
                pt[i0] = mm_clamp(pt[i0] + lr_apm * (y - p_apm) * (1.0 - frac),
                                  1e-5, 1.0 - 1e-5);
                pt[i0 + 1] = mm_clamp(pt[i0 + 1] + lr_apm * (y - p_apm) * frac,
                                      1e-5, 1.0 - 1e-5);
                pfx = (pfx << 1) | ybit;
            }
            prev_byte = (int)srow[t];
        }
    }
    return 0;
}
'''

_META_MIXER_LIB = None


def _get_meta_mixer_lib():
    global _META_MIXER_LIB
    if _META_MIXER_LIB is not None:
        return _META_MIXER_LIB
    tmp = Path(tempfile.mkdtemp(prefix="sscf_meta_mixer_"))
    src = tmp / "mm.cpp"; so = tmp / "mm.so"
    src.write_text(_META_MIXER_CXX)
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-fopenmp",
                    "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    lib.sscf_meta_mixer_scan.restype = ctypes.c_int
    lib.sscf_meta_mixer_scan.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_void_p,
    ]
    _META_MIXER_LIB = lib
    return lib


def scan_meta_mixer(segments: np.ndarray, feats: np.ndarray,
                    expert_mask: Optional[Sequence[int]] = None,
                    lr1: float = 0.02, lr2: float = 0.02,
                    lr_apm: float = 0.02):
    """Causal online meta-mixer + SSE over expert logits [N,T,E,8]."""
    segs = np.asarray(segments, dtype=np.uint8)
    if segs.ndim == 1:
        segs = segs[None, :]
    segs = np.ascontiguousarray(segs)
    N, T = segs.shape
    f = np.ascontiguousarray(feats, dtype=np.float32)
    if f.ndim != 4 or f.shape[0] != N or f.shape[1] != T or f.shape[3] != 8:
        raise ValueError(f"feats must be [N,T,E,8], got {f.shape}")
    E = int(f.shape[2])
    if expert_mask is None:
        em = np.ones((E,), dtype=np.int32)
    else:
        em = np.ascontiguousarray(np.asarray(expert_mask, dtype=np.int32))
        if len(em) != E:
            raise ValueError("expert_mask length mismatch")
    out = np.zeros((2, N, T, 8), dtype=np.float32)
    rc = _get_meta_mixer_lib().sscf_meta_mixer_scan(
        int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
        int(E), ctypes.c_void_p(f.ctypes.data),
        ctypes.c_void_p(em.ctypes.data),
        float(lr1), float(lr2), float(lr_apm),
        ctypes.c_void_p(out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"meta mixer scan failed rc={rc}")
    return np.ascontiguousarray(out.transpose(1, 2, 0, 3), dtype=np.float32)


# ---------------------------------------------------------------------------
# Count-level corpus-prior + in-stream local context mixer
# ---------------------------------------------------------------------------
_CORPUS_LOCAL_MIXER_CXX = r'''
#include <vector>
#include <unordered_map>
#include <fstream>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <omp.h>
using namespace std;
using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;

struct SmallCounts {
    vector<pair<u8, u32>> v; // byte -> count (sorted after corpus build)
    inline void add(u8 c) {
        for (auto& p : v) if (p.first == c) { if (p.second < 1000000000u) p.second++; return; }
        if (v.size() < 256) {
            if (v.empty()) v.reserve(4);
            v.push_back({c, 1});
        }
    }
};

static inline bool has_byte(const SmallCounts& sc, u8 b) {
    auto it = lower_bound(sc.v.begin(), sc.v.end(), b,
        [](const pair<u8, u32>& p, u8 val) { return p.first < val; });
    return it != sc.v.end() && it->first == b;
}

struct OrderData {
    int L = 0, nk = 0;
    vector<int> qid;
    vector<SmallCounts> dists; // sparse corpus next-byte distributions by id
    vector<u32> dtot;
    vector<int> ddist;
};

struct PresentRef {
    int oi, id;
    u32 totc;
    int distc;
    const SmallCounts* dc;
    const SmallCounts* lc;
};

extern "C" int sscf_corpus_local_mix_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries,
    int n_orders, const int* orders,
    int n_ch, const double* alphas, const double* wlocals,
    float* out_bits, int* out_meta) {
    if (N <= 0 || T <= 1 || n_orders <= 0 || n_ch <= 0) return 1;
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<u8> corpus((size_t)clen);
    fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    long long limit = clen - holdout;
    int max_order = 1;
    for (int i = 0; i < n_orders; i++) max_order = max(max_order, orders[i]);
    vector<u64> pow257((size_t)max(max_order + 2, 512));
    pow257[0] = 1;
    for (int i = 1; i < (int)pow257.size(); i++) pow257[i] = pow257[i-1] * 257ULL;
    const long long NB = (long long)N * T;
    vector<u8> calib(queries, queries + (size_t)NB);
    vector<OrderData> OD(n_orders);
    const bool prof = getenv("CLMIX_PROFILE") != nullptr;
    double t_start = prof ? omp_get_wtime() : 0.0;

    #pragma omp parallel for schedule(dynamic)
    for (int oi = 0; oi < n_orders; oi++) {
        int L = orders[oi];
        OrderData od; od.L = L;
        if (L <= 0 || L >= T) { OD[oi] = std::move(od); continue; }
        od.qid.assign((size_t)NB, -1);
        unordered_map<u64, int> mp;
        mp.reserve((size_t)N * (T - L) + 10);
        for (int b = 0; b < N; b++) {
            u64 h = 0; const u8* s = &calib[(size_t)b * T];
            for (int i = 0; i < L; i++) h = h * 257ULL + s[i];
            for (int i = L; i < T; i++) {
                auto it = mp.find(h); int id;
                if (it == mp.end()) { id = (int)mp.size(); mp.emplace(h, id); }
                else id = it->second;
                od.qid[(size_t)b * T + i] = id;
                if (i + 1 < T)
                    h = (h - (u64)s[i-L] * pow257[L-1]) * 257ULL + s[i];
            }
        }
        int nk = (int)mp.size(); od.nk = nk;
        if (nk > 0) {
            u32 BM = (1u << 23);
            while (BM < (u32)nk * 32u && BM < (1u << 28)) BM <<= 1;
            vector<u64> bloom((BM + 63) / 64, 0);
            auto bh = [&](u64 x) -> u32 {
                return (u32)((((x ^ (x >> 33) ^ (x >> 17)) * 0x9E3779B97F4A7C15ULL)) & (u64)(BM - 1));
            };
            for (auto& kv : mp) { u32 x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
            od.dists.resize(nk);
            od.dtot.assign(nk, 0);
            const bool use_dense = (nk <= 65536) || (L <= 4 && nk <= 1000000);
            vector<u32> dense;
            if (use_dense) dense.assign((size_t)nk * 256, 0);
            if (limit > L) {
                u64 h = 0; for (int i = 0; i < L; i++) h = h * 257ULL + corpus[i];
                for (long long pos = L; pos < limit; pos++) {
                    bool bad = (pos >= ex_lo && (pos - L) < ex_hi);
                    if (!bad) {
                        u32 x = bh(h);
                        if (bloom[x >> 6] & (1ULL << (x & 63))) {
                            auto it = mp.find(h);
                            if (it != mp.end()) {
                                int id = it->second;
                                if (use_dense) {
                                    u32& cell = dense[(size_t)id * 256 + corpus[(size_t)pos]];
                                    if (cell < 0xffffffffu) cell++;
                                } else {
                                    od.dists[id].add(corpus[(size_t)pos]);
                                    if (od.dtot[id] < 0xffffffffu) od.dtot[id]++;
                                }
                            }
                        }
                    }
                    if (pos + 1 < limit)
                        h = (h - (u64)corpus[(size_t)(pos-L)] * pow257[L-1]) * 257ULL + corpus[(size_t)pos];
                }
            }
            od.ddist.assign(nk, 0);
            if (use_dense) {
                for (int id = 0; id < nk; id++) {
                    u32 tot = 0;
                    auto& v = od.dists[id].v;
                    const u32* rowc = &dense[(size_t)id * 256];
                    for (int c = 0; c < 256; c++) {
                        u32 cnt = rowc[c];
                        if (cnt) { v.push_back({(u8)c, cnt}); tot += cnt; }
                    }
                    od.dtot[id] = tot;
                    od.ddist[id] = (int)v.size();
                }
            } else {
                for (int id = 0; id < nk; id++) {
                    auto& v = od.dists[id].v;
                    if (v.empty()) continue;
                    sort(v.begin(), v.end(),
                         [](const pair<u8, u32>& a, const pair<u8, u32>& b) { return a.first < b.first; });
                    od.ddist[id] = (int)v.size();
                }
            }
        }
        OD[oi] = std::move(od);
    }
    double t_orders = prof ? omp_get_wtime() : 0.0;
    if (prof) fprintf(stderr, "[clmix] corpus_orders_sec %.3f\\n", t_orders - t_start);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int row = 0; row < N; row++) {
        const u8* s = &calib[(size_t)row * T];
        vector<unordered_map<int, SmallCounts>> local(n_orders);
        for (int oi = 0; oi < n_orders; oi++) local[oi].reserve(T / 4 + 16);
        vector<double> acc((size_t)n_ch * 256, 0.0);
        vector<double> suffix((size_t)n_ch, 1.0);
        PresentRef present[128];
        double local_totl[128];
        int local_new[128];
        vector<double> cum(257);
        for (int i = 0; i < T; i++) {
            int maxL_used = 0; u32 maxcov = 0;
            int np = 0;
            for (int oi = 0; oi < n_orders && np < 128; oi++) {
                OrderData& od = OD[oi];
                int id = od.qid[(size_t)row * T + i];
                if (id < 0) continue;
                const SmallCounts* dc = od.ddist[id] ? &od.dists[id] : nullptr;
                auto lit = local[oi].find(id);
                const SmallCounts* lc = (lit != local[oi].end() && !lit->second.v.empty())
                                        ? &lit->second : nullptr;
                if (!dc && !lc) continue;
                PresentRef& rf = present[np];
                rf.oi = oi; rf.id = id;
                rf.totc = od.dtot[id]; rf.distc = od.ddist[id];
                rf.dc = dc; rf.lc = lc;
                if (od.L > maxL_used) maxL_used = od.L;
                if (rf.totc > maxcov) maxcov = rf.totc;
                double totl = 0.0; int lnew = 0;
                if (lc) {
                    for (const auto& pr : lc->v) {
                        totl += (double)pr.second;
                        if (dc) {
                            auto it = lower_bound(dc->v.begin(), dc->v.end(), pr.first,
                                [](const pair<u8, u32>& p, u8 val) { return p.first < val; });
                            if (it == dc->v.end() || it->first != pr.first) lnew++;
                        } else lnew++;
                    }
                }
                local_totl[np] = totl; local_new[np] = lnew;
                np++;
            }
            fill(acc.begin(), acc.end(), 0.0);
            fill(suffix.begin(), suffix.end(), 1.0);
            for (int p = np - 1; p >= 0; p--) {
                PresentRef& rf = present[p];
                double totl = local_totl[p];
                int lnew = local_new[p];
                for (int c = 0; c < n_ch; c++) {
                    double tot = (double)rf.totc;
                    int dist = rf.distc;
                    double wl = wlocals[c];
                    if (wl != 0.0 && rf.lc) {
                        tot += wl * totl;
                        dist += lnew;
                    }
                    double alpha = alphas[c];
                    if (alpha < 0.0) alpha = (-alpha) * (double)dist;
                    if (alpha < 1e-9) alpha = 1e-9;
                    double inv = 1.0 / (tot + alpha);
                    double a = alpha * inv, b = inv;
                    double weight = b * suffix[c];
                    double* ac = &acc[(size_t)c * 256];
                    if (rf.dc) {
                        for (const auto& pr : rf.dc->v)
                            ac[pr.first] += weight * (double)pr.second;
                    }
                    if (wl != 0.0 && rf.lc) {
                        double wwl = weight * wl;
                        for (const auto& pr : rf.lc->v)
                            ac[pr.first] += wwl * (double)pr.second;
                    }
                    suffix[c] *= a;
                }
            }
            int y = s[i];
            for (int c = 0; c < n_ch; c++) {
                double* ac = &acc[(size_t)c * 256];
                double init = suffix[c] * (1.0 / 256.0);
                cum[0] = 0.0;
                for (int v = 0; v < 256; v++) {
                    double pv = ac[v] + init;
                    ac[v] = pv;
                    cum[v+1] = cum[v] + pv;
                }
                int pfx = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int width = 1 << (8 - bit); int lo = pfx * width;
                    int mid = lo + (width >> 1), hi = lo + width;
                    double m0 = cum[mid] - cum[lo], m1 = cum[hi] - cum[mid];
                    double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                    if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                    double full = log(p1 / (1.0 - p1));
                    if (full < -8.0) full = -8.0; if (full > 8.0) full = 8.0;
                    out_bits[(((size_t)c * N + row) * T + i) * 8 + bit] = (float)full;
                    pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
                }
            }
            if (out_meta) out_meta[(size_t)row * T + i] = (int32_t)((min(maxL_used, 255) << 24) |
                (maxcov > 0xffffff ? 0xffffff : maxcov));
            for (int oi = 0; oi < n_orders; oi++) {
                OrderData& od = OD[oi];
                int id = od.qid[(size_t)row * T + i];
                if (id >= 0) local[oi][id].add((u8)y);
            }
        }
    }
    if (prof) fprintf(stderr, "[clmix] row_phase_sec %.3f\\n", omp_get_wtime() - t_orders);
    return 0;
}
'''

_CORPUS_LOCAL_MIXER_LIB = None


def _get_corpus_local_mixer_lib():
    global _CORPUS_LOCAL_MIXER_LIB
    if _CORPUS_LOCAL_MIXER_LIB is not None:
        return _CORPUS_LOCAL_MIXER_LIB
    tmp = Path(tempfile.mkdtemp(prefix="sscf_clmix_"))
    src = tmp / "clmix.cpp"; so = tmp / "clmix.so"
    src.write_text(_CORPUS_LOCAL_MIXER_CXX)
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-fopenmp",
                    "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    lib.sscf_corpus_local_mix_scan.restype = ctypes.c_int
    lib.sscf_corpus_local_mix_scan.argtypes = [
        ctypes.c_char_p, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    _CORPUS_LOCAL_MIXER_LIB = lib
    return lib


def scan_corpus_local_mix(corpus_path: str, segments: np.ndarray,
                          orders: Sequence[int] = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32),
                          alphas: Sequence[float] = (-4.0, -6.0, -8.0),
                          wlocals: Sequence[float] = (1.0, 1.0, 1.0),
                          exclude_span=(17_500_000, 17_508_192),
                          holdout_bytes: int = 2_000_000):
    if len(alphas) != len(wlocals):
        raise ValueError("alphas and wlocals must have equal length")
    segs = np.asarray(segments, dtype=np.uint8)
    if segs.ndim == 1:
        segs = segs[None, :]
    segs = np.ascontiguousarray(segs)
    N, T = segs.shape
    oa = np.ascontiguousarray(np.asarray(orders, dtype=np.int32))
    aa = np.ascontiguousarray(np.asarray(alphas, dtype=np.float64))
    wa = np.ascontiguousarray(np.asarray(wlocals, dtype=np.float64))
    out = np.zeros((len(aa), N, T, 8), dtype=np.float32)
    meta = np.zeros((N, T), dtype=np.int32)
    rc = _get_corpus_local_mixer_lib().sscf_corpus_local_mix_scan(
        str(corpus_path).encode(), ctypes.c_longlong(exclude_span[0]),
        ctypes.c_longlong(exclude_span[1]), ctypes.c_longlong(holdout_bytes),
        int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
        int(len(oa)), ctypes.c_void_p(oa.ctypes.data),
        int(len(aa)), ctypes.c_void_p(aa.ctypes.data), ctypes.c_void_p(wa.ctypes.data),
        ctypes.c_void_p(out.ctypes.data), ctypes.c_void_p(meta.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"corpus local mix scan failed rc={rc}")
    return out, meta


# ---------------------------------------------------------------------------
# Top-level causal online logistic residual mixer
# ---------------------------------------------------------------------------
_ONLINE_RESIDUAL_CXX = r'''
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
using namespace std;
using u8 = uint8_t;

static inline int cls5(u8 c) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') return 0;
    if (c >= 'a' && c <= 'z') return 1;
    if (c >= 'A' && c <= 'Z') return 2;
    if (c >= '0' && c <= '9') return 3;
    return 4;
}

extern "C" int sscf_online_residual_mix(
    int N, int T, int C,
    const float* base_logits,   // [N,T,8]
    const float* core_logits,   // [N,T,8]
    const float* retr_logits,   // [N,T,C,8]
    const int* retr_mask,       // [C]
    const float* target_bits,   // [N,T,8]
    double lr, int buckets, int initial_prev_byte,
    float* out_logits,          // [N,T,8]
    double base_lr_mult, double bias_lr_mult, double grad_decay) {
    if (N <= 0 || T <= 0 || buckets < 1 || buckets > 8) return 1;
    const int E = 2 + C + 1; // base, core, C retrieval channels, bias
    for (int row = 0; row < N; row++) {
        vector<double> W((size_t)8 * buckets * E, 0.0);
        vector<double> G((size_t)8 * buckets * E, 1e-6);
        for (int b = 0; b < 8; b++)
            for (int bk = 0; bk < buckets; bk++)
                W[((size_t)b * buckets + bk) * E + 0] = 1.0;
        vector<double> x((size_t)E);
        const float* brow = base_logits + (size_t)row * T * 8;
        const float* crow = core_logits + (size_t)row * T * 8;
        const float* rrow = retr_logits + (size_t)row * T * C * 8;
        const float* yrow = target_bits + (size_t)row * T * 8;
        int prev_byte = initial_prev_byte & 255;
        for (int t = 0; t < T; t++) {
            int bk = cls5((u8)prev_byte) % buckets;
            // Reconstruct current observed target byte at end of byte for next class.
            int cur_byte = 0;
            for (int b = 0; b < 8; b++) {
                int e = 0;
                double bv = (double)brow[(size_t)t * 8 + b];
                if (!isfinite(bv)) bv = 0.0;
                bv = max(-60.0, min(60.0, bv));
                x[e++] = bv;
                double cv = (double)crow[(size_t)t * 8 + b];
                if (!isfinite(cv)) cv = 0.0;
                cv = max(-60.0, min(60.0, cv));
                x[e++] = cv;
                for (int c = 0; c < C; c++, e++) {
                    double rv = 0.0;
                    if (!retr_mask || retr_mask[c]) {
                        rv = (double)rrow[((size_t)t * C + c) * 8 + b];
                        if (!isfinite(rv)) rv = 0.0;
                        rv = max(-60.0, min(60.0, rv));
                    }
                    x[e] = rv;
                }
                x[e++] = 1.0; // bias
                size_t si = ((size_t)b * buckets + bk) * E;
                double* w = &W[si];
                double* g2 = &G[si];
                double z = 0.0;
                for (int ee = 0; ee < E; ee++) z += w[ee] * x[ee];
                if (z > 20.0) z = 20.0; if (z < -20.0) z = -20.0;
                out_logits[((size_t)row * T + t) * 8 + b] = (float)z;
                double y = (double)yrow[(size_t)t * 8 + b];
                double p = 1.0 / (1.0 + exp(-z));
                double err = y - p;
                for (int ee = 0; ee < E; ee++) {
                    double xe = x[ee];
                    g2[ee] = g2[ee] * grad_decay + xe * xe;
                    double mult = (ee == 0) ? base_lr_mult
                                : ((ee == E - 1) ? bias_lr_mult : 1.0);
                    double nw = w[ee] + lr * mult * err * xe / sqrt(g2[ee] + 1e-5);
                    if (nw > 12.0) nw = 12.0; if (nw < -12.0) nw = -12.0;
                    w[ee] = nw;
                }
                int yb = (y > 0.5) ? 1 : 0;
                cur_byte = (cur_byte << 1) | yb;
            }
            prev_byte = cur_byte;
        }
    }
    return 0;
}
'''

_ONLINE_RESIDUAL_LIB = None


def _get_online_residual_lib():
    global _ONLINE_RESIDUAL_LIB
    if _ONLINE_RESIDUAL_LIB is not None:
        return _ONLINE_RESIDUAL_LIB
    tmp = Path(tempfile.mkdtemp(prefix="sscf_online_resid_"))
    src = tmp / "or.cpp"; so = tmp / "or.so"
    src.write_text(_ONLINE_RESIDUAL_CXX)
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17",
                    "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    lib.sscf_online_residual_mix.restype = ctypes.c_int
    lib.sscf_online_residual_mix.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_double, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    _ONLINE_RESIDUAL_LIB = lib
    return lib


def online_residual_mix(base_logits: np.ndarray, core_logits: np.ndarray,
                        retr_logits: Optional[np.ndarray],
                        target_bits: np.ndarray,
                        retr_mask: Optional[Sequence[int]] = None,
                        lr: float = 0.02, buckets: int = 5,
                        initial_prev_byte: int = 0,
                        base_lr_mult: float = 1.0,
                        bias_lr_mult: float = 1.0,
                        grad_decay: float = 1.0) -> np.ndarray:
    """Return causally online-residual-mixed logits [N,T,8] float32."""
    if base_logits.ndim == 2:
        base_logits = base_logits[None]
        core_logits = core_logits[None]
        target_bits = target_bits[None]
        if retr_logits is not None and retr_logits.ndim == 3:
            retr_logits = retr_logits[None]
    base = np.ascontiguousarray(base_logits, dtype=np.float32)
    core = np.ascontiguousarray(core_logits, dtype=np.float32)
    y = np.ascontiguousarray(target_bits, dtype=np.float32)
    N, T, _ = base.shape
    if retr_logits is None:
        r = np.zeros((N, T, 0, 8), dtype=np.float32)
    else:
        r = np.ascontiguousarray(retr_logits, dtype=np.float32)
    C = int(r.shape[2])
    if retr_mask is None:
        rm = np.ones((C,), dtype=np.int32)
    else:
        rm = np.ascontiguousarray(np.asarray(retr_mask, dtype=np.int32))
    out = np.zeros((N, T, 8), dtype=np.float32)
    rc = _get_online_residual_lib().sscf_online_residual_mix(
        int(N), int(T), int(C),
        ctypes.c_void_p(base.ctypes.data), ctypes.c_void_p(core.ctypes.data),
        ctypes.c_void_p(r.ctypes.data), ctypes.c_void_p(rm.ctypes.data),
        ctypes.c_void_p(y.ctypes.data), float(lr), int(buckets),
        int(initial_prev_byte),
        ctypes.c_void_p(out.ctypes.data),
        float(base_lr_mult), float(bias_lr_mult), float(grad_decay))
    if rc != 0:
        raise RuntimeError(f"online residual mix failed rc={rc}")
    return out


# ---------------------------------------------------------------------------
# Deterministic self-contained v7d retrieval/online-mixing feature builder
# ---------------------------------------------------------------------------
RAW = "/home/ubuntu/data/v3data/wiki.train.raw"
MASK = "/home/ubuntu/data/v3data/wiki.train.maskedpool.raw"
CAL_LO = 17_500_000
CAL_HI = 17_508_192
HOLDOUT = 2_000_000

LEGACY_ORDERS = (2, 4, 6, 8, 10, 12, 16)
CHAR_ORDERS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)
CHAR_ALPHAS = (-8.0, -16.0, 4.0)
WORD4_PARAMS = (-4.0, -4.0, -2.0, -4.0)
ADAPT_CONFIGS = [
    ((1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32), (-4.0, -8.0, -16.0)),
    ((1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32), (-2.0, -3.0, -6.0, -12.0)),
    ((1, 2, 3, 4, 6, 8, 12, 16), (-2.0, -4.0, -8.0)),
]
V7B_NAMES = [
    "char_context_alpha1.0", "char_context_alpha2.0", "word_bigram_beta0.02",
    "char_wb_dyn8", "char_wb_dyn16", "char_alpha4",
    "word_hier_prefix", "word_hier_bigram", "word_hier_trigram", "word_hier_fourgram",
    "adaptive_stream_alpha-4", "adaptive_stream_alpha-8", "adaptive_stream_alpha-16",
    "adaptive_stream_alpha-2", "adaptive_stream_alpha-3", "adaptive_stream_alpha-6",
    "adaptive_stream_alpha-12", "adaptive_short_alpha-2", "adaptive_short_alpha-4",
    "adaptive_short_alpha-8",
]
LOCAL_ALPHAS = [-4.0, -6.0, -8.0] * 4
LOCAL_WLOCALS = [0.0] * 3 + [1.0] * 3 + [2.0] * 3 + [4.0] * 3
LOCAL_NAMES = [
    f"corpus_local_w{w:g}_a{a:g}"
    for w in (0.0, 1.0, 2.0, 4.0) for a in (-4.0, -6.0, -8.0)
]
BASE_N = 32
BASE_MASK = [1] * BASE_N
BASE_MASK[5] = 0
MIX_CONFIGS = [
    dict(buckets=5, bucket_kind=1, lr=0.04),
    dict(buckets=2, bucket_kind=3, lr=0.05),
    dict(buckets=5, bucket_kind=1, lr=0.07),
    dict(buckets=4, bucket_kind=2, lr=0.04),
    dict(raw_expert=BASE_N + 10),
    dict(raw_expert=BASE_N + 5),
    dict(raw_expert=BASE_N + 12),
    dict(raw_expert=BASE_N + 13),
]
MIX_NAMES = [
    "online_mix_k1b5_lr04", "online_mix_k3b2_lr05",
    "online_mix_k1b5_lr07", "online_mix_matchb4_lr04",
    "online_match", "online_lowerbyte", "online_order1", "online_order2",
]
V7D_CHANNEL_NAMES = V7B_NAMES + LOCAL_NAMES + MIX_NAMES
V7D_N_CHANNELS = len(V7D_CHANNEL_NAMES)
# Channel 5 (fixed char alpha=4) was masked in the promoted v20 fusion head.
V7D_CHANNEL_MASK = [1.0] * V7D_N_CHANNELS
V7D_CHANNEL_MASK[5] = 0.0


def compute_static10(rows: np.ndarray, mask_path: str = MASK,
                     cal_lo: int = CAL_LO, cal_hi: int = CAL_HI,
                     holdout: int = HOLDOUT) -> np.ndarray:
    from binarylm.sscf_unified import CausalCorpusMemory, _get_corpus_memory_lib
    q = np.ascontiguousarray(rows, dtype=np.uint8)
    N, T = q.shape
    cm_old = CausalCorpusMemory(
        mask_path, orders=LEGACY_ORDERS, alphas=(1.0, 2.0), word_K=16,
        word_betas=(), word_bigram_betas=(0.02,),
        exclude_span=(cal_lo, cal_hi), holdout_bytes=holdout, cache_dir=None)
    old_ctx, _ = cm_old.scan_ctx_matrix(
        q, LEGACY_ORDERS, np.ascontiguousarray(np.array([[1.0] * 7, [2.0] * 7])),
        use_cache=False)
    old_wb, _ = cm_old.scan_word_bigram(q, use_cache=False)
    cm_char = CausalCorpusMemory(
        mask_path, orders=CHAR_ORDERS, alphas=tuple(), word_K=16, word_betas=(),
        exclude_span=(cal_lo, cal_hi), holdout_bytes=holdout, cache_dir=None)
    amat = np.ascontiguousarray(
        np.array([CHAR_ALPHAS] * len(CHAR_ORDERS), dtype=np.float64).T)
    new_ctx, _ = cm_char.scan_ctx_matrix(q, CHAR_ORDERS, amat, use_cache=False)
    kind, lib = _get_corpus_memory_lib()
    if kind != "c":
        raise RuntimeError("compiled corpus scanner unavailable")
    wbits = np.zeros((4, N, T, 8), dtype=np.float32)
    wmeta = np.zeros((N, T), dtype=np.int32)
    pars = np.array(WORD4_PARAMS, dtype=np.float64)
    rc = lib.sscf_corpus_wordngram_scan(
        mask_path.encode(), ctypes.c_longlong(cal_lo), ctypes.c_longlong(cal_hi),
        ctypes.c_longlong(holdout), int(N), int(T),
        ctypes.c_void_p(q.ctypes.data), 16, 4,
        ctypes.c_void_p(pars.ctypes.data),
        ctypes.c_void_p(wbits.ctypes.data), ctypes.c_void_p(wmeta.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"word ngram scan failed rc={rc}")
    return np.ascontiguousarray(
        np.concatenate([old_ctx, old_wb, new_ctx, wbits], axis=0), dtype=np.float32)


def compute_adaptive10(rows: np.ndarray, raw_path: str = RAW,
                       cal_lo: int = CAL_LO, cal_hi: int = CAL_HI,
                       holdout: int = HOLDOUT) -> np.ndarray:
    from binarylm.sscf_unified import CausalCorpusMemory
    q = np.ascontiguousarray(rows, dtype=np.uint8)
    parts = []
    for orders, alphas in ADAPT_CONFIGS:
        cm = CausalCorpusMemory(
            raw_path, adaptive_orders=orders, adaptive_alphas=alphas,
            exclude_span=(cal_lo, cal_hi), holdout_bytes=holdout, cache_dir=None)
        b, _ = cm.scan_adaptive(q, use_cache=False)
        parts.append(np.ascontiguousarray(b, dtype=np.float32))
    return np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)


def build_v7d_features(segments: np.ndarray, raw_path: str = RAW,
                       mask_path: str = MASK, cal_lo: int = CAL_LO,
                       cal_hi: int = CAL_HI,
                       holdout_bytes: int = HOLDOUT) -> np.ndarray:
    """Return causal [Nseg,T,40,8] float32 logits matching v7b/v7d caches.

    Static corpus channels are scanned per provided segment (matching the
    v7b cache builder), while adaptive/count-local/online-mixing channels are
    streamed over the flattened byte sequence (matching the causal evaluator
    stream).
    """
    arr = np.asarray(segments, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError("segments must be [N,T] or [T]")
    nseg, T = arr.shape
    flat = np.ascontiguousarray(arr.reshape(1, nseg * T))
    static10 = compute_static10(arr, mask_path, cal_lo, cal_hi, holdout_bytes)
    adaptive10 = compute_adaptive10(flat, raw_path, cal_lo, cal_hi, holdout_bytes)
    static_flat = static10.transpose(1, 2, 0, 3).reshape(nseg * T, 10, 8)
    adapt_flat = adaptive10[:, 0].transpose(1, 0, 2)  # [N*T,10,8]
    v7b20 = np.ascontiguousarray(
        np.concatenate([static_flat, adapt_flat], axis=1)[None], dtype=np.float32)
    lm, _ = scan_corpus_local_mix(
        mask_path, flat, alphas=LOCAL_ALPHAS, wlocals=LOCAL_WLOCALS,
        exclude_span=(cal_lo, cal_hi), holdout_bytes=holdout_bytes)
    lm12 = np.ascontiguousarray(lm.transpose(1, 2, 0, 3), dtype=np.float32)
    base = np.ascontiguousarray(np.concatenate([v7b20, lm12], axis=2), dtype=np.float32)
    om, _ = scan_online_mixer(flat, base, MIX_CONFIGS,
                              base_mask=BASE_MASK, uniform_base_init=True)
    om = np.ascontiguousarray(om.transpose(1, 2, 0, 3), dtype=np.float32)
    feats = np.ascontiguousarray(np.concatenate([v7b20, lm12, om], axis=2),
                                 dtype=np.float32)
    return np.ascontiguousarray(feats.reshape(nseg, T, V7D_N_CHANNELS, 8),
                                dtype=np.float32)


V8_CHANNEL_NAMES = V7D_CHANNEL_NAMES + RICH_NAMES
V8_N_CHANNELS = len(V8_CHANNEL_NAMES)
V8_BASE_MASK = [1] * 40
V8_BASE_MASK[5] = 0
V8_CHANNEL_MASK = V7D_CHANNEL_MASK + [1.0] * RICH_N_EXTRA


def build_v8_rich_features(segments: np.ndarray, raw_path: str = RAW,
                           mask_path: str = MASK, cal_lo: int = CAL_LO,
                           cal_hi: int = CAL_HI,
                           holdout_bytes: int = HOLDOUT) -> np.ndarray:
    """Build [nseg,T,56,8] causal features = v7d 40 + rich 16 channels.

    Matches build_v7d_features streaming semantics: static models are scanned
    per provided segment, while adaptive/local/online/rich models stream over
    the flattened byte sequence.  For already-built pool shards use
    scan_rich_retrieval_extra(rows, feats40, base_mask=V8_BASE_MASK) per-row.
    """
    arr = np.asarray(segments, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError("segments must be [N,T] or [T]")
    nseg, T = arr.shape
    base40 = build_v7d_features(arr, raw_path=raw_path, mask_path=mask_path,
                                cal_lo=cal_lo, cal_hi=cal_hi,
                                holdout_bytes=holdout_bytes)
    flat = np.ascontiguousarray(arr.reshape(1, nseg * T))
    base_flat = np.ascontiguousarray(base40.reshape(1, nseg * T, 40, 8))
    extra = scan_rich_retrieval_extra(flat, base_flat,
                                      base_mask=V8_BASE_MASK)
    extra = np.ascontiguousarray(extra.reshape(nseg, T, RICH_N_EXTRA, 8))
    return np.ascontiguousarray(
        np.concatenate([base40, extra], axis=2), dtype=np.float32)
