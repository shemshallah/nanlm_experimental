"""Single-weight bit-first unified architecture fed by bytes converted to bits.

The active unified system is canonical-free and contains one symbiotic weight
set with three jointly trained parts:

  * BitFirstCore: the primary bit-first byte-fed predictor (bit encoder +
    causal conv / gated linear-attention field blocks + conditional bit head).
  * FreshNoTokenLM: a fresh, self-contained tokenless hierarchical byte/patch
    feeder implemented here without transformers or third-party architecture
    code.  It ingests the same corpus -> bits stream and produces its own bit
    features/logits.
  * BitCoreGatedNoTokenFusion: a core-conditioned per-bit gate that lets the
    fresh NoTokenLM contribute only a bounded additive bit-logit residual
    (gate in (0,1)) to the bit-core output.  The bit-core conditional-bit head
    remains the primary output; NoTokenLM never replaces/overrides it.

No canonical hash-context branch, no external pretrained backbone, no vendored
third-party LM architecture and no transformer are present.  Raw corpus bytes
enter through one explicit byte -> 8-bit pathway used by every component and by
both training/evaluation.
"""
from __future__ import annotations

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
        # x [B,T,D]; left pad only so position t sees only positions <= t.
        xt = x.transpose(1, 2)
        y = F.pad(xt, (self.kernel - 1, 0))
        y = self.conv(y)[..., : x.shape[1]].transpose(1, 2)
        y = F.silu(y)
        proj = self.proj(x)
        val, gate = proj.chunk(2, dim=-1)
        return (val + y) * torch.sigmoid(gate)


def _chunk_gated_linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    chunk: int = 64,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact causal gated linear-attention with chunkwise parallel scan.

    q,k,v: [B,H,T,m]; log_decay: [B,H,T] <= 0 per-token log decay.
    Recurrence: S_t = exp(g_t) * S_{t-1} + k_t v_t^T, o_t = q_t^T S_t.
    Intra-chunk work is O(T*C*m) plus O(T*m^2/C) state updates; fully causal.
    """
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
        G = gc.cumsum(dim=-1)  # [B,H,n]
        # intra-chunk causal weights exp(G_i - G_j), j <= i
        diff = G.unsqueeze(-1) - G.unsqueeze(-2)
        mask = torch.tril(torch.ones((n, n), device=dev, dtype=torch.bool))
        W = torch.where(mask, torch.exp(diff.clamp(max=0.0)), torch.zeros((), device=dev))
        A = torch.matmul(qc, kc.transpose(-1, -2)) * W
        intra = torch.matmul(A, vc)
        # cross-chunk contribution from state before this chunk
        cross = torch.matmul(qc, S) * torch.exp(G).unsqueeze(-1)
        outs.append((intra + cross).to(out_dtype))
        # advance state to end of chunk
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
        # initial decay near 0.99 (softplus(-4.6) ~ 0.01)
        nn.init.constant_(self.decay_proj.bias, -4.6)
        nn.init.normal_(self.decay_proj.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2) * (self.head_dim ** -0.5)  # [B,H,T,m]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        raw = self.decay_proj(x).transpose(1, 2)  # [B,H,T]
        # decay in (0.5, 0.99995], parameterized stably
        log_decay = -F.softplus(raw).clamp(min=0.00005, max=8.0)
        y, _ = _chunk_gated_linear_attention(q, k, v, log_decay, chunk=self.chunk)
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


class BitFieldBlock(nn.Module):
    """Causal local conv + gated linear-attention memory + SwiGLU MLP."""

    def __init__(self, dim: int, n_heads: int, head_dim: int,
                 mlp_hidden: int, conv_kernel: int = 5, chunk: int = 64):
        super().__init__()
        self.norm_conv = nn.LayerNorm(dim)
        self.conv = CausalDWConv(dim, kernel=conv_kernel)
        self.norm_mem = nn.LayerNorm(dim)
        self.mem = GatedLinearAttention(dim, n_heads=n_heads,
                                        head_dim=head_dim, chunk=chunk)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = SwiGLUMLP(dim, mlp_hidden)
        # ReZero-style residual gates: blocks start as identity so the direct
        # byte-bits skip is visible from step 0 and deep context is learned smoothly.
        self.alpha_conv = nn.Parameter(torch.zeros(1))
        self.alpha_mem = nn.Parameter(torch.zeros(1))
        self.alpha_mlp = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.alpha_conv * self.conv(self.norm_conv(x))
        x = x + self.alpha_mem * self.mem(self.norm_mem(x))
        x = x + self.alpha_mlp * self.mlp(self.norm_mlp(x))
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
        # Per-bit output linear readout removes symmetry between bit positions.
        self.out_w = nn.Parameter(torch.randn(8, self.hid) * (self.hid ** -0.5))
        self.out_b = nn.Parameter(torch.zeros(8))
        nn.init.normal_(self.bit_pos, std=0.02)

    def _prep(self, h: torch.Tensor):
        return self.h_proj(h)

    def _logit_b(self, u: torch.Tensor, prefix: torch.Tensor, bit: int) -> torch.Tensor:
        # prefix: [B,T,8] with only bits < bit meaningful; mask defensively.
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
        """h [B,1,D], prefix [B,1,8] -> [B,1,8] conditional logits."""
        u = self._prep(h)
        return torch.stack([self._logit_b(u, prefix, b) for b in range(8)], dim=-1)


# ---------------------------------------------------------------------------
# Primary bit-first core (canonical-free, no external backbone)
# ---------------------------------------------------------------------------
class BitFirstCore(nn.Module):
    """Primary bit-first byte-fed field model: bytes->bits->conditional bits."""

    def __init__(self, d_model: int = 1024, n_layers: int = 4,
                 n_heads: int = 8, head_dim: int = 64,
                 mlp_hidden: int = 2048, conv_kernel: int = 5,
                 head_hid: int = 256, chunk: int = 256):
        super().__init__()
        self.config = dict(
            d_model=int(d_model),
            n_layers=int(n_layers),
            n_heads=int(n_heads),
            head_dim=int(head_dim),
            mlp_hidden=int(mlp_hidden),
            conv_kernel=int(conv_kernel),
            head_hid=int(head_hid),
            chunk=int(chunk),
        )
        d = int(d_model)
        self.bit_encoder = nn.Sequential(
            nn.Linear(8, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.blocks = nn.ModuleList([
            BitFieldBlock(d, n_heads, head_dim, mlp_hidden,
                          conv_kernel=conv_kernel, chunk=chunk)
            for _ in range(int(n_layers))
        ])
        self.norm_out = nn.LayerNorm(d)
        self.bit_head = ConditionalBitHead(d, hid=head_hid)

    def encode_bits(self, input_bits: torch.Tensor) -> torch.Tensor:
        """[B,T,8] observed byte bits -> causal contextual hidden states."""
        x0 = self.bit_encoder(input_bits.float())
        x = x0
        for blk in self.blocks:
            x = blk(x)
        # Direct byte-bits skip keeps the observed current byte available to the
        # bit-first head while the deep field blocks add causal context.
        return self.norm_out(x + x0)

    def forward_hidden_bits(self, input_bits: torch.Tensor,
                            target_bits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encode_bits(input_bits)
        logits = self.bit_head(h, target_bits)
        return h, logits

    def forward_bits(self, input_bits: torch.Tensor,
                     target_bits: torch.Tensor) -> torch.Tensor:
        return self.bit_head(self.encode_bits(input_bits), target_bits)

    def forward_byte_segment(self, seg_bytes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bits = bytes_to_bits_torch(seg_bytes)
        return self.forward_bits(bits[:, :-1], bits[:, 1:]), bits[:, 1:]


# ---------------------------------------------------------------------------
# Fresh NoTokenLM feeder: new hierarchical tokenless implementation, no
# transformers and no third-party architecture code/weights.
# ---------------------------------------------------------------------------
class TokenlessLocalBlock(nn.Module):
    """Tokenless local causal byte block (causal depthwise conv + SwiGLU)."""

    def __init__(self, dim: int, mlp_hidden: int, conv_kernel: int = 5):
        super().__init__()
        self.norm_conv = nn.LayerNorm(dim)
        self.conv = CausalDWConv(dim, kernel=conv_kernel)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = SwiGLUMLP(dim, mlp_hidden)
        self.alpha_conv = nn.Parameter(torch.zeros(1))
        self.alpha_mlp = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.alpha_conv * self.conv(self.norm_conv(x))
        x = x + self.alpha_mlp * self.mlp(self.norm_mlp(x))
        return x


class TokenlessPatchScale(nn.Module):
    """One causal tokenless byte->patch hierarchy scale.

    Non-overlapping byte patches are summarized by their last causal byte
    state, mixed causally at patch resolution via gated linear attention, and
    broadcast only to byte positions after the patch is fully observed (the
    patch's last byte itself may use that completed patch); this is strictly
    causal while remaining tokenizer-free and attention-softmax-free.
    """

    def __init__(self, dim: int, patch_size: int, n_heads: int,
                 head_dim: int, chunk: int = 128):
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
        # Patch p summary is the causal state at byte Pp+P-1 (sees bytes <= end).
        patch_src = x[:, P - 1::P, :][:, :M, :]
        patch_ctx = self.mem(self.norm(patch_src))
        patch_ctx = self.out_proj(patch_ctx)
        # At byte t, only patches completed by observed prefix <= t are valid.
        t_idx = torch.arange(T, device=x.device)
        completed = ((t_idx + 1) // P) - 1
        valid = completed >= 0
        avail = completed.clamp(min=0, max=M - 1)
        ctx = patch_ctx[:, avail, :] * valid.to(x.dtype).view(1, T, 1)
        return x + self.alpha * ctx


class FreshNoTokenLM(nn.Module):
    """Fresh tokenless hierarchical byte/patch feeder (self-contained, no transformers).

    Structure (all newly implemented here; no external architecture/weights):
      bits -> bit encoder -> causal local byte blocks -> byte-level causal
      linear memory -> multi-scale causal patch memories (byte->patch
      hierarchy) -> causal bit head.
    """

    def __init__(self, d_model: int = 512, n_layers: int = 2,
                 n_heads: int = 8, head_dim: int = 32,
                 mlp_hidden: int = 1408, conv_kernel: int = 5,
                 patch_sizes: Tuple[int, ...] = (4, 16),
                 head_hid: int = 128, chunk: int = 128):
        super().__init__()
        self.config = dict(
            architecture="fresh_notokenlm_tokenless_hierarchy_v1",
            d_model=int(d_model),
            n_layers=int(n_layers),
            n_heads=int(n_heads),
            head_dim=int(head_dim),
            mlp_hidden=int(mlp_hidden),
            conv_kernel=int(conv_kernel),
            patch_sizes=tuple(int(p) for p in patch_sizes),
            head_hid=int(head_hid),
            chunk=int(chunk),
        )
        d = int(d_model)
        self.bit_encoder = nn.Sequential(
            nn.Linear(8, d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.local_blocks = nn.ModuleList([
            TokenlessLocalBlock(d, mlp_hidden, conv_kernel=conv_kernel)
            for _ in range(int(n_layers))
        ])
        self.norm_byte_mem = nn.LayerNorm(d)
        self.byte_mem = GatedLinearAttention(d, n_heads=n_heads,
                                             head_dim=head_dim, chunk=chunk)
        self.alpha_byte_mem = nn.Parameter(torch.zeros(1))
        self.patch_scales = nn.ModuleList([
            TokenlessPatchScale(d, p, n_heads=n_heads, head_dim=head_dim,
                                chunk=chunk)
            for p in tuple(patch_sizes)
        ])
        self.norm_out = nn.LayerNorm(d)
        self.bit_head = ConditionalBitHead(d, hid=head_hid)

    def encode_bits(self, input_bits: torch.Tensor) -> torch.Tensor:
        x0 = self.bit_encoder(input_bits.float())
        x = x0
        for blk in self.local_blocks:
            x = blk(x)
        x = x + self.alpha_byte_mem * self.byte_mem(self.norm_byte_mem(x))
        for scale in self.patch_scales:
            x = scale(x)
        return self.norm_out(x + x0)

    def forward_hidden_bits(self, input_bits: torch.Tensor,
                            target_bits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encode_bits(input_bits)
        logits = self.bit_head(h, target_bits)
        return h, logits

    def forward_bits(self, input_bits: torch.Tensor,
                     target_bits: torch.Tensor) -> torch.Tensor:
        return self.bit_head(self.encode_bits(input_bits), target_bits)


# ---------------------------------------------------------------------------
# Bit-core-conditioned fusion: NoTokenLM only feeds a gated residual into the
# bit system; it is never the final overriding predictor.
# ---------------------------------------------------------------------------
class BitCoreGatedNoTokenFusion(nn.Module):
    """Core-conditioned per-bit gate for the fresh NoTokenLM feeder.

    final_bit_logit[b] = core_bit_logit[b] + gate_b * no_token_lm_bit_logit[b]
    where gate_b in (0,1) is computed from both causal hidden states, the
    target prefix bits < b, bit position, and the two candidate bit logits.
    The bit-core logits are always the base term and no byte/NT-only path is
    used for the unified output.
    """

    def __init__(self, core_dim: int, nt_dim: int, hid: int = 128,
                 gate_bias: float = -2.0):
        super().__init__()
        self.config = dict(hid=int(hid), gate_bias=float(gate_bias))
        self.core_proj = nn.Linear(int(core_dim), int(hid))
        self.nt_proj = nn.Linear(int(nt_dim), int(hid), bias=False)
        self.prefix_proj = nn.Linear(8, int(hid), bias=False)
        self.bit_pos = nn.Parameter(torch.zeros(8, int(hid)))
        self.scalar_proj = nn.Linear(2, int(hid), bias=False)
        self.net = nn.Sequential(
            nn.GELU(),
            nn.Linear(int(hid), int(hid)),
            nn.GELU(),
        )
        self.gate_w = nn.Parameter(torch.randn(8, int(hid)) * (int(hid) ** -0.5))
        self.gate_b = nn.Parameter(torch.full((8,), float(gate_bias)))
        nn.init.normal_(self.bit_pos, std=0.02)

    def forward(self, h_core: torch.Tensor, h_nt: torch.Tensor,
                target_prefix: torch.Tensor, core_logits: torch.Tensor,
                nt_logits: torch.Tensor) -> torch.Tensor:
        u = self.core_proj(h_core) + self.nt_proj(h_nt)
        outs = []
        for b in range(8):
            p = torch.zeros_like(target_prefix)
            if b > 0:
                p[..., :b] = target_prefix[..., :b].to(u.dtype)
            sc = torch.stack([core_logits[..., b].to(u.dtype),
                              nt_logits[..., b].to(u.dtype)], dim=-1)
            z = (u + self.prefix_proj(p) + self.bit_pos[b].view(1, 1, -1)
                 + self.scalar_proj(sc))
            feat = self.net(z)
            raw = (feat * self.gate_w[b].view(1, 1, -1)).sum(-1) + self.gate_b[b]
            gate = torch.sigmoid(raw)
            outs.append(core_logits[..., b] + gate * nt_logits[..., b])
        return torch.stack(outs, dim=-1)


# ---------------------------------------------------------------------------
# Unified symbiotic model: one module, one state dict, one output bit path
# ---------------------------------------------------------------------------
class BitFirstUnifiedLM(nn.Module):
    """One-weight bit-first unified LM with fresh NoTokenLM symbiotic feeder."""

    def __init__(self, core_config: Optional[dict] = None,
                 notokenlm_config: Optional[dict] = None,
                 fusion_hid: int = 128,
                 gate_bias: float = -2.0):
        super().__init__()
        core_config = dict(core_config or {})
        notokenlm_config = dict(notokenlm_config or {})
        self.config = dict(
            architecture="bitfirst_unified_gla_v2_symbiotic_fresh_notokenlm",
            core_config=core_config,
            notokenlm_config=notokenlm_config,
            fusion_hid=int(fusion_hid),
            gate_bias=float(gate_bias),
        )
        self.bit_core = BitFirstCore(**core_config)
        self.notokenlm = FreshNoTokenLM(**notokenlm_config)
        self.fusion = BitCoreGatedNoTokenFusion(
            int(self.bit_core.config["d_model"]),
            int(self.notokenlm.config["d_model"]),
            hid=int(fusion_hid), gate_bias=float(gate_bias))

    def forward_components(self, input_bits: torch.Tensor,
                           target_bits: torch.Tensor,
                           return_aux: bool = False):
        h_core, core_logits = self.bit_core.forward_hidden_bits(input_bits, target_bits)
        h_nt, nt_logits = self.notokenlm.forward_hidden_bits(input_bits, target_bits)
        final_logits = self.fusion(h_core, h_nt, target_bits, core_logits, nt_logits)
        if return_aux:
            return final_logits, {
                "core_logits": core_logits,
                "nt_logits": nt_logits,
                "h_core": h_core,
                "h_nt": h_nt,
            }
        return final_logits

    def forward_bits(self, input_bits: torch.Tensor,
                     target_bits: torch.Tensor) -> torch.Tensor:
        """Final unified conditional-bit logits (bit-first output).

        input_bits [B,T,8] observed byte bits up to position t; target_bits
        [B,T,8] next-byte targets.  Output bit b depends only on observed input
        prefix <= t and target prefix bits < b.
        """
        return self.forward_components(input_bits, target_bits)

    def forward_byte_segment(self, seg_bytes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bits = bytes_to_bits_torch(seg_bytes)
        return self.forward_bits(bits[:, :-1], bits[:, 1:]), bits[:, 1:]

    @torch.no_grad()
    def generate_bits(self, input_bits: torch.Tensor, max_new_bytes: int = 32,
                      greedy: bool = True, temperature: float = 0.8) -> torch.Tensor:
        """Autoregressive bit-first generation fed only by observed byte bits."""
        self.eval()
        dev = input_bits.device
        bits = input_bits.float()
        if bits.ndim == 2:
            bits = bits.unsqueeze(0)
        out_bits = []
        for _ in range(int(max_new_bytes)):
            hc = self.bit_core.encode_bits(bits)[:, -1:, :]
            hn = self.notokenlm.encode_bits(bits)[:, -1:, :]
            prefix = torch.zeros((bits.shape[0], 1, 8), device=dev, dtype=torch.float32)
            nxt = torch.zeros((bits.shape[0], 1, 8), device=dev, dtype=torch.float32)
            for b in range(8):
                cl = self.bit_core.bit_head.logits_step(hc, prefix)
                nl = self.notokenlm.bit_head.logits_step(hn, prefix)
                fl = self.fusion(hc, hn, prefix, cl, nl)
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
    """Initialize the single unified bit-first + fresh-NoTokenLM model from noise."""
    return BitFirstUnifiedLM(**config)


def param_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def param_breakdown(model: nn.Module) -> dict:
    breakd = {"total": param_count(model)}
    for name in ("bit_core", "notokenlm", "fusion"):
        mod = getattr(model, name, None)
        if mod is not None:
            breakd[name] = int(sum(p.numel() for p in mod.parameters()))
    return breakd


# ---------------------------------------------------------------------------
# Single-checkpoint schema (one symbiotic weight set, no canonical / external)
# ---------------------------------------------------------------------------
CHECKPOINT_FORMAT = "sscf-bitfirst-unified-v2"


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


def load_unified_checkpoint(path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unexpected checkpoint format: {payload.get('format')!r}")
    cfg = dict(payload["config"])
    model = BitFirstUnifiedLM(
        core_config=cfg.get("core_config"),
        notokenlm_config=cfg.get("notokenlm_config"),
        fusion_hid=int(cfg.get("fusion_hid", 128)),
        gate_bias=float(cfg.get("gate_bias", -2.0)),
    )
    model.load_state_dict(payload["weights"], strict=True)
    model.to(device)
    return model, dict(payload.get("meta") or {})


@torch.no_grad()
def evaluate_train_calib_bpb(model: nn.Module, calib_bytes: np.ndarray,
                             device="cuda") -> Tuple[float, list]:
    """Exact causal conditional-bit BPB on train_calib__0..3 (4 x 2048).

    The four contiguous segments form one causal stream.  Byte 0 has no
    in-window context and contributes the uniform 8-bit prior (matching the
    established full-byte-aligned calibration protocol); every later byte is
    scored causal-bit-by-bit from preceding bytes and target prefix bits < b.
    """
    was_training = model.training
    model.eval()
    try:
        arr = np.asarray(calib_bytes, dtype=np.uint8).reshape(-1)
        seg_bytes = int(arr.size // 4)
        stream = torch.from_numpy(arr.astype(np.int64))[None].to(device)
        bits = bytes_to_bits_torch(stream)
        logits = model.forward_bits(bits[:, :-1], bits[:, 1:]).float()
        y = bits[:, 1:].float()
        bce = F.binary_cross_entropy_with_logits(
            logits, y, reduction="none").sum(dim=-1)[0]  # [T-1] bits/byte
        # Byte 0: no preceding context -> uniform conditional bit prior (8 bits).
        first = torch.full((1,), 8.0, device=logits.device)
        losses = torch.cat([first, bce], dim=0).reshape(4, seg_bytes)
        mean_bpb = float(losses.mean().item())
        segments = [float(x) for x in losses.mean(dim=1).tolist()]
        return mean_bpb, segments
    finally:
        model.train(was_training)
