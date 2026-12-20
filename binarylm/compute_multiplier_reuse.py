"""Exact compute-multiplier primitives for the frozen SSCF unified system.

This module does not modify the canonical model or checkpoint.  It reuses the
frozen weights and representations through:
  * shared offset windows for all ten context hash signatures;
  * cumulative prefix mass for all eight conditional bit queries of a byte;
  * optional exact concurrent execution of the two independent wiki experts;
  * optional fused depthwise convolution / fused base output projection with
    explicitly measured bounded numerical differences.

Fork-parallel execution across independent streams is orchestrated by the
benchmark/audit entrypoint; workers share the loaded read-only model pages.
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from binarylm.sscf_unified import (
    BASE_HASH, MAX_OFF, SIGS, TABLE_ROWS, delta_rule_chunked,
)

CONTEXT_UNIQUE_OFFSETS = tuple(sorted({d for _, _, offs in SIGS for d in offs}))
_CONTEXT_WEIGHT_MATRIX = None


def _context_weight_matrix() -> np.ndarray:
    """[unique_offsets, signatures] coefficients modulo TABLE_ROWS."""
    global _CONTEXT_WEIGHT_MATRIX
    if _CONTEXT_WEIGHT_MATRIX is None:
        uidx = {d: i for i, d in enumerate(CONTEXT_UNIQUE_OFFSETS)}
        w = np.zeros((len(CONTEXT_UNIQUE_OFFSETS), len(SIGS)), dtype=np.int64)
        for si, (_, _, offs) in enumerate(SIGS):
            k = len(offs)
            for pos, d in enumerate(offs):
                w[uidx[d], si] = (
                    w[uidx[d], si] + pow(BASE_HASH, k - 1 - pos, TABLE_ROWS)
                ) % TABLE_ROWS
        _CONTEXT_WEIGHT_MATRIX = w
    return _CONTEXT_WEIGHT_MATRIX


def context_ids_from_shared_windows(x_prev: torch.Tensor, prefix=None):
    """Bit-identical context IDs using shared shifted offset windows.

    Canonical ``HashContextStream50M_v3.context_ids`` performs 47 shifted
    reads and 47 modular hash recurrences per token.  All signatures use only
    ten distinct offsets, so we materialize those shifted windows once and
    apply one modular linear combination per signature.  Modular linearity
    makes the result exactly equal to the canonical recurrence.
    """
    if x_prev.ndim != 2:
        raise ValueError("x_prev must have shape [B,L]")
    B, L = x_prev.shape
    if prefix is None:
        pad = F.pad(x_prev, (MAX_OFF, 0), value=0)
    else:
        pad = torch.cat((prefix.to(x_prev.dtype), x_prev), dim=1)
    values = torch.stack([
        pad[:, MAX_OFF - (d - 1): MAX_OFF - (d - 1) + L].to(torch.long) + 1
        for d in CONTEXT_UNIQUE_OFFSETS
    ], dim=1)  # [B, unique_offsets, L]
    weights = torch.from_numpy(_context_weight_matrix()).to(
        device=x_prev.device, dtype=torch.long
    )
    combined = torch.matmul(values.permute(0, 2, 1), weights) % TABLE_ROWS
    return [combined[:, :, i].contiguous() for i in range(len(SIGS))]


def vectorized_bit_logits_from_byte_probs(probs, seg_bytes, clip: float = 8.0,
                                          out_clip: float = 12.0) -> np.ndarray:
    """Bit logits from next-byte probabilities with shared prefix masses.

    Canonical ``byte_dist_to_bit_logits`` is called once per byte and re-sums
    contiguous probability slices 16 times.  Here one cumulative-mass row per
    byte serves all eight conditional prefixes.  Output is bit-identical to
    the canonical float32 loop in tests.
    """
    seg = np.asarray(seg_bytes, dtype=np.uint8).reshape(-1)
    T = len(seg)
    out = np.zeros((T, 8), dtype=np.float32)
    if T <= 1:
        return out.reshape(-1)
    p = np.asarray(probs, dtype=np.float32)
    if p.shape != (T - 1, 256):
        raise ValueError("probs must have shape [len(seg)-1, 256]")
    L = T - 1
    cdf = np.empty((L, 257), dtype=np.float64)
    cdf[:, 0] = 0.0
    np.cumsum(p.astype(np.float64), axis=1, out=cdf[:, 1:])
    bits = np.unpackbits(seg[1:, None], axis=1)
    prefix = np.zeros(L, dtype=np.int64)
    rows = np.arange(L)
    for b in range(8):
        width = 1 << (8 - b)
        lo = prefix * width
        mid = lo + (width >> 1)
        hi = lo + width
        m0 = cdf[rows, mid] - cdf[rows, lo]
        m1 = cdf[rows, hi] - cdf[rows, mid]
        p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9)
        p1 = np.minimum(1.0 - 1e-7, np.maximum(1e-7, p1))
        out[1:, b] = np.clip(np.log(p1 / (1.0 - p1)), -clip, clip).astype(np.float32)
        prefix = (prefix << 1) | bits[:, b].astype(np.int64)
    return np.clip(out.reshape(-1), -out_clip, out_clip)


def build_fused_conv_params(shared, delta):
    """Interleave two depthwise conv kernels for one grouped-conv invocation."""
    if int(shared.kernel) != int(delta.kernel):
        raise ValueError("wiki experts must share kernel width for conv fusion")
    D = shared.dw.shape[0]
    k = int(shared.kernel)
    if shared.dw.shape != (D, 1, k) or delta.dw.shape != (D, 1, k):
        raise ValueError("unexpected depthwise kernel shape")
    w = torch.stack([shared.dw[:, 0, :], delta.dw[:, 0, :]], dim=1).reshape(2 * D, 1, k)
    b = torch.stack([shared.dw_bias, delta.dw_bias], dim=1).reshape(2 * D)
    return w.contiguous(), b.contiguous()


def forward_fused_wiki_experts(x, shared, delta, fused_w, fused_b):
    """Run both wiki experts with one shared-input depthwise convolution."""
    B, L, D = x.shape
    k = int(shared.kernel)
    xt = F.pad(x.transpose(1, 2), (k - 1, 0))
    cv = F.conv1d(xt, fused_w, bias=fused_b, groups=D).transpose(1, 2)
    cv = cv.reshape(B, L, D, 2)
    out_shared, _ = shared.gru(x + cv[..., 0])
    out_delta, _ = delta.gru(x + cv[..., 1])
    return shared.head(shared.norm(out_shared)), delta.head(delta.norm(out_delta))


def build_fused_base_head(base):
    """Fold head(out) + mem_out(cat(out, reads)) into one Linear(H+M,256)."""
    if base.mem_out.bias is None or base.head.bias is None:
        raise ValueError("fused base head expects biases on both projections")
    w = base.mem_out.weight.clone()
    h = base.head.weight.shape[1]
    w[:, :h] = w[:, :h] + base.head.weight
    b = base.mem_out.bias + base.head.bias
    return w.contiguous(), b.contiguous()


class ComputeMultiplierEngine:
    """Reuse engine wrapping an unchanged SSCFUnifiedSystem instance.

    ``wiki_bit_logits_single`` is bit-identical to the canonical path when
    ``fuse_wiki_conv`` and ``fuse_base_head`` are false.  The optional fused
    modes trade a measured small floating-point difference for fewer kernel
    launches and input reads.
    """

    def __init__(self, system, *, fuse_wiki_conv: bool = False,
                 fuse_base_head: bool = False,
                 parallel_wiki_experts: bool = False):
        self.system = system
        self.base = system.base
        self.wiki_shared = system.wiki_shared
        self.wiki_delta = system.wiki_delta
        self.fuse_wiki_conv = bool(fuse_wiki_conv)
        self.fuse_base_head = bool(fuse_base_head)
        self.parallel_wiki_experts = bool(parallel_wiki_experts)
        self._fused_conv = (
            build_fused_conv_params(self.wiki_shared, self.wiki_delta)
            if self.fuse_wiki_conv else None
        )
        self._fused_head = (
            build_fused_base_head(self.base) if self.fuse_base_head else None
        )
        self._executor = (
            ThreadPoolExecutor(max_workers=2) if self.parallel_wiki_experts else None
        )

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def context_ids(self, x_prev, prefix=None):
        return context_ids_from_shared_windows(x_prev, prefix=prefix)

    @torch.no_grad()
    def _base_forward(self, x_prev):
        base = self.base
        ids = self.context_ids(x_prev)
        embs = [tab(idx) for tab, idx in zip(base.tables, ids)]
        embs.append(base.byte_emb(x_prev))
        inp = torch.cat(embs, dim=-1)
        out, _ = base.gru(inp)
        q = F.normalize(base.q_proj(out), dim=-1)
        k = F.normalize(base.k_proj(out), dim=-1)
        v = base.v_proj(out)
        decay = 0.90 + 0.098 * torch.sigmoid(base.mem_decay)
        beta = torch.sigmoid(base.mem_beta)
        reads, _ = delta_rule_chunked(q, k, v, decay, beta, None, chunk=base.chunk)
        hf = torch.cat((out, reads), dim=-1)
        if self._fused_head is not None:
            w, b = self._fused_head
            logits = F.linear(hf, w, b)
        else:
            logits = base.head(out) + base.mem_out(hf)
        return logits, hf

    def _wiki_outputs(self, hf):
        x = hf.float()
        if self._fused_conv is not None:
            return forward_fused_wiki_experts(
                x, self.wiki_shared, self.wiki_delta, *self._fused_conv
            )
        if self._executor is not None:
            a = self._executor.submit(self.wiki_shared, x)
            b = self._executor.submit(self.wiki_delta, x)
            return a.result(), b.result()
        return self.wiki_shared(x), self.wiki_delta(x)

    @torch.no_grad()
    def wiki_bit_logits_single(self, segment_bytes, *, return_hidden: bool = False):
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        if T <= 1:
            bits = np.zeros(T * 8, dtype=np.float32)
            return (bits, None) if return_hidden else bits
        x = torch.from_numpy(seg.astype(np.int64))[None].to(self.base.byte_emb.weight.device)
        logits, hf = self._base_forward(x[:, :-1])
        ws, wd = self._wiki_outputs(hf)
        probs = torch.softmax((logits.float() + ws + wd)[0], dim=-1).cpu().numpy()
        bits = vectorized_bit_logits_from_byte_probs(probs, seg, clip=8.0, out_clip=12.0)
        if return_hidden:
            return bits, hf[0].detach().cpu().numpy()
        return bits


def estimate_dominant_gemm_flops(T: int) -> dict:
    """Analytic dominant GEMM FLOPs for one 256-byte-vocab segment pass."""
    L = max(0, T - 1)
    H, E, D = 544, 34, 10
    inp = E * D + D
    base_gru = 0
    cur = inp
    for _ in range(3):
        base_gru += 6 * H * (cur + H) * L
        cur = H
    base_proj = 2 * L * (3 * H * 64)
    base_out = 2 * L * (H * 256 + (H + 64) * 256)
    wiki_gru = 2 * (6 * 128 * (608 + 128) * L)
    wiki_conv = 2 * (608 * 5 * L)
    wiki_heads = 2 * (2 * 128 * 256 * L)
    total = base_gru + base_proj + base_out + wiki_gru + wiki_conv + wiki_heads
    return {
        "base_gru": int(base_gru), "base_proj": int(base_proj),
        "base_heads": int(base_out), "wiki_gru": int(wiki_gru),
        "wiki_conv": int(wiki_conv), "wiki_heads": int(wiki_heads),
        "total": int(total), "tokens": int(L), "flops_per_token": float(total / max(1, L)),
    }


def estimate_stage_bytes(T: int, n_segments: int) -> dict:
    """Transparent tensor-traffic model for reusable stages (not HW counters)."""
    L = max(0, T - 1)
    tokens = L * n_segments
    # Bit-prefix sums: canonical reads 510 float64 values per byte; vectorized
    # reads 256 float32 probabilities, writes/reads a 257-float64 CDF, and
    # gathers 32 CDF values per byte.
    bit_reads_baseline = L * 510 * 8 * n_segments
    bit_reads_reuse = L * (256 * 4 + 257 * 8 + 32 * 8) * n_segments + L * 8 * 8 * n_segments
    bit_writes_reuse = L * (257 * 8 + 8 * 4) * n_segments
    # Context windows: 47 shifted int64 reads/position canonical vs 10 shared.
    ctx_baseline = tokens * 47 * 8
    ctx_reuse = tokens * (10 * 8 + 10 * 8)  # 10 shared window reads + 10 written IDs
    # Embedding rows per position across 10 tables + byte table.
    emb_baseline = tokens * 11 * 34 * 4
    # Wiki conv input reuse: two independent pad/transpose+conv passes vs one.
    hf_bytes = L * 608 * 4
    wiki_conv_baseline = n_segments * (2 * (hf_bytes + hf_bytes) + 2 * hf_bytes)
    wiki_conv_reuse = n_segments * (hf_bytes + hf_bytes + 2 * hf_bytes)
    return {
        "bit_logits_reads_baseline": int(bit_reads_baseline),
        "bit_logits_reads_reuse": int(bit_reads_reuse),
        "bit_logits_writes_reuse": int(bit_writes_reuse),
        "context_hash_reads_baseline": int(ctx_baseline),
        "context_hash_reads_reuse": int(ctx_reuse),
        "embedding_gather_bytes_baseline": int(emb_baseline),
        "wiki_conv_bytes_baseline": int(wiki_conv_baseline),
        "wiki_conv_bytes_reuse": int(wiki_conv_reuse),
    }
