"""SSCF Unified System v1 — Multi-timescale G4 Bayesian field-router over frozen HashContextStream50M_v3.

Two-file deliverable:
  1) sscf_unified.py   (this file — self-contained model + feature contract + router + CLI)
  2) sscf_unified.pt   (compact unified checkpoint: M3 warm-residual weights, wiki Hybrid adapter
                        weights, router config, feature/layout metadata and frozen-trunk SHA256)

The frozen neural trunk (bytectx50m_v3c.pt) is an immutable incumbent artifact referenced by
SHA256 in the checkpoint; it is validated on load. Optional fat checkpoints can embed the base
state_dict via `make-checkpoint --include-base` (not the committed compact checkpoint).

Architecture (production winner):
  frozen HashContextStream50M_v3 (50,032,258 params)
    + raw static warm M3 residual expert: zbase + [X, rawn] @ m3_warm_w
    + gated online AdaGrad M3 expert (lr=0.02, mask = (ex>=12)|(rss>0.05))
    + base expert zbase
    + wiki-trained HybridExpert (causal depthwise conv k=5 + GRU-128 + head) as optional 4th expert
    -> causal multi-timescale normalized Bayesian bit router:
         sub-routers (alpha,gamma) = (0.25,1.0), (0.15,0.995), (0.35,0.98)
         priors [1,0,0,0.5]; top-level Bayesian router alpha=0.2, gamma=1.0
Validated four-panel gates (2KB panels):
  wiki_valid_clean 1.2109 | wiki_valid_noise 2.4936 | dev_clean 2.3434 | dev_noise 3.0637

Feature contract:
  X: [T,132] float32, rawn: [T,50] float32 (same calibrated standardization as m2_data.npz);
  concatenated feature matrix [X, rawn] dim 182; zbase [T] float32 bit logits; y [T] bit labels.
  Bit order per byte is MSB-first (np.unpackbits on uint8 bytes). Evidence mask:
  g = (ex >= 12) | (rss > 0.05), where ex [T] and rss [T] come from the M3 feature bundle.
  For raw byte segments, wiki-adapter bit logits are computed causally by this module;
  the symbolic M3 features (X/rawn/zbase/ex/rss) come from the cached M3 feature pipeline.

Minimal usage:
  from sscf_unified import SSCFUnifiedSystem
  sysm = SSCFUnifiedSystem("sscf_unified.pt", base_checkpoint="bytectx50m_v3c.pt")
  # Full validation from cached m2_data.npz + raw wiki/dev files:
  print(sysm.score_m2_bundle("m2_data.npz", raw_files={...}))
CLI:
  python sscf_unified.py self-test --checkpoint sscf_unified.pt --m2-data m2_data.npz \
      --wiki-train wiki.train.raw --wiki-valid wiki.valid.raw --dev-file dev.txt
  python sscf_unified.py make-checkpoint --base bytectx50m_v3c.pt --m3-warm-w m3_warm_w.npy \
      --wiki-adapter public_moa_wiki_hybrid.pt --out sscf_unified.pt [--include-base]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------------------------
# Frozen HashContextStream50M_v3 trunk (self-contained copy sufficient to load bytectx50m_v3c.pt)
# ----------------------------------------------------------------------------------------------
TABLE_ROWS = 131072
DIM = 34
SIGS = [
    ("e1", "exact", (1,)),
    ("e2", "exact", (1, 2)),
    ("e3", "exact", (1, 2, 3)),
    ("e4", "exact", (1, 2, 3, 4)),
    ("e5", "exact", (1, 2, 3, 4, 5)),
    ("e6", "exact", (1, 2, 3, 4, 5, 6)),
    ("e8", "exact", (1, 2, 3, 4, 5, 6, 7, 8)),
    ("e10", "exact", (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)),
    ("sA", "sparse", (1, 2, 4, 8)),
    ("sB", "sparse", (1, 3, 5, 7)),
]
MAX_OFF = 12
BASE_HASH = 1000003
HIDDEN = 544
LAYERS = 3
CAL_OFFSET = 140000000
CAL_BITS = 65536


def delta_rule_chunked(q, k, v, decay, beta, S, chunk=64, detach_state=False):
    """Exact solve-free chunkwise-parallel gated delta rule (streaming state S).

    ``detach_state=True`` applies truncated BPTT at chunk boundaries: the
    forward math is identical, but recurrent state gradients do not propagate
    across chunks.  This keeps long-context joint training numerically stable
    without changing inference behavior.
    """
    B, L, d = q.shape
    out_dtype = q.dtype
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        Sf = torch.zeros((B, d, d), device=q.device, dtype=torch.float32) if S is None else S.float()
        qf, kf, vf = q.float(), k.float(), v.float()
        df = decay.float() if torch.is_tensor(decay) else torch.tensor(decay, device=q.device, dtype=torch.float32)
        bf = beta.float() if torch.is_tensor(beta) else torch.tensor(beta, device=q.device, dtype=torch.float32)
        outs = []
        # Precompute the small causal decay/mask matrices once per chunk length
        # instead of rebuilding them for every chunk (typically 32x per forward).
        chunk_cache = {}
        i = 0
        while i < L:
            j = min(i + chunk, L)
            n = j - i
            cached = chunk_cache.get(n)
            if cached is None:
                idx = torch.arange(n, device=q.device)
                diff = idx[:, None] - idx[None, :] - 1
                P = torch.where(diff >= 0, df.pow(diff.clamp(min=0).float()),
                                torch.zeros((n, n), device=q.device, dtype=torch.float32))
                alphas = df.pow(idx.float())
                f = df.pow(torch.arange(n - 1, -1, -1, device=q.device).float())
                cached = (P, alphas[None, :, None], f[None, None, :], df ** n)
                chunk_cache[n] = cached
            P, alphas_b, f_b, dfn = cached
            qc = qf[:, i:j]; kc = kf[:, i:j]; vc = vf[:, i:j]
            A = bf * torch.tril(torch.bmm(kc, kc.transpose(1, 2)) * P, -1)
            KS = torch.bmm(kc, Sf)
            rhs = bf * (vc - alphas_b * KS)
            U = rhs - torch.bmm(A, rhs)
            Ap = torch.bmm(A, A)
            kpower = 2
            while kpower < n:
                U = U + torch.bmm(Ap, U)
                kpower <<= 1
                if kpower < n:
                    Ap = torch.bmm(Ap, Ap)
            QS = torch.bmm(qc, Sf)
            Bm = torch.tril(torch.bmm(qc, kc.transpose(1, 2)) * P, -1)
            R = alphas_b * QS + torch.bmm(Bm, U)
            outs.append(R.to(out_dtype))
            Sf = dfn * Sf + torch.bmm(kc.transpose(1, 2) * f_b, U)
            if detach_state:
                Sf = Sf.detach()
            i = j
        return torch.cat(outs, dim=1), Sf


class HashContextStream50M_v3(nn.Module):
    def __init__(self, chunk=64):
        super().__init__()
        self.chunk = chunk
        self.tables = nn.ModuleList([nn.Embedding(TABLE_ROWS, DIM) for _ in SIGS])
        for t in self.tables:
            nn.init.normal_(t.weight, 0.0, 0.02)
        self.byte_emb = nn.Embedding(256, DIM)
        nn.init.normal_(self.byte_emb.weight, 0.0, 0.02)
        in_dim = len(SIGS) * DIM + DIM
        self.gru = nn.GRU(in_dim, HIDDEN, num_layers=LAYERS, batch_first=True, dropout=0.0)
        self.head = nn.Linear(HIDDEN, 256)
        self.mem_dim = 64
        self.q_proj = nn.Linear(HIDDEN, self.mem_dim, bias=False)
        self.k_proj = nn.Linear(HIDDEN, self.mem_dim, bias=False)
        self.v_proj = nn.Linear(HIDDEN, self.mem_dim, bias=False)
        self.mem_out = nn.Linear(HIDDEN + self.mem_dim, 256)
        nn.init.zeros_(self.mem_out.weight)
        nn.init.zeros_(self.mem_out.bias)
        self.mem_decay = nn.Parameter(torch.zeros(()))
        self.mem_beta = nn.Parameter(torch.tensor(-1.0))

    def context_ids(self, x_prev, prefix=None):
        B, L = x_prev.shape
        if prefix is None:
            pad = F.pad(x_prev, (MAX_OFF, 0), value=0)
        else:
            pad = torch.cat((prefix.to(x_prev.dtype), x_prev), dim=1)
        ids = []
        for _, _, offs in SIGS:
            h = torch.zeros((B, L), dtype=torch.long, device=x_prev.device)
            for d in offs:
                start = MAX_OFF - (d - 1)
                seg = pad[:, start:start + L]
                h = (h * BASE_HASH + seg.to(torch.long) + 1) % TABLE_ROWS
            ids.append(h)
        return ids

    def forward(self, x_prev, state=None, detach_state=False):
        logits, _, state = self.forward_hidden(x_prev, state, detach_state=detach_state)
        return logits, state

    def forward_hidden(self, x_prev, state=None, detach_state=False):
        hidden, prefix, mems = (None, None, None) if state is None else state
        ids = self.context_ids(x_prev, prefix)
        embs = [tab(idx) for tab, idx in zip(self.tables, ids)]
        embs.append(self.byte_emb(x_prev))
        inp = torch.cat(embs, dim=-1)
        out, hidden = self.gru(inp, hidden)
        base = x_prev.new_zeros((x_prev.shape[0], MAX_OFF)) if prefix is None else prefix
        full = torch.cat((base.to(x_prev.dtype), x_prev), dim=1)
        new_prefix = full[:, -MAX_OFF:]
        q = F.normalize(self.q_proj(out), dim=-1)
        k = F.normalize(self.k_proj(out), dim=-1)
        v = self.v_proj(out)
        decay = 0.90 + 0.098 * torch.sigmoid(self.mem_decay)
        beta = torch.sigmoid(self.mem_beta)
        reads, S = delta_rule_chunked(q, k, v, decay, beta, mems, chunk=self.chunk,
                                      detach_state=detach_state)
        logits = self.head(out) + self.mem_out(torch.cat((out, reads), dim=-1))
        hf = torch.cat((out, reads), dim=-1)
        return logits, hf, (hidden, new_prefix, S)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def _rope_cache(seq_len: int, head_dim: int, device, base: float = 10000.0, dtype=torch.float32):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    ang = t[:, None] * inv[None, :]
    return torch.cos(ang).to(dtype), torch.sin(ang).to(dtype)


def _apply_rope(x, cos, sin):
    # x [B,H,T,hd], cos/sin [T, hd/2]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c = cos[None, None, :, :].to(x.dtype)
    s = sin[None, None, :, :].to(x.dtype)
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class CausalByteTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_mult: int = 4, rope_base: float = 10000.0):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.rope_base = float(rope_base)
        self.n1 = RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        hidden = int(round(d_model * mlp_mult))
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        h = self.n1(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(att)
        h2 = self.n2(x)
        x = x + self.down_proj(F.silu(self.up_proj(h2)))
        return x


class CausalByteTransformer(nn.Module):
    """Fresh dense causal byte-level transformer for the 50M canonical slot.

    Interface matches HashContextStream50M_v3.forward_hidden: returns
    (logits [B,L,256], hidden [B,L,d_model], state).  Logits at position k
    predict the byte following input byte k.  No state is needed for the
    prefix-based stream context path (canonical_state_carry stays disabled).
    """

    def __init__(self, d_model: int = 640, n_layers: int = 10, n_heads: int = 10,
                 mlp_mult: int = 4, dropout: float = 0.0, rope_base: float = 10000.0,
                 max_len: int = 8192):
        super().__init__()
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.max_len = int(max_len)
        self.dropout = float(dropout)
        self.gradient_checkpointing = False
        self.tok_emb = nn.Embedding(256, self.d_model)
        nn.init.normal_(self.tok_emb.weight, 0.0, 0.02)
        self.blocks = nn.ModuleList([
            CausalByteTransformerBlock(self.d_model, self.n_heads, mlp_mult, rope_base)
            for _ in range(self.n_layers)
        ])
        self.norm_f = RMSNorm(self.d_model)
        self.head = nn.Linear(self.d_model, 256, bias=False)
        # GPT-2-style residual scaling on output projections
        std = 0.02 / math.sqrt(max(1, 2 * self.n_layers))
        for blk in self.blocks:
            nn.init.normal_(blk.o_proj.weight, 0.0, std)
            nn.init.normal_(blk.down_proj.weight, 0.0, std)
        nn.init.normal_(self.head.weight, 0.0, 0.02)

    def forward_hidden(self, x_prev, state=None, detach_state=False):
        B, L = x_prev.shape
        if L > self.max_len:
            # Keep positional cache bounded; evaluation contexts stay <= ~3.1k.
            raise ValueError(f"sequence length {L} exceeds transformer max_len {self.max_len}")
        h = self.tok_emb(x_prev)
        if self.dropout > 0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        cos, sin = _rope_cache(L, self.d_model // self.n_heads, x_prev.device, 10000.0, dtype=h.dtype)
        for blk in self.blocks:
            if self.training and self.gradient_checkpointing:
                h = torch.utils.checkpoint.checkpoint(blk, h, cos, sin, use_reentrant=False)
            else:
                h = blk(h, cos, sin)
        h = self.norm_f(h)
        logits = self.head(h)
        return logits, h, None

    def forward(self, x_prev, state=None, detach_state=False):
        logits, h, st = self.forward_hidden(x_prev, state=state, detach_state=detach_state)
        return logits, st


class HybridExpert(nn.Module):
    """Causal wiki adapter expert: depthwise conv k=5 over hidden history + GRU-128 + head."""
    def __init__(self, Din=608, hidden=128, kernel=5):
        super().__init__()
        self.kernel = kernel
        self.dw = nn.Parameter(torch.randn(Din, 1, kernel) * 0.02)
        self.dw_bias = nn.Parameter(torch.zeros(Din))
        self.gru = nn.GRU(Din, hidden, num_layers=1, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 256)
        nn.init.normal_(self.head.weight, 0.0, 1e-3)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):  # x [B,L,D]
        xt = F.pad(x.transpose(1, 2), (self.kernel - 1, 0))
        cv = F.conv1d(xt, self.dw, bias=self.dw_bias, groups=x.shape[-1])
        out, _ = self.gru(x + cv.transpose(1, 2))
        return self.head(self.norm(out))


# ----------------------------------------------------------------------------------------------
# Embedded C kernels (online AdaGrad feature adapter + normalized causal Bayesian router)
# ----------------------------------------------------------------------------------------------
_C_SOURCE = r'''
#include <math.h>
#include <stdlib.h>
#include <string.h>

void online_mix(const float* X, int T, int D, const float* y, const float* zbase,
                const int* ctx, int nctx, float lr, float lrc, float eps, float l2,
                const float* initw, const float* mask, float* outz) {
    float* wg = (float*)calloc(D, sizeof(float));
    if (initw) for (int d = 0; d < D; d++) wg[d] = initw[d];
    float* ag = (float*)malloc(D * sizeof(float));
    for (int d = 0; d < D; d++) ag[d] = eps;
    for (int t = 0; t < T; t++) {
        if (mask && mask[t] <= 0.5f) { outz[t] = zbase[t]; continue; }
        const float* x = X + (size_t)t * D;
        float delta = 0.0f;
        for (int d = 0; d < D; d++) delta += wg[d] * x[d];
        float z = zbase[t] + delta;
        if (z > 20.0f) z = 20.0f; else if (z < -20.0f) z = -20.0f;
        outz[t] = z;
        float p = 1.0f / (1.0f + expf(-z));
        float err = y[t] - p;
        for (int d = 0; d < D; d++) {
            float v = x[d];
            ag[d] += v * v;
            wg[d] += lr * err * v / sqrtf(ag[d]);
            if (l2 > 0.0f) wg[d] -= lr * l2 * wg[d];
        }
    }
    free(wg); free(ag);
}

static void bayes_norm_logw(double* lw, int E) {
    double m = lw[0];
    for (int e = 1; e < E; e++) if (lw[e] > m) m = lw[e];
    double s = 0.0;
    for (int e = 0; e < E; e++) s += exp2(lw[e] - m);
    double logsum = m + log2(s);
    for (int e = 0; e < E; e++) lw[e] -= logsum;
}

void bayes_mix(const float* z, int E, int T, const float* y, float alpha, float gamma,
               const float* init_bias, float* outz) {
    if (E <= 0 || T <= 0) return;
    double* lw = (double*)malloc((size_t)E * sizeof(double));
    double* pe = (double*)malloc((size_t)E * sizeof(double));
    for (int e = 0; e < E; e++) lw[e] = init_bias ? (double)init_bias[e] : 0.0;
    bayes_norm_logw(lw, E);
    const double INV_LN2 = 1.4426950408889634074;
    for (int t = 0; t < T; t++) {
        double pmix = 0.0;
        for (int e = 0; e < E; e++) {
            float ze = z[(size_t)e * T + t];
            if (ze > 30.0f) ze = 30.0f; else if (ze < -30.0f) ze = -30.0f;
            double p = 1.0 / (1.0 + exp(-(double)ze));
            pe[e] = p;
            pmix += exp2(lw[e]) * p;
        }
        if (pmix < 1e-9) pmix = 1e-9;
        if (pmix > 1.0 - 1e-9) pmix = 1.0 - 1e-9;
        outz[t] = (float)log(pmix / (1.0 - pmix));
        double yt = y[t] > 0.5f ? 1.0 : 0.0;
        for (int e = 0; e < E; e++) {
            double pt = yt > 0.5 ? pe[e] : (1.0 - pe[e]);
            if (pt < 1e-12) pt = 1e-12;
            lw[e] += (double)alpha * log(pt) * INV_LN2;
        }
        bayes_norm_logw(lw, E);
        if (gamma < 1.0f) {
            for (int e = 0; e < E; e++) lw[e] *= (double)gamma;
            bayes_norm_logw(lw, E);
        }
    }
    free(lw); free(pe);
}
'''

_KERNEL_LIB = None


def _get_kernels():
    global _KERNEL_LIB
    if _KERNEL_LIB is not None:
        return _KERNEL_LIB
    import ctypes
    tmp = Path(tempfile.mkdtemp(prefix="sscf_unified_"))
    src = tmp / "kernels.c"
    so = tmp / "kernels.so"
    src.write_text(_C_SOURCE)
    built = False
    for cc in ("gcc", "clang", "cc"):
        try:
            subprocess.run([cc, "-O3", "-shared", "-fPIC", str(src), "-o", str(so), "-lm"],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            built = True
            break
        except Exception:
            continue
    if built:
        lib = ctypes.CDLL(str(so))
        lib.online_mix.restype = None
        lib.online_mix.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.bayes_mix.restype = None
        lib.bayes_mix.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                  ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]
        _KERNEL_LIB = ("c", lib)
    else:
        _KERNEL_LIB = ("py", None)
    return _KERNEL_LIB


def online_mix_adapt(X, y, zbase, mask, w_init, lr=0.02, eps=0.01):
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.ascontiguousarray(y, dtype=np.float32)
    zbase = np.ascontiguousarray(zbase, dtype=np.float32)
    mask = np.ascontiguousarray(mask, dtype=np.float32)
    w_init = np.ascontiguousarray(w_init, dtype=np.float32)
    T, D = X.shape
    out = np.zeros(T, dtype=np.float32)
    kind, lib = _get_kernels()
    if kind == "c":
        import ctypes
        ctx = np.zeros(T, dtype=np.int32)
        lib.online_mix(ctypes.c_void_p(X.ctypes.data), T, D, ctypes.c_void_p(y.ctypes.data),
                       ctypes.c_void_p(zbase.ctypes.data), ctypes.c_void_p(ctx.ctypes.data), 1,
                       float(lr), 0.0, float(eps), 0.0, ctypes.c_void_p(w_init.ctypes.data),
                       ctypes.c_void_p(mask.ctypes.data), ctypes.c_void_p(out.ctypes.data))
        return out
    w = w_init.astype(np.float64).copy()
    ag = np.full(D, eps, dtype=np.float64)
    for t in range(T):
        if mask[t] <= 0.5:
            out[t] = zbase[t]; continue
        delta = float(w @ X[t])
        z = float(np.clip(zbase[t] + delta, -20, 20))
        out[t] = z
        p = 1.0 / (1.0 + math.exp(-z))
        err = float(y[t]) - p
        x = X[t]
        ag += x * x
        w += lr * err * x / np.sqrt(ag)
    return out


_CORPUS_MEMORY_CXX = r'''
#include <vector>
#include <unordered_map>
#include <fstream>
#include <string>
#include <sstream>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstddef>
using namespace std;
using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;
extern "C" int sscf_corpus_context_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries,
    int n_orders, const int* orders,
    int n_alphas, const double* alphas,
    float* out_bits, int* out_meta) {
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<uint8_t> corpus(clen);
    fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    vector<uint8_t> calib(queries, queries + (size_t)N * T);
    long long NB = (long long)N * T;
    vector<vector<float>> probs(n_alphas, vector<float>((size_t)NB * 256, 1.0f / 256.0f));
    vector<int32_t> meta((size_t)NB, 0);
    vector<uint64_t> pow257(256); pow257[0] = 1;
    for (int i = 1; i < 256; i++) pow257[i] = pow257[i-1] * 257ULL;
    long long limit = clen - holdout;
    struct OrderData {
        int L = 0, nk = 0;
        vector<int> qid;
        vector<uint32_t> counts;
        vector<int> tot, dist;
    };
    vector<OrderData> OD(n_orders);
    #pragma omp parallel for schedule(dynamic)
    for (int oi = 0; oi < n_orders; oi++) {
        int L = orders[oi];
        OrderData od; od.L = L;
        if (L <= 0 || L >= T) { OD[oi] = std::move(od); continue; }
        od.qid.assign((size_t)NB, -1);
        unordered_map<uint64_t, int> mp; mp.reserve((size_t)N * (T - L) + 10);
        for (int b = 0; b < N; b++) {
            uint64_t h = 0; const uint8_t* s = &calib[(size_t)b * T];
            for (int i = 0; i < L; i++) h = h * 257ULL + s[i];
            for (int i = L; i < T; i++) {
                auto it = mp.find(h); int id;
                if (it == mp.end()) { id = (int)mp.size(); mp.emplace(h, id); } else id = it->second;
                od.qid[(size_t)b * T + i] = id;
                if (i + 1 < T) h = (h - (uint64_t)s[i-L] * pow257[L-1]) * 257ULL + s[i];
            }
        }
        int nk = (int)mp.size(); od.nk = nk;
        if (nk > 0) {
            const uint32_t BM = (1u << 23);
            vector<uint64_t> bloom((BM + 63) / 64, 0);
            auto bh = [&](uint64_t x) { return (uint32_t)((x ^ (x >> 33) ^ (x >> 17)) * 0x9E3779B97F4A7C15ULL & (BM - 1)); };
            for (auto &kv : mp) { uint32_t x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
            od.counts.assign((size_t)nk * 256, 0);
            if (limit > L) {
                uint64_t h = 0; for (int i = 0; i < L; i++) h = h * 257ULL + corpus[i];
                for (long long pos = L; pos < limit; pos++) {
                    bool bad = (pos >= ex_lo && (pos - L) < ex_hi);
                    if (!bad) {
                        uint32_t x = bh(h);
                        if (bloom[x >> 6] & (1ULL << (x & 63))) {
                            auto it = mp.find(h);
                            if (it != mp.end()) od.counts[(size_t)it->second * 256 + corpus[pos]]++;
                        }
                    }
                    if (pos + 1 < limit) h = (h - (uint64_t)corpus[pos-L] * pow257[L-1]) * 257ULL + corpus[pos];
                }
            }
            od.tot.assign(nk, 0); od.dist.assign(nk, 0);
            for (int id = 0; id < nk; id++) {
                uint32_t* cnt = &od.counts[(size_t)id * 256];
                uint32_t tot = 0; int dist = 0;
                for (int k = 0; k < 256; k++) { tot += cnt[k]; if (cnt[k]) dist++; }
                od.tot[id] = (int)tot; od.dist[id] = dist;
            }
        }
        OD[oi] = std::move(od);
    }
    for (int oi = 0; oi < n_orders; oi++) {
        OrderData& od = OD[oi];
        int L = od.L; if (od.nk == 0) continue;
        for (long long idx = 0; idx < NB; idx++) {
            int id = od.qid[idx]; if (id < 0) continue;
            uint32_t* cnt = &od.counts[(size_t)id * 256];
            uint32_t tot = (uint32_t)od.tot[id]; if (tot == 0) continue;
            int dist = od.dist[id];
            for (int c = 0; c < n_alphas; c++) {
                float* p = &probs[c][idx * 256];
                double al = alphas[c] < 0.0 ? (-alphas[c]) * (double)dist : alphas[c];
                double inv = 1.0 / ((double)tot + al);
                for (int v = 0; v < 256; v++) p[v] = (float)(((double)cnt[v] + al * (double)p[v]) * inv);
            }
            uint32_t cval = tot > 0xffffff ? 0xffffff : tot;
            meta[idx] = (int32_t)((L << 24) | cval);
        }
    }
    size_t ob = 0;
    for (int c = 0; c < n_alphas; c++) {
        for (int b = 0; b < N; b++) {
            for (int i = 0; i < T; i++) {
                size_t idx = (size_t)b * T + i;
                if (i == 0) { for (int bit = 0; bit < 8; bit++) out_bits[ob + idx*8 + bit] = 0.0f; continue; }
                const float* p = &probs[c][idx * 256];
                double cs[257]; cs[0] = 0; for (int v = 0; v < 256; v++) cs[v+1] = cs[v] + (double)p[v];
                int y = calib[idx]; int pfx = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int width = 1 << (8 - bit); int lo = pfx * width; int mid = lo + (width >> 1); int hi = lo + width;
                    double m0 = cs[mid] - cs[lo], m1 = cs[hi] - cs[mid];
                    double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                    if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1 - 1e-7) p1 = 1 - 1e-7;
                    double full = log(p1 / (1 - p1)); if (full < -8) full = -8; if (full > 8) full = 8;
                    out_bits[ob + idx * 8 + bit] = (float)full;
                    pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
                }
            }
        }
        ob += (size_t)NB * 8;
    }
    for (long long i = 0; i < NB; i++) out_meta[i] = meta[i];
    return 0;
}

static inline bool sscf_is_bnd(unsigned char c) {
    return c==' '||c=='\n'||c=='\r'||c=='\t'||c=='.'||c==','||c==';'||c==':'||c=='!'||c=='?'||c=='('||c==')'||c=='['||c==']'||c=='{'||c=='}'||c=='<'||c=='>'||c=='"';
}
static inline uint64_t sscf_hash_range(const uint8_t* s, int a, int b) {
    uint64_t h = 0; for (int i = a; i < b; i++) h = h * 257ULL + (uint64_t)s[i] + 1ULL; return h;
}
extern "C" int sscf_corpus_word_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries, int K,
    int n_betas, const double* betas, float* out_bits, int* out_meta) {
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<uint8_t> corpus(clen); fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    vector<uint8_t> calib(queries, queries + (size_t)N * T);
    long long NB = (long long)N * T;
    unordered_map<uint64_t, int> mp; mp.reserve((size_t)N * T + 10);
    vector<int> qid((size_t)NB, -1);
    vector<uint8_t> q_lens((size_t)NB, 0);
    for (int b = 0; b < N; b++) {
        const uint8_t* s = &calib[(size_t)b * T];
        for (int i = 1; i < T; i++) {
            int a = i;
            while (a > 0 && i - a < K && !sscf_is_bnd(s[a-1])) a--;
            if (a == i) continue;
            uint64_t h = sscf_hash_range(s, a, i);
            auto it = mp.find(h); int id;
            if (it == mp.end()) { id = (int)mp.size(); mp.emplace(h, id); } else id = it->second;
            qid[(size_t)b * T + i] = id;
            q_lens[(size_t)b * T + i] = (uint8_t)min(K, i - a);
        }
    }
    int nk = (int)mp.size();
    if (nk == 0) return 3;
    const uint32_t BM = (1u << 23); vector<uint64_t> bloom((BM + 63) / 64, 0);
    auto bh = [&](uint64_t x) { return (uint32_t)((x ^ (x >> 33) ^ (x >> 17)) * 0x9E3779B97F4A7C15ULL & (BM - 1)); };
    for (auto &kv : mp) { uint32_t x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
    vector<uint32_t> counts((size_t)nk * 256, 0);
    long long limit = clen - holdout;
    long long word_start = 0;
    for (long long pos = 0; pos < limit; pos++) {
        int a = (int)max<long long>(word_start, pos - K);
        if (a < (int)pos) {
            bool bad = (pos >= ex_lo && word_start < ex_hi) || (word_start >= ex_lo && word_start < ex_hi);
            if (!bad) {
                uint64_t h = sscf_hash_range(corpus.data(), a, (int)pos);
                uint32_t x = bh(h);
                if (bloom[x >> 6] & (1ULL << (x & 63))) {
                    auto it = mp.find(h);
                    if (it != mp.end()) counts[(size_t)it->second * 256 + corpus[pos]]++;
                }
            }
        }
        if (sscf_is_bnd(corpus[pos])) word_start = pos + 1;
    }
    vector<int32_t> meta((size_t)NB, 0);
    for (int b = 0; b < N; b++) {
        for (int i = 1; i < T; i++) {
            int id = qid[(size_t)b * T + i]; if (id < 0) continue;
            uint32_t* cnt = &counts[(size_t)id * 256];
            uint32_t tot = 0; for (int k = 0; k < 256; k++) tot += cnt[k];
            if (tot == 0) continue;
            uint64_t cum[257]; cum[0] = 0; for (int k = 0; k < 256; k++) cum[k+1] = cum[k] + cnt[k];
            int y = calib[(size_t)b * T + i]; int pfx = 0; double m0s[8], m1s[8];
            for (int bit = 0; bit < 8; bit++) {
                int width = 1 << (8 - bit); int lo = pfx * width; int mid = lo + (width >> 1); int hi = lo + width;
                m0s[bit] = (double)(cum[mid] - cum[lo]); m1s[bit] = (double)(cum[hi] - cum[mid]);
                pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
            }
            for (int bi = 0; bi < n_betas; bi++) {
                double beta = betas[bi]; int pf = 0;
                for (int bit = 0; bit < 8; bit++) {
                    double p1 = (m1s[bit] + beta) / (m0s[bit] + m1s[bit] + 2.0 * beta);
                    if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1 - 1e-7) p1 = 1 - 1e-7;
                    double full = log(p1 / (1 - p1)); if (full < -8) full = -8; if (full > 8) full = 8;
                    out_bits[(size_t)bi * NB * 8 + ((size_t)b * T + i) * 8 + bit] = (float)full;
                    pf = (pf << 1) | ((y >> (7 - bit)) & 1);
                }
            }
            uint32_t cval = tot > 0xffffff ? 0xffffff : tot;
            meta[(size_t)b * T + i] = (int32_t)(((int)q_lens[(size_t)b * T + i] << 24) | cval);
        }
    }
    for (long long i = 0; i < NB; i++) out_meta[i] = meta[i];
    return 0;
}

static inline uint64_t sscf_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31);
}
struct SscfWBState {
    uint64_t prev_hash = 0, cur_hash = 0;
    int cur_len = 0, ring_pos = 0;
    long long cur_start = 0, prev_start = 0, prev_end = 0;
    bool active = false;
    uint8_t ring[64];
};
static inline void sscf_wb_advance(SscfWBState& st, uint8_t c, long long pos, int K, uint64_t powK1) {
    if (sscf_is_bnd(c)) {
        if (st.active) { st.prev_hash = st.cur_hash; st.prev_start = st.cur_start; st.prev_end = pos; }
        st.active = false; st.cur_hash = 0; st.cur_len = 0; st.ring_pos = 0;
    } else {
        if (!st.active) { st.active = true; st.cur_hash = 0; st.cur_len = 0; st.ring_pos = 0; st.cur_start = pos; }
        if (st.cur_len < K) {
            st.ring[st.ring_pos] = c; st.ring_pos = (st.ring_pos + 1) % K; st.cur_len++;
            st.cur_hash = st.cur_hash * 257ULL + (uint64_t)c + 1ULL;
        } else {
            uint8_t old = st.ring[st.ring_pos];
            st.ring[st.ring_pos] = c; st.ring_pos = (st.ring_pos + 1) % K;
            st.cur_hash = (st.cur_hash - (uint64_t)(old + 1) * powK1) * 257ULL + (uint64_t)c + 1ULL;
        }
    }
}
static inline uint64_t sscf_wb_key(const SscfWBState& st) {
    return sscf_mix64(st.prev_hash) ^ (sscf_mix64(st.cur_hash + 0x517cc1b727220a95ULL) +
           0x9e3779b97f4a7c15ULL + ((st.prev_hash << 6) ^ (st.cur_hash >> 2)));
}
extern "C" int sscf_corpus_word_bigram_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries, int K,
    int n_betas, const double* betas, float* out_bits, int* out_meta) {
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<uint8_t> corpus(clen); fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    vector<uint8_t> calib(queries, queries + (size_t)N * T);
    long long NB = (long long)N * T;
    uint64_t powK1 = 1; for (int i = 0; i < K - 1; i++) powK1 *= 257ULL;
    unordered_map<uint64_t, int> mp; mp.reserve((size_t)N * T + 10);
    vector<int> qid((size_t)NB, -1);
    vector<uint8_t> q_plen((size_t)NB, 0);
    for (int b = 0; b < N; b++) {
        SscfWBState st;
        const uint8_t* s = &calib[(size_t)b * T];
        if (T > 0) sscf_wb_advance(st, s[0], 0, K, powK1);
        for (int i = 1; i < T; i++) {
            if (st.prev_hash != 0 || st.cur_hash != 0) {
                uint64_t key = sscf_wb_key(st);
                auto it = mp.find(key); int id;
                if (it == mp.end()) { id = (int)mp.size(); mp.emplace(key, id); } else id = it->second;
                qid[(size_t)b * T + i] = id;
                q_plen[(size_t)b * T + i] = (uint8_t)min(16, st.cur_len);
            }
            sscf_wb_advance(st, s[i], i, K, powK1);
        }
    }
    int nk = (int)mp.size();
    if (nk == 0) return 3;
    const uint32_t BM = (1u << 23); vector<uint64_t> bloom((BM + 63) / 64, 0);
    auto bh = [&](uint64_t x) { return (uint32_t)(sscf_mix64(x) & (BM - 1)); };
    for (auto &kv : mp) { uint32_t x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
    vector<uint32_t> counts((size_t)nk * 256, 0);
    long long limit = clen - holdout;
    {
        SscfWBState st;
        for (long long pos = 0; pos < limit; pos++) {
            if ((st.prev_hash != 0 || st.cur_hash != 0) && pos >= 1) {
                long long a = st.active ? max<long long>(st.cur_start, pos - (long long)K) : pos;
                bool bad = (pos >= ex_lo && pos < ex_hi)
                    || (pos > ex_lo && a < ex_hi && st.active)
                    || (st.prev_end > ex_lo && st.prev_start < ex_hi);
                if (!bad) {
                    uint64_t key = sscf_wb_key(st);
                    uint32_t x = bh(key);
                    if (bloom[x >> 6] & (1ULL << (x & 63))) {
                        auto it = mp.find(key);
                        if (it != mp.end()) counts[(size_t)it->second * 256 + corpus[pos]]++;
                    }
                }
            }
            sscf_wb_advance(st, corpus[pos], pos, K, powK1);
        }
    }
    vector<int32_t> meta((size_t)NB, 0);
    for (int b = 0; b < N; b++) {
        for (int i = 1; i < T; i++) {
            int id = qid[(size_t)b * T + i]; if (id < 0) continue;
            uint32_t* cnt = &counts[(size_t)id * 256];
            uint32_t tot = 0; for (int k = 0; k < 256; k++) tot += cnt[k];
            if (tot == 0) continue;
            uint64_t cum[257]; cum[0] = 0; for (int k = 0; k < 256; k++) cum[k+1] = cum[k] + cnt[k];
            int y = calib[(size_t)b * T + i]; int pfx = 0; double m0s[8], m1s[8];
            for (int bit = 0; bit < 8; bit++) {
                int width = 1 << (8 - bit); int lo = pfx * width; int mid = lo + (width >> 1); int hi = lo + width;
                m0s[bit] = (double)(cum[mid] - cum[lo]); m1s[bit] = (double)(cum[hi] - cum[mid]);
                pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
            }
            for (int bi = 0; bi < n_betas; bi++) {
                double beta = betas[bi];
                for (int bit = 0; bit < 8; bit++) {
                    double p1 = (m1s[bit] + beta) / (m0s[bit] + m1s[bit] + 2.0 * beta);
                    if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1 - 1e-7) p1 = 1 - 1e-7;
                    double full = log(p1 / (1 - p1)); if (full < -8) full = -8; if (full > 8) full = 8;
                    out_bits[(size_t)bi * NB * 8 + ((size_t)b * T + i) * 8 + bit] = (float)full;
                }
            }
            uint32_t cval = tot > 0xffffff ? 0xffffff : tot;
            meta[(size_t)b * T + i] = (int32_t)(((int)q_plen[(size_t)b * T + i] << 24) | cval);
        }
    }
    for (long long i = 0; i < NB; i++) out_meta[i] = meta[i];
    return 0;
}

// ---------- word prefix / bigram / trigram hierarchical scanner (v2) ----------
static inline uint64_t sscf_v2_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline bool sscf_v2_is_sep(uint8_t c) {
    return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}
struct SscfV2WState {
    uint64_t cur = 0, prev1 = 0, prev2 = 0, prev3 = 0;
    int tok_len = 0;
    long long cur_start = 0, prev1_start = 0, prev2_start = 0, prev3_start = 0;
    bool has_prev1 = false, has_prev2 = false, has_prev3 = false;
    void step(uint8_t c, long long pos, int K) {
        if (sscf_v2_is_sep(c)) {
            if (tok_len > 0) {
                prev3 = prev2; prev3_start = prev2_start; has_prev3 = has_prev2;
                prev2 = prev1; prev2_start = prev1_start; has_prev2 = has_prev1;
                prev1 = cur; prev1_start = cur_start; has_prev1 = true;
                cur = 0; tok_len = 0;
            }
        } else {
            if (tok_len == 0) cur_start = pos;
            if (tok_len < K) {
                cur = cur * 257ULL + (uint64_t)c + 1ULL;
                tok_len++;
            }
        }
    }
    bool key_prefix(uint64_t& key, long long& start) const {
        if (tok_len == 0) return false;
        key = cur; start = cur_start; return true;
    }
    bool key_bigram(uint64_t& key, long long& start) const {
        if (tok_len == 0 && !has_prev1) return false;
        key = sscf_v2_mix64(prev1 + 0x517cc1b727220a95ULL) ^
              (sscf_v2_mix64(cur + 0x9e3779b97f4a7c15ULL) + ((prev1 << 6) ^ (cur >> 2)));
        start = has_prev1 ? prev1_start : cur_start;
        return true;
    }
    bool key_trigram(uint64_t& key, long long& start) const {
        if (tok_len == 0 && !has_prev1 && !has_prev2) return false;
        uint64_t h2 = sscf_v2_mix64(prev2 + 0x2545f4914f6cdd1dULL);
        uint64_t h1 = sscf_v2_mix64(prev1 + 0x517cc1b727220a95ULL);
        uint64_t h0 = sscf_v2_mix64(cur + 0x9e3779b97f4a7c15ULL);
        key = sscf_v2_mix64(h2 ^ (h1 * 0x9e3779b97f4a7c15ULL) ^ (h0 + ((h2 << 7) ^ (h1 >> 3))));
        start = has_prev2 ? prev2_start : (has_prev1 ? prev1_start : cur_start);
        return true;
    }
    bool key_fourgram(uint64_t& key, long long& start) const {
        if (tok_len == 0 && !has_prev1 && !has_prev2 && !has_prev3) return false;
        uint64_t h3 = sscf_v2_mix64(prev3 + 0x369dea0f31a53f85ULL);
        uint64_t h2 = sscf_v2_mix64(prev2 + 0x2545f4914f6cdd1dULL);
        uint64_t h1 = sscf_v2_mix64(prev1 + 0x517cc1b727220a95ULL);
        uint64_t h0 = sscf_v2_mix64(cur + 0x9e3779b97f4a7c15ULL);
        key = sscf_v2_mix64(h3 ^ (h2 * 0x9e3779b97f4a7c15ULL) ^
                            (h1 + ((h3 << 5) ^ (h2 >> 3))) ^ (h0 + ((h1 << 7) ^ (h3 >> 2))));
        start = has_prev3 ? prev3_start : (has_prev2 ? prev2_start : (has_prev1 ? prev1_start : cur_start));
        return true;
    }
};
struct SscfV2Counts {
    vector<int> qid;
    vector<uint32_t> counts;
    vector<int> tot, dist;
    int nk = 0;
};
extern "C" int sscf_corpus_wordngram_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries, int K,
    int n_models, const double* model_params,
    float* out_bits, int* out_meta) {
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<uint8_t> corpus(clen);
    fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    vector<uint8_t> calib(queries, queries + (size_t)N * T);
    long long NB = (long long)N * T;
    long long limit = clen - holdout;
    if (K <= 0) K = 1; if (K > 64) K = 64;
    vector<vector<uint64_t>> qkeys(4, vector<uint64_t>(NB, 0));
    vector<vector<uint8_t>> qvalid(4, vector<uint8_t>(NB, 0));
    vector<uint8_t> q_len((size_t)NB, 0);
    for (int b = 0; b < N; b++) {
        SscfV2WState st;
        const uint8_t* s = &calib[(size_t)b * T];
        for (int i = 0; i < T; i++) {
            size_t idx = (size_t)b * T + i;
            uint64_t key; long long start;
            if (st.key_prefix(key, start)) { qkeys[0][idx] = key; qvalid[0][idx] = 1; }
            if (st.key_bigram(key, start)) { qkeys[1][idx] = key; qvalid[1][idx] = 1; }
            if (st.key_trigram(key, start)) { qkeys[2][idx] = key; qvalid[2][idx] = 1; }
            if (st.key_fourgram(key, start)) { qkeys[3][idx] = key; qvalid[3][idx] = 1; }
            q_len[idx] = (uint8_t)min(K, st.tok_len);
            st.step(s[i], i, K);
        }
    }
    vector<SscfV2Counts> CT(4);
    #pragma omp parallel for schedule(dynamic)
    for (int ti = 0; ti < 4; ti++) {
        SscfV2Counts ct;
        ct.qid.assign(NB, -1);
        unordered_map<uint64_t, int> mp; mp.reserve((size_t)NB * 2);
        for (long long idx = 0; idx < NB; idx++) {
            if (!qvalid[ti][idx]) continue;
            uint64_t key = qkeys[ti][idx];
            auto it = mp.find(key); int id;
            if (it == mp.end()) { id = (int)mp.size(); mp.emplace(key, id); } else id = it->second;
            ct.qid[idx] = id;
        }
        int nk = (int)mp.size(); ct.nk = nk;
        ct.counts.assign((size_t)nk * 256, 0);
        if (nk > 0) {
            const uint32_t BM = (1u << 23);
            vector<uint64_t> bloom((BM + 63) / 64, 0);
            auto bh = [&](uint64_t x) { return (uint32_t)(sscf_v2_mix64(x) & (BM - 1)); };
            for (auto &kv : mp) { uint32_t x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
            SscfV2WState st;
            for (long long pos = 0; pos < limit; pos++) {
                uint64_t key; long long start = pos; bool valid = false;
                if (ti == 0) valid = st.key_prefix(key, start);
                else if (ti == 1) valid = st.key_bigram(key, start);
                else if (ti == 2) valid = st.key_trigram(key, start);
                else valid = st.key_fourgram(key, start);
                if (valid) {
                    bool bad = (pos >= ex_lo && pos < ex_hi) || (pos > ex_lo && start < ex_hi);
                    if (!bad) {
                        uint32_t x = bh(key);
                        if (bloom[x >> 6] & (1ULL << (x & 63))) {
                            auto it = mp.find(key);
                            if (it != mp.end()) ct.counts[(size_t)it->second * 256 + corpus[pos]]++;
                        }
                    }
                }
                st.step(corpus[pos], pos, K);
            }
        }
        ct.tot.assign(nk, 0); ct.dist.assign(nk, 0);
        for (int id = 0; id < nk; id++) {
            uint32_t* cnt = &ct.counts[(size_t)id * 256];
            uint32_t tot = 0; int dist = 0;
            for (int k = 0; k < 256; k++) { tot += cnt[k]; if (cnt[k]) dist++; }
            ct.tot[id] = (int)tot; ct.dist[id] = dist;
        }
        CT[ti] = std::move(ct);
    }
    vector<float> unigram(256);
    {
        vector<double> ug(256, 0.5);
        for (long long pos = 0; pos < limit; pos++) {
            bool bad = (pos >= ex_lo && pos < ex_hi);
            if (!bad) ug[corpus[pos]] += 1.0;
        }
        double s = 0; for (double v : ug) s += v;
        for (int v = 0; v < 256; v++) unigram[v] = (float)(ug[v] / s);
    }
    vector<int32_t> meta((size_t)NB, 0);
    vector<float> p(256);
    for (int b = 0; b < N; b++) {
        for (int i = 0; i < T; i++) {
            size_t idx = (size_t)b * T + i;
            if (i == 0) {
                for (int mi = 0; mi < n_models; mi++)
                    for (int bit = 0; bit < 8; bit++)
                        out_bits[(size_t)mi * NB * 8 + idx * 8 + bit] = 0.0f;
                continue;
            }
            for (int v = 0; v < 256; v++) p[v] = unigram[v];
            uint32_t best_cnt = 0;
            int nsnap = min(4, max(1, n_models));
            vector<vector<float>> snap(nsnap, vector<float>(256));
            for (int mi = 0; mi < nsnap; mi++) for (int v = 0; v < 256; v++) snap[mi][v] = p[v];
            for (int ti = 0; ti < 4; ti++) {
                const SscfV2Counts& ct = CT[ti];
                int id = ct.qid[idx];
                if (id >= 0) {
                    int tot = ct.tot[id];
                    if (tot > 0) {
                        int dist = ct.dist[id];
                        const uint32_t* cnt = &ct.counts[(size_t)id * 256];
                        double prm = (model_params && ti < n_models) ? model_params[ti] : -4.0;
                        double al = prm < 0.0 ? (-prm) * (double)dist : prm;
                        double inv = 1.0 / ((double)tot + al);
                        for (int v = 0; v < 256; v++) p[v] = (float)(((double)cnt[v] + al * (double)p[v]) * inv);
                        best_cnt = (uint32_t)tot;
                    }
                }
                if (ti < nsnap) for (int v = 0; v < 256; v++) snap[ti][v] = p[v];
            }
            int y = calib[idx];
            for (int mi = 0; mi < n_models; mi++) {
                const vector<float>& q = snap[min(mi, nsnap - 1)];
                double cs[257]; cs[0] = 0; for (int v = 0; v < 256; v++) cs[v + 1] = cs[v] + (double)q[v];
                int pfx = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int width = 1 << (8 - bit); int lo = pfx * width;
                    int mid = lo + (width >> 1), hi = lo + width;
                    double m0 = cs[mid] - cs[lo], m1 = cs[hi] - cs[mid];
                    double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                    if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                    double full = log(p1 / (1.0 - p1));
                    if (full < -8.0) full = -8.0; if (full > 8.0) full = 8.0;
                    out_bits[(size_t)mi * NB * 8 + idx * 8 + bit] = (float)full;
                    pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
                }
            }
            uint32_t cval = best_cnt > 0xffffff ? 0xffffff : best_cnt;
            meta[idx] = (int32_t)(((int)q_len[idx] << 24) | cval);
        }
    }
    for (long long i = 0; i < NB; i++) out_meta[i] = meta[i];
    return 0;
}


extern "C" int sscf_corpus_context_matrix_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries,
    int n_orders, const int* orders,
    int n_channels, const double* alpha_matrix,
    float* out_bits, int* out_meta) {
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<uint8_t> corpus(clen);
    fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    vector<uint8_t> calib(queries, queries + (size_t)N * T);
    long long NB = (long long)N * T;
    vector<vector<float>> probs(n_channels, vector<float>((size_t)NB * 256, 1.0f / 256.0f));
    vector<int32_t> meta((size_t)NB, 0);
    int max_order = 1;
    for (int oi = 0; oi < n_orders; oi++) if (orders[oi] > max_order) max_order = orders[oi];
    if (max_order < 256) max_order = 256; else max_order = min(max_order + 1, 4096);
    vector<uint64_t> pow257(max_order); pow257[0] = 1;
    for (int i = 1; i < max_order; i++) pow257[i] = pow257[i-1] * 257ULL;
    long long limit = clen - holdout;
    struct OrderData {
        int L = 0, nk = 0;
        vector<int> qid;
        vector<uint32_t> counts;
        vector<int> tot, dist;
    };
    vector<OrderData> OD(n_orders);
    #pragma omp parallel for schedule(dynamic)
    for (int oi = 0; oi < n_orders; oi++) {
        int L = orders[oi];
        OrderData od; od.L = L;
        if (L <= 0 || L >= T || L >= max_order) { OD[oi] = std::move(od); continue; }
        od.qid.assign((size_t)NB, -1);
        unordered_map<uint64_t, int> mp; mp.reserve((size_t)N * (T - L) + 10);
        for (int b = 0; b < N; b++) {
            uint64_t h = 0; const uint8_t* s = &calib[(size_t)b * T];
            for (int i = 0; i < L; i++) h = h * 257ULL + s[i];
            for (int i = L; i < T; i++) {
                auto it = mp.find(h); int id;
                if (it == mp.end()) { id = (int)mp.size(); mp.emplace(h, id); } else id = it->second;
                od.qid[(size_t)b * T + i] = id;
                if (i + 1 < T) h = (h - (uint64_t)s[i-L] * pow257[L-1]) * 257ULL + s[i];
            }
        }
        int nk = (int)mp.size(); od.nk = nk;
        if (nk > 0) {
            const uint32_t BM = (1u << 23);
            vector<uint64_t> bloom((BM + 63) / 64, 0);
            auto bh = [&](uint64_t x) { return (uint32_t)((x ^ (x >> 33) ^ (x >> 17)) * 0x9E3779B97F4A7C15ULL & (BM - 1)); };
            for (auto &kv : mp) { uint32_t x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
            od.counts.assign((size_t)nk * 256, 0);
            if (limit > L) {
                uint64_t h = 0; for (int i = 0; i < L; i++) h = h * 257ULL + corpus[i];
                for (long long pos = L; pos < limit; pos++) {
                    bool bad = (pos >= ex_lo && (pos - L) < ex_hi);
                    if (!bad) {
                        uint32_t x = bh(h);
                        if (bloom[x >> 6] & (1ULL << (x & 63))) {
                            auto it = mp.find(h);
                            if (it != mp.end()) od.counts[(size_t)it->second * 256 + corpus[pos]]++;
                        }
                    }
                    if (pos + 1 < limit) h = (h - (uint64_t)corpus[pos-L] * pow257[L-1]) * 257ULL + corpus[pos];
                }
            }
            od.tot.assign(nk, 0); od.dist.assign(nk, 0);
            for (int id = 0; id < nk; id++) {
                uint32_t* cnt = &od.counts[(size_t)id * 256];
                uint32_t tot = 0; int dist = 0;
                for (int k = 0; k < 256; k++) { tot += cnt[k]; if (cnt[k]) dist++; }
                od.tot[id] = (int)tot; od.dist[id] = dist;
            }
        }
        OD[oi] = std::move(od);
    }
    for (int oi = 0; oi < n_orders; oi++) {
        OrderData& od = OD[oi];
        int L = od.L; if (od.nk == 0) continue;
        for (long long idx = 0; idx < NB; idx++) {
            int id = od.qid[idx]; if (id < 0) continue;
            uint32_t* cnt = &od.counts[(size_t)id * 256];
            uint32_t tot = (uint32_t)od.tot[id]; if (tot == 0) continue;
            int dist = od.dist[id];
            for (int c = 0; c < n_channels; c++) {
                double raw = alpha_matrix[(size_t)c * n_orders + oi];
                double al = raw < 0.0 ? (-raw) * (double)dist : raw;
                if (al < 0.0) al = 0.0;
                double inv = 1.0 / ((double)tot + al);
                float* p = &probs[c][(size_t)idx * 256];
                for (int v = 0; v < 256; v++) p[v] = (float)(((double)cnt[v] + al * (double)p[v]) * inv);
            }
            uint32_t cval = tot > 0xffffff ? 0xffffff : tot;
            meta[idx] = (int32_t)((L << 24) | cval);
        }
    }
    size_t ob = 0;
    for (int c = 0; c < n_channels; c++) {
        for (long long idx = 0; idx < NB; idx++) {
            if ((idx % T) == 0) { for (int bit = 0; bit < 8; bit++) out_bits[ob + (size_t)idx*8 + bit] = 0.0f; continue; }
            const float* p = &probs[c][(size_t)idx * 256];
            double cs[257]; cs[0] = 0; for (int v = 0; v < 256; v++) cs[v+1] = cs[v] + (double)p[v];
            int y = calib[idx]; int pfx = 0;
            for (int bit = 0; bit < 8; bit++) {
                int width = 1 << (8 - bit); int lo = pfx * width; int mid = lo + (width >> 1); int hi = lo + width;
                double m0 = cs[mid] - cs[lo], m1 = cs[hi] - cs[mid];
                double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                double full = log(p1 / (1.0 - p1)); if (full < -8.0) full = -8.0; if (full > 8.0) full = 8.0;
                out_bits[ob + (size_t)idx * 8 + bit] = (float)full;
                pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
            }
        }
        ob += (size_t)NB * 8;
    }
    for (long long i = 0; i < NB; i++) out_meta[i] = meta[i];
    return 0;
}


// ---------- causal BM25 passage retrieval + local word/char retrieval model ----------
static inline bool sscf_rag_sep(u8 c) { return c <= 32; }
static inline u64 sscf_rag_mix(u64 x) { x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL; x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31); }
static inline u64 sscf_rag_thash(const u8* p, int a, int b) {
    u64 h = 1469598103934665603ULL;
    for (int i = a; i < b; i++) { h ^= (u64)p[i]; h *= 1099511628211ULL; }
    return h ? h : 1ULL;
}
extern "C" int sscf_corpus_rag_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries,
    int group_rows, int chunk_bytes, int win_bytes, int topk, double neg_word,
    float* out_bits, int* out_meta) {
    const int NCH = 3;
    long long NB = (long long)N * T;
    for (long long i = 0; i < (long long)NCH * NB * 8; i++) out_bits[i] = 0.0f;
    for (long long i = 0; i < NB; i++) out_meta[i] = 0;
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<u8> corpus(clen); fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    const int P = 512, STRIDE = 512;
    long long n_docs_total = clen / STRIDE;
    long long limit = clen - holdout;
    auto is_sep_r = [](u8 c) { return sscf_rag_sep(c); };
    auto thash = [](const u8* p, int a, int b) -> u64 { return sscf_rag_thash(p, a, b); };
    auto mix = [](u64 x) -> u64 { return sscf_rag_mix(x); };
    struct WSt {
        u64 cur = 0, prev1 = 0, prev2 = 0; int tok_len = 0; bool h1 = false, h2 = false;
        void step(u8 c, int K) {
            if (sscf_rag_sep(c)) {
                if (tok_len > 0) { prev2 = prev1; h2 = h1; prev1 = cur; h1 = true; cur = 0; tok_len = 0; }
            } else { if (tok_len < K) { cur = cur * 257ULL + (u64)c + 1ULL; tok_len++; } }
        }
        bool kp(u64& k) const { if (tok_len == 0) return false; k = cur; return true; }
        bool kb(u64& k) const { if (tok_len == 0 && !h1) return false; k = sscf_rag_mix(prev1 + 0x517cc1b727220a95ULL) ^ (sscf_rag_mix(cur + 0x9e3779b97f4a7c15ULL) + ((prev1 << 6) ^ (cur >> 2))); return true; }
        bool kt(u64& k) const {
            if (tok_len == 0 && !h1 && !h2) return false;
            u64 a = sscf_rag_mix(prev2 + 0x2545f4914f6cdd1dULL), b = sscf_rag_mix(prev1 + 0x517cc1b727220a95ULL), c0 = sscf_rag_mix(cur + 0x9e3779b97f4a7c15ULL);
            k = sscf_rag_mix(a ^ (b * 0x9e3779b97f4a7c15ULL) ^ (c0 + ((a << 7) ^ (b >> 3)))); return true;
        }
    };
    struct CM {
        unordered_map<u64, int> mp; vector<u32> cnt; vector<int> tot, dist;
        int get(u64 h) { auto it = mp.find(h); if (it != mp.end()) return it->second; int id = (int)mp.size(); mp.emplace(h, id); cnt.resize((size_t)(id + 1) * 256, 0); tot.push_back(0); dist.push_back(0); return id; }
        void add(u64 h, u8 b) { int id = get(h); u32* c = &cnt[(size_t)id * 256]; if (c[b]++ == 0) dist[id]++; tot[id]++; }
        int find(u64 h) const { auto it = mp.find(h); return it == mp.end() ? -1 : it->second; }
    };
    int maxdf = 20000;
    unordered_map<u64, int> vocab; int V = 0;
    for (long long idx = 0; idx < NB; idx++) { /* tokens gathered per row below */ }
    for (int r = 0; r < N; r++) {
        const u8* s = queries + (size_t)r * T; int i = 0;
        while (i < T) {
            if (is_sep_r(s[i])) { i++; continue; }
            int a = i; while (i < T && !is_sep_r(s[i])) i++;
            if (i - a >= 3) { u64 h = thash(s, a, i); if (!vocab.count(h)) { vocab[h] = V++; } }
        }
    }
    vector<int> df(V, 0), keep(V, 0);
    {
        vector<int> loc; loc.reserve(256);
        for (long long d = 0; d < n_docs_total; d++) {
            long long off = d * STRIDE;
            if (off + P > limit) break;
            if (ex_hi > ex_lo && off + P > ex_lo && off < ex_hi) continue;
            const u8* s = &corpus[(size_t)off];
            loc.clear(); int i = 0;
            while (i < P) {
                if (is_sep_r(s[i])) { i++; continue; }
                int a = i; while (i < P && !is_sep_r(s[i])) i++;
                if (i - a >= 3) { u64 h = thash(s, a, i); auto it = vocab.find(h); if (it != vocab.end()) loc.push_back(it->second); }
            }
            sort(loc.begin(), loc.end()); loc.erase(unique(loc.begin(), loc.end()), loc.end());
            for (int id : loc) df[id]++;
        }
    }
    for (int i = 0; i < V; i++) if (df[i] > 0 && df[i] <= maxdf) keep[i] = 1;
    long long Ndocs = 0;
    for (long long d = 0; d < n_docs_total; d++) {
        long long off = d * STRIDE;
        if (off + P > limit) break;
        if (ex_hi > ex_lo && off + P > ex_lo && off < ex_hi) continue;
        Ndocs++;
    }
    struct Post { int doc; u16 tf; };
    vector<vector<Post>> postings(V);
    {
        vector<pair<int, int>> loc; loc.reserve(256);
        for (long long d = 0; d < n_docs_total; d++) {
            long long off = d * STRIDE;
            if (off + P > limit) break;
            if (ex_hi > ex_lo && off + P > ex_lo && off < ex_hi) continue;
            const u8* s = &corpus[(size_t)off];
            loc.clear(); int i = 0;
            while (i < P) {
                if (is_sep_r(s[i])) { i++; continue; }
                int a = i; while (i < P && !is_sep_r(s[i])) i++;
                if (i - a >= 3) { u64 h = thash(s, a, i); auto it = vocab.find(h); if (it != vocab.end() && keep[it->second]) loc.push_back({it->second, 0}); }
            }
            sort(loc.begin(), loc.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t j = 0; j < loc.size();) {
                size_t k = j; while (k < loc.size() && loc[k].first == loc[j].first) k++;
                int tf = (int)(k - j); if (tf > 65535) tf = 65535;
                postings[loc[j].first].push_back({(int)d, (u16)tf}); j = k;
            }
        }
    }
    vector<double> idf(V, 0.0);
    for (int i = 0; i < V; i++) if (!postings[i].empty()) idf[i] = log((double)(Ndocs - postings[i].size() + 0.5) / (postings[i].size() + 0.5) + 1.0);
    array<double, 256> ug; ug.fill(0.5);
    for (long long i = 0; i < limit; i++) {
        if (ex_hi > ex_lo && i >= ex_lo && i < ex_hi) continue;
        ug[corpus[i]] += 1.0;
    }
    double us = 0; for (double x : ug) us += x;
    vector<float> unigram(256); for (int v = 0; v < 256; v++) unigram[v] = (float)(ug[v] / us);
    const int ORDS[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
    const int NORD = 10;
    vector<float> scores(Ndocs, 0.0f); vector<int> touched;
    vector<u8> locbuf; locbuf.reserve(topk * P);
    int grp = max(1, group_rows);
    for (int gr = 0; gr < N; gr += grp) {
        int g = min(grp, N - gr);
        int Lstream = g * T;
        const u8* qstr = queries + (size_t)gr * T;
        WSt qstate;
        for (int cs = 0; cs < Lstream; cs += chunk_bytes) {
            int ce = min(Lstream, cs + chunk_bytes);
            vector<int> qterms;
            int qs = max(0, cs - win_bytes);
            {
                unordered_map<int, int> tfm; int i = qs;
                while (i < cs) {
                    if (is_sep_r(qstr[i])) { i++; continue; }
                    int a = i; while (i < cs && !is_sep_r(qstr[i])) i++;
                    if (i - a >= 3) {
                        u64 h = thash(qstr, a, i); auto it = vocab.find(h);
                        if (it != vocab.end() && !postings[it->second].empty()) { int id = it->second; auto jt = tfm.find(id); if (jt == tfm.end()) tfm[id] = 1; else jt->second++; }
                    }
                }
                for (auto& kv : tfm) qterms.push_back(kv.first);
            }
            touched.clear();
            for (int id : qterms) {
                double w = idf[id];
                for (const auto& po : postings[id]) {
                    int d = po.doc; double tf = po.tf; double sc = w * (tf * 2.2) / (tf + 1.2);
                    if (scores[d] == 0.0f) touched.push_back(d);
                    scores[d] += (float)sc;
                }
            }
            vector<pair<float, int>> cand; cand.reserve(touched.size());
            for (int d : touched) cand.push_back({scores[d], d});
            for (int d : touched) scores[d] = 0.0f;
            int K = topk;
            if ((int)cand.size() > K) { nth_element(cand.begin(), cand.begin() + K, cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; }); cand.resize(K); }
            sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            locbuf.clear();
            for (auto& pr : cand) { long long off = (long long)pr.second * STRIDE; locbuf.insert(locbuf.end(), corpus.begin() + off, corpus.begin() + off + P); }
            CM wpre, wbig, wtri, cctx[NORD];
            {
                WSt st; int i = 0; int n = (int)locbuf.size();
                while (i < n) {
                    u64 k;
                    if (st.kp(k)) wpre.add(k, locbuf[i]);
                    if (st.kb(k)) wbig.add(k, locbuf[i]);
                    if (st.kt(k)) wtri.add(k, locbuf[i]);
                    for (int oi = 0; oi < NORD; oi++) { int Lc = ORDS[oi]; if (i >= Lc) { u64 h = 0; for (int j = i - Lc; j < i; j++) h = h * 257ULL + (u64)locbuf[j]; cctx[oi].add(h, locbuf[i]); } }
                    st.step(locbuf[i], 16); i++;
                }
            }
            for (int t = cs; t < ce; t++) {
                vector<float> p0 = unigram, p1 = unigram, p2 = unigram;
                int cov = 0, bestord = 0;
                for (int oi = 0; oi < NORD; oi++) {
                    int Lc = ORDS[oi]; if (t < Lc) continue;
                    u64 h = 0; for (int j = t - Lc; j < t; j++) h = h * 257ULL + (u64)qstr[j];
                    int id = cctx[oi].find(h); if (id < 0) continue;
                    int tot = cctx[oi].tot[id]; if (tot <= 0) continue;
                    int dist = cctx[oi].dist[id]; double al = 32.0 * (double)dist; double inv = 1.0 / ((double)tot + al);
                    const u32* cnt = &cctx[oi].cnt[(size_t)id * 256];
                    for (int v = 0; v < 256; v++) p1[v] = (float)(((double)cnt[v] + al * (double)p1[v]) * inv);
                    cov += tot; if (Lc > bestord) bestord = Lc;
                }
                double alw = fabs((double)neg_word);
                auto apply_word = [&](const CM& cm, u64 key, bool ok, vector<float>& dst) -> int {
                    if (!ok) return 0;
                    int id = cm.find(key); if (id < 0) return 0;
                    int tot = cm.tot[id]; if (tot <= 0) return 0;
                    double al = alw * (double)cm.dist[id]; double inv = 1.0 / ((double)tot + al);
                    const u32* cnt = &cm.cnt[(size_t)id * 256];
                    for (int v = 0; v < 256; v++) dst[v] = (float)(((double)cnt[v] + al * (double)dst[v]) * inv);
                    return tot;
                };
                u64 kp_key = 0, kb_key = 0, kt_key = 0;
                bool okp = qstate.kp(kp_key), okb = qstate.kb(kb_key), okt = qstate.kt(kt_key);
                int tpre = apply_word(wpre, kp_key, okp, p0);
                int tbig = apply_word(wbig, kb_key, okb, p0);
                int ttri = apply_word(wtri, kt_key, okt, p0);
                cov += tpre + tbig + ttri;
                if (okp && tpre > 0 && qstate.tok_len > bestord) bestord = qstate.tok_len;
                // combined p2: char then word
                {
                    for (int oi = 0; oi < NORD; oi++) {
                        int Lc = ORDS[oi]; if (t < Lc) continue;
                        u64 h = 0; for (int j = t - Lc; j < t; j++) h = h * 257ULL + (u64)qstr[j];
                        int id = cctx[oi].find(h); if (id < 0) continue;
                        int tot = cctx[oi].tot[id]; if (tot <= 0) continue;
                        int dist = cctx[oi].dist[id]; double al = 32.0 * (double)dist; double inv = 1.0 / ((double)tot + al);
                        const u32* cnt = &cctx[oi].cnt[(size_t)id * 256];
                        for (int v = 0; v < 256; v++) p2[v] = (float)(((double)cnt[v] + al * (double)p2[v]) * inv);
                    }
                    apply_word(wpre, kp_key, okp, p2);
                    apply_word(wbig, kb_key, okb, p2);
                    apply_word(wtri, kt_key, okt, p2);
                }
                int y = qstr[t];
                vector<float>* ps[3] = {&p0, &p1, &p2};
                for (int ch = 0; ch < 3; ch++) {
                    double cs257[257]; cs257[0] = 0.0;
                    for (int v = 0; v < 256; v++) cs257[v + 1] = cs257[v] + (double)(*ps[ch])[v];
                    int pfx = 0;
                    for (int bit = 0; bit < 8; bit++) {
                        int width = 1 << (8 - bit), lo = pfx * width, mid = lo + (width >> 1), hi = lo + width;
                        double m0 = cs257[mid] - cs257[lo], m1 = cs257[hi] - cs257[mid];
                        double p1v = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                        if (p1v < 1e-7) p1v = 1e-7; if (p1v > 1.0 - 1e-7) p1v = 1.0 - 1e-7;
                        double full = log(p1v / (1.0 - p1v)); if (full < -8.0) full = -8.0; if (full > 8.0) full = 8.0;
                        out_bits[(((size_t)ch * NB + (size_t)gr * T + t) * 8) + bit] = (float)full;
                        pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
                    }
                }
                out_meta[(size_t)gr * T + t] = (bestord << 24) | min(cov, 0xffffff);
                qstate.step(qstr[t], 16);
            }
        }
    }
    return 0;
}

extern "C" int sscf_corpus_adaptive_scan(
    int N, int T, const unsigned char* queries,
    int n_orders, const int* orders,
    int n_alphas, const double* alphas,
    float* out_bits, int* out_meta) {
    if (N <= 0 || T <= 0 || n_orders <= 0) return 1;
    long long NB = (long long)N * T;
    for (long long i = 0; i < NB * 8; i++) out_bits[i] = 0.0f;
    for (long long i = 0; i < NB; i++) out_meta[i] = 0;
    int maxT = T + 2;
    vector<uint64_t> pow257(maxT + 1); pow257[0] = 1;
    for (int i = 1; i <= maxT; i++) pow257[i] = pow257[i-1] * 257ULL;
    vector<double> p((size_t)n_alphas * 256);
    vector<double> cum(257);
    for (int b = 0; b < N; b++) {
        const uint8_t* s = queries + (size_t)b * T;
        vector<vector<int>> qid(n_orders, vector<int>(T, -1));
        vector<int> nk(n_orders, 0);
        for (int oi = 0; oi < n_orders; oi++) {
            int L = orders[oi];
            if (L <= 0 || L >= T) continue;
            unordered_map<uint64_t, int> mp; mp.reserve((size_t)T * 2 + 10);
            auto get_id = [&](uint64_t h) -> int {
                auto it = mp.find(h);
                if (it != mp.end()) return it->second;
                int id = (int)mp.size(); mp.emplace(h, id); return id;
            };
            uint64_t h = 0;
            for (int i = 0; i < L; i++) h = h * 257ULL + (uint64_t)s[i] + 1ULL;
            for (int i = L; i < T; i++) {
                qid[oi][i] = get_id(h);
                if (i + 1 < T) {
                    h = (h - ((uint64_t)s[i - L] + 1ULL) * pow257[L - 1]) * 257ULL + (uint64_t)s[i] + 1ULL;
                }
            }
            nk[oi] = (int)mp.size();
        }
        vector<vector<uint32_t>> counts(n_orders);
        for (int oi = 0; oi < n_orders; oi++) counts[oi].assign((size_t)nk[oi] * 256, 0);
        for (int i = 0; i < T; i++) {
            for (int c = 0; c < n_alphas; c++)
                for (int v = 0; v < 256; v++) p[(size_t)c * 256 + v] = 1.0 / 256.0;
            int maxL = 0; uint32_t maxcov = 0;
            for (int oi = 0; oi < n_orders; oi++) {
                int id = qid[oi][i]; if (id < 0) continue;
                uint32_t* cnt = &counts[oi][(size_t)id * 256];
                uint32_t tot = 0;
                for (int v = 0; v < 256; v++) tot += cnt[v];
                if (tot == 0) continue;
                int L = orders[oi]; if (L > maxL) maxL = L; if (tot > maxcov) maxcov = tot;
                for (int c = 0; c < n_alphas; c++) {
                    double alpha = alphas[c];
                    double inv = 1.0 / ((double)tot + alpha);
                    double* pp = &p[(size_t)c * 256];
                    for (int v = 0; v < 256; v++) pp[v] = ((double)cnt[v] + alpha * pp[v]) * inv;
                }
            }
            int y = s[i];
            for (int c = 0; c < n_alphas; c++) {
                const double* pp = &p[(size_t)c * 256];
                cum[0] = 0.0;
                for (int v = 0; v < 256; v++) cum[v + 1] = cum[v] + pp[v];
                int pfx = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int width = 1 << (8 - bit); int lo = pfx * width; int mid = lo + (width >> 1); int hi = lo + width;
                    double m0 = cum[mid] - cum[lo], m1 = cum[hi] - cum[mid];
                    double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                    if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                    double full = log(p1 / (1.0 - p1));
                    if (full < -8.0) full = -8.0; if (full > 8.0) full = 8.0;
                    out_bits[((size_t)c * NB + (size_t)b * T + i) * 8 + bit] = (float)full;
                    pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
                }
            }
            uint32_t cval = maxcov > 0xffffffu ? 0xffffffu : maxcov;
            out_meta[(size_t)b * T + i] = (int32_t)((maxL << 24) | (int)cval);
            for (int oi = 0; oi < n_orders; oi++) {
                int id = qid[oi][i]; if (id < 0) continue;
                counts[oi][(size_t)id * 256 + s[i]]++;
            }
        }
    }
    return 0;
}
'''
_CORPUS_MEMORY_LIB = None


def _get_corpus_memory_lib():
    global _CORPUS_MEMORY_LIB
    if _CORPUS_MEMORY_LIB is not None:
        return _CORPUS_MEMORY_LIB
    import ctypes
    tmp = Path(tempfile.mkdtemp(prefix="sscf_corpus_mem_"))
    src = tmp / "corpus_mem.cpp"; so = tmp / "corpus_mem.so"
    src.write_text(_CORPUS_MEMORY_CXX)
    built = False
    for cc in ("g++", "clang++", "c++"):
        try:
            subprocess.run([cc, "-O3", "-std=c++17", "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(so)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            built = True; break
        except Exception:
            continue
    if not built:
        _CORPUS_MEMORY_LIB = ("py", None)
        return _CORPUS_MEMORY_LIB
    lib = ctypes.CDLL(str(so))
    lib.sscf_corpus_context_scan.restype = ctypes.c_int
    lib.sscf_corpus_context_scan.argtypes = [
        ctypes.c_char_p, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p]
    lib.sscf_corpus_word_scan.restype = ctypes.c_int
    lib.sscf_corpus_word_scan.argtypes = [
        ctypes.c_char_p, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.sscf_corpus_word_bigram_scan.restype = ctypes.c_int
    lib.sscf_corpus_word_bigram_scan.argtypes = [
        ctypes.c_char_p, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.sscf_corpus_adaptive_scan.restype = ctypes.c_int
    lib.sscf_corpus_adaptive_scan.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p]
    lib.sscf_corpus_wordngram_scan.restype = ctypes.c_int
    lib.sscf_corpus_wordngram_scan.argtypes = [
        ctypes.c_char_p, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.sscf_corpus_context_matrix_scan.restype = ctypes.c_int
    lib.sscf_corpus_context_matrix_scan.argtypes = [
        ctypes.c_char_p, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.sscf_corpus_rag_scan.restype = ctypes.c_int
    lib.sscf_corpus_rag_scan.argtypes = [
        ctypes.c_char_p, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_void_p, ctypes.c_void_p]
    _CORPUS_MEMORY_LIB = ("c", lib)
    return _CORPUS_MEMORY_LIB


class CausalCorpusMemory:
    """Strictly causal train-corpus suffix/word retrieval expert (unified component).

    Supports multi-corpus train-only memory (concatenated with zero separators,
    excluding the calibration span/holdout), arbitrary context orders, a
    word-prefix completion expert, a separate long-context exact-match expert,
    and word-bigram prefix expert.  Non-parametric and cacheable.
    """
    def __init__(self, corpus_path, orders=(2, 4, 6, 8, 10, 12, 16),
                 alphas=(0.5, 1.0, 2.0), word_K=16,
                 word_betas=(0.001, 0.02, 0.1),
                 exclude_span=(17_500_000, 17_508_192), holdout_bytes=2_000_000,
                 cache_dir=None, extra_corpus_paths=None,
                 long_orders=None, long_alpha=0.05,
                 word_bigram_betas=None,
                 adaptive_orders=None, adaptive_alphas=None,
                 v2_orders=None, v2_ctx_alphas=None, v2_word_models=None,
                 retrieval_v2=False,
                 rag_chunk=64, rag_win=512, rag_topk=8, rag_neg_word=4.0,
                 rag_group_rows=4, rag_channels=3):
        self.corpus_path = str(corpus_path)
        self.orders = tuple(int(x) for x in orders)
        self.alphas = tuple(float(x) for x in alphas)
        self.word_K = int(word_K)
        self.word_betas = tuple(float(x) for x in word_betas)
        self.exclude_span = (int(exclude_span[0]), int(exclude_span[1])) if exclude_span else (0, 0)
        self.holdout_bytes = int(holdout_bytes)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.extra_corpus_paths = tuple(str(p) for p in (extra_corpus_paths or ()))
        self.long_orders = tuple(int(x) for x in (long_orders or ()))
        self.long_alpha = float(long_alpha)
        self.word_bigram_betas = tuple(float(x) for x in (word_bigram_betas or ()))
        self.adaptive_orders = tuple(int(x) for x in (adaptive_orders or ()))
        self.adaptive_alphas = tuple(float(x) for x in (adaptive_alphas or ()))
        self.v2_orders = tuple(int(x) for x in (v2_orders or (1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,20,24,32)))
        self.v2_ctx_alphas = tuple(float(x) for x in (v2_ctx_alphas or (-32.0, -16.0, -64.0)))
        self.v2_word_models = tuple(float(x) for x in (v2_word_models or (-4.0, -4.0, -2.0)))
        self.retrieval_v2 = bool(retrieval_v2)
        self.rag_chunk = int(rag_chunk) if rag_channels else 0
        self.rag_win = int(rag_win)
        self.rag_topk = int(rag_topk)
        self.rag_neg_word = float(rag_neg_word)
        self.rag_group_rows = max(1, int(rag_group_rows))
        self.rag_channels = int(rag_channels)
        self._mem = {}
        self._combined_path = None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _extra_cfg_sig(self):
        parts = []
        for p in self.extra_corpus_paths:
            try:
                parts.append(f"{p}:{os.path.getsize(p)}")
            except OSError:
                parts.append(str(p))
        return parts

    def _cache_key(self, segs: np.ndarray) -> str:
        h = hashlib.sha256()
        h.update(self.corpus_path.encode())
        try:
            st = os.stat(self.corpus_path)
            h.update(f"{st.st_size}".encode())
        except OSError:
            pass
        extra = ""
        if self.word_bigram_betas:
            extra += f":wb{self.word_bigram_betas}"
        if self.adaptive_orders:
            extra += f":ad{self.adaptive_orders}:{self.adaptive_alphas}"
        if self.rag_channels:
            extra += f":rag{self.rag_channels}:{self.rag_chunk}:{self.rag_win}:{self.rag_topk}:{self.rag_neg_word}:{self.rag_group_rows}"
        h.update(f"{self._extra_cfg_sig()}:{self.orders}:{self.alphas}:{self.word_K}:{self.word_betas}:{self.exclude_span}:{self.holdout_bytes}{extra}".encode())
        h.update(segs.tobytes())
        return h.hexdigest()

    def _tagged_key(self, segs, tag, extra_sig=""):
        h = hashlib.sha256()
        h.update(f"{tag}:{extra_sig}:{self.corpus_path}:{self._extra_cfg_sig()}:{self.exclude_span}:{self.holdout_bytes}".encode())
        h.update(segs.tobytes())
        return h.hexdigest()

    def _combined_corpus_path(self):
        if not self.extra_corpus_paths:
            return None
        if self._combined_path and Path(self._combined_path).exists():
            return self._combined_path
        h = hashlib.sha256()
        for p in (self.corpus_path,) + self.extra_corpus_paths:
            st = os.stat(p)
            h.update(f"{p}:{st.st_size}".encode())
        h.update(f"{self.exclude_span}:{self.holdout_bytes}".encode())
        base_dir = self.cache_dir if self.cache_dir is not None else Path(self.corpus_path).parent
        base_dir.mkdir(parents=True, exist_ok=True)
        out = base_dir / f"sscf_combined_corpus_{h.hexdigest()[:20]}.raw"
        if not out.exists():
            tmp = out.with_name(out.name + ".tmp")
            total = os.path.getsize(self.corpus_path)
            ex0, ex1 = self.exclude_span
            keep_end = max(0, total - self.holdout_bytes)
            ranges = []
            if ex1 > ex0:
                if ex0 > 0:
                    ranges.append((0, min(ex0, keep_end)))
                if ex1 < keep_end:
                    ranges.append((ex1, keep_end))
            else:
                ranges.append((0, keep_end))
            with open(tmp, "wb") as fo:
                with open(self.corpus_path, "rb") as fi:
                    for a, b in ranges:
                        fi.seek(a); rem = max(0, b - a)
                        while rem > 0:
                            chunk = fi.read(min(1 << 20, rem))
                            if not chunk:
                                break
                            fo.write(chunk); rem -= len(chunk)
                fo.write(b"\x00" * 64)
                for p in self.extra_corpus_paths:
                    with open(p, "rb") as fi:
                        while True:
                            chunk = fi.read(1 << 20)
                            if not chunk:
                                break
                            fo.write(chunk)
                    fo.write(b"\x00" * 64)
            os.replace(tmp, out)
        self._combined_path = str(out)
        return self._combined_path

    def _active_corpus(self):
        if not self.extra_corpus_paths:
            return self.corpus_path, self.exclude_span, self.holdout_bytes
        return self._combined_corpus_path(), (0, 0), 0

    def _load_or_scan(self, segs, key, cache_path, scan_fn):
        if key in self._mem:
            return self._mem[key]
        if cache_path is not None and cache_path.exists():
            z = np.load(cache_path)
            out = (np.asarray(z["bits"], dtype=np.float32), np.asarray(z["meta"], dtype=np.int32))
            if out[0].shape[-1] == 8 and out[1].shape == segs.shape:
                self._mem[key] = out
                return out
        out = scan_fn()
        self._mem[key] = out
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, bits=out[0], meta=out[1])
        return out

    def scan(self, segments, use_cache=True):
        if self.retrieval_v2:
            return self.scan_v2(segments, use_cache=use_cache)
        segs = np.asarray(segments, dtype=np.uint8)
        if segs.ndim == 1:
            segs = segs[None, :]
        if segs.ndim != 2:
            raise ValueError("segments must be 1D or 2D uint8 array")
        segs = np.ascontiguousarray(segs)
        N, T = segs.shape
        key = self._cache_key(segs)
        if use_cache and key in self._mem:
            return self._mem[key]
        n_ctx_exp = len(self.alphas) + (len(self.adaptive_alphas) if self.adaptive_orders else 0) + (self.rag_channels if self.rag_channels else 0)
        n_word_exp = len(self.word_betas) + (len(self.word_bigram_betas) if self.word_bigram_betas else 0)
        cache_path = (self.cache_dir / f"{key}.npz") if self.cache_dir is not None else None
        if use_cache and cache_path is not None and cache_path.exists():
            z = np.load(cache_path)
            out = (np.asarray(z["ctx_bits"], dtype=np.float32),
                   np.asarray(z["ctx_meta"], dtype=np.int32),
                   np.asarray(z["word_bits"], dtype=np.float32),
                   np.asarray(z["word_meta"], dtype=np.int32))
            if out[0].shape == (n_ctx_exp, N, T, 8) and out[1].shape == (N, T) and out[2].shape == (n_word_exp, N, T, 8):
                self._mem[key] = out
                return out
        kind, lib = _get_corpus_memory_lib()
        if kind != "c":
            raise RuntimeError("corpus memory requires a C++ compiler (g++/clang++) for the embedded scanner")
        import ctypes
        cpath, ex_span, holdout = self._active_corpus()
        orders = np.asarray(self.orders, dtype=np.int32)
        alphas = np.asarray(self.alphas, dtype=np.float64)
        betas = np.asarray(self.word_betas, dtype=np.float64)
        ctx_bits = np.zeros((len(self.alphas), N, T, 8), dtype=np.float32)
        ctx_meta = np.zeros((N, T), dtype=np.int32)
        rc = lib.sscf_corpus_context_scan(
            cpath.encode(), ctypes.c_longlong(ex_span[0]),
            ctypes.c_longlong(ex_span[1]), ctypes.c_longlong(holdout),
            int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
            int(len(orders)), ctypes.c_void_p(orders.ctypes.data),
            int(len(alphas)), ctypes.c_void_p(alphas.ctypes.data),
            ctypes.c_void_p(ctx_bits.ctypes.data), ctypes.c_void_p(ctx_meta.ctypes.data))
        if rc != 0:
            raise RuntimeError(f"corpus context memory scan failed with code {rc}")
        word_bits = np.zeros((len(self.word_betas), N, T, 8), dtype=np.float32)
        word_meta = np.zeros((N, T), dtype=np.int32)
        rc = lib.sscf_corpus_word_scan(
            cpath.encode(), ctypes.c_longlong(ex_span[0]),
            ctypes.c_longlong(ex_span[1]), ctypes.c_longlong(holdout),
            int(N), int(T), ctypes.c_void_p(segs.ctypes.data), int(self.word_K),
            int(len(betas)), ctypes.c_void_p(betas.ctypes.data),
            ctypes.c_void_p(word_bits.ctypes.data), ctypes.c_void_p(word_meta.ctypes.data))
        if rc in (3, 5):
            word_bits[:] = 0.0; word_meta[:] = 0
        elif rc != 0:
            raise RuntimeError(f"corpus word memory scan failed with code {rc}")
        if self.word_bigram_betas:
            wb_bits, _wb_meta = self.scan_word_bigram(segs, use_cache=False)
            word_bits = np.ascontiguousarray(np.concatenate([word_bits, wb_bits], axis=0))
        if self.adaptive_orders:
            ad_bits, _ad_meta = self.scan_adaptive(segs, use_cache=False)
            ctx_bits = np.ascontiguousarray(np.concatenate([ctx_bits, ad_bits], axis=0))
        if self.rag_channels:
            rbits, _rmeta = self._rag_scan_direct(segs)
            ctx_bits = np.ascontiguousarray(np.concatenate([ctx_bits, rbits], axis=0))
        out = (ctx_bits, ctx_meta, word_bits, word_meta)
        if use_cache:
            self._mem[key] = out
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache_path, ctx_bits=ctx_bits, ctx_meta=ctx_meta,
                                    word_bits=word_bits, word_meta=word_meta)
        return out

    def bits_for_segments(self, segments):
        """Return context bit logits for the primary context expert."""
        ctx_bits, _cm, _wb, _wm = self.scan(segments)
        if self.retrieval_v2:
            idx = 1 if ctx_bits.shape[0] > 1 else 0
            return ctx_bits[idx]
        idx = self.alphas.index(1.0) if 1.0 in self.alphas else 0
        return ctx_bits[idx]

    def _v2_cache_key(self, segs: np.ndarray) -> str:
        h = hashlib.sha256()
        h.update(b"v2b:")
        h.update(self.corpus_path.encode())
        try:
            h.update(f"{os.path.getsize(self.corpus_path)}".encode())
        except OSError:
            pass
        rag_sig = f":rag{self.rag_channels}:{self.rag_chunk}:{self.rag_win}:{self.rag_topk}:{self.rag_neg_word}:{self.rag_group_rows}" if self.rag_channels else ""
        h.update(f"{self._extra_cfg_sig()}:{self.v2_orders}:{self.v2_ctx_alphas}:{self.word_K}:{self.v2_word_models}:{self.exclude_span}:{self.holdout_bytes}{rag_sig}".encode())
        h.update(segs.tobytes())
        return h.hexdigest()

    def scan_v2(self, segments, use_cache=True):
        """Multi-channel Witten-Bell char contexts + word prefix/bigram/trigram memory."""
        segs = self._segments_array(segments)
        N, T = segs.shape
        key = self._v2_cache_key(segs)
        if use_cache and key in self._mem:
            return self._mem[key]
        cache_path = (self.cache_dir / f"v2b_{key}.npz") if self.cache_dir is not None else None
        if use_cache and cache_path is not None and cache_path.exists():
            z = np.load(cache_path)
            out = (np.asarray(z["ctx_bits"], dtype=np.float32),
                   np.asarray(z["ctx_meta"], dtype=np.int32),
                   np.asarray(z["word_bits"], dtype=np.float32),
                   np.asarray(z["word_meta"], dtype=np.int32))
            if (out[0].shape == (len(self.v2_ctx_alphas) + (self.rag_channels if self.rag_channels else 0), N, T, 8) and
                    out[1].shape == (N, T) and
                    out[2].shape == (len(self.v2_word_models), N, T, 8) and
                    out[3].shape == (N, T)):
                self._mem[key] = out
                return out
        kind, lib = _get_corpus_memory_lib()
        if kind != "c":
            raise RuntimeError("corpus memory requires a C++ compiler (g++/clang++) for the embedded scanner")
        import ctypes
        cpath, ex_span, holdout = self._active_corpus()
        orders = np.asarray(self.v2_orders, dtype=np.int32)
        alphas = np.asarray(self.v2_ctx_alphas, dtype=np.float64)
        ctx_bits = np.zeros((len(self.v2_ctx_alphas), N, T, 8), dtype=np.float32)
        ctx_meta = np.zeros((N, T), dtype=np.int32)
        rc = lib.sscf_corpus_context_scan(
            cpath.encode(), ctypes.c_longlong(ex_span[0]), ctypes.c_longlong(ex_span[1]),
            ctypes.c_longlong(holdout), int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
            int(len(orders)), ctypes.c_void_p(orders.ctypes.data),
            int(len(alphas)), ctypes.c_void_p(alphas.ctypes.data),
            ctypes.c_void_p(ctx_bits.ctypes.data), ctypes.c_void_p(ctx_meta.ctypes.data))
        if rc != 0:
            raise RuntimeError(f"corpus context v2 scan failed with code {rc}")
        word_models = np.asarray(self.v2_word_models, dtype=np.float64)
        word_bits = np.zeros((len(self.v2_word_models), N, T, 8), dtype=np.float32)
        word_meta = np.zeros((N, T), dtype=np.int32)
        rc2 = lib.sscf_corpus_wordngram_scan(
            cpath.encode(), ctypes.c_longlong(ex_span[0]), ctypes.c_longlong(ex_span[1]),
            ctypes.c_longlong(holdout), int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
            int(self.word_K), int(len(word_models)), ctypes.c_void_p(word_models.ctypes.data),
            ctypes.c_void_p(word_bits.ctypes.data), ctypes.c_void_p(word_meta.ctypes.data))
        if rc2 != 0:
            raise RuntimeError(f"corpus wordngram v2 scan failed with code {rc2}")
        if self.rag_channels:
            rbits, _rmeta = self._rag_scan_direct(segs)
            ctx_bits = np.ascontiguousarray(np.concatenate([ctx_bits, rbits], axis=0))
        out = (ctx_bits, ctx_meta, word_bits, word_meta)
        if use_cache:
            self._mem[key] = out
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache_path, ctx_bits=ctx_bits, ctx_meta=ctx_meta,
                                    word_bits=word_bits, word_meta=word_meta)
        return out

    def scan_stream(self, segments, use_cache=True):
        """Scan contiguous segments as one causal stream (cross-segment context).

        The corpus-memory scanner treats a 2-D array as independent rows.  For
        contiguous stream segments we flatten to one row so retrieval contexts,
        word prefixes and query-side suffix matching can cross segment
        boundaries, then reshape channel outputs back to ``[channels, N, T, 8]``.
        """
        segs = self._segments_array(segments)
        N, T = segs.shape
        if N <= 1:
            return self.scan(segs, use_cache=use_cache)
        flat = np.ascontiguousarray(segs.reshape(1, N * T))
        ctx_bits, ctx_meta, word_bits, word_meta = self.scan(flat, use_cache=use_cache)
        return (np.ascontiguousarray(ctx_bits.reshape(ctx_bits.shape[0], N, T, 8)),
                np.ascontiguousarray(ctx_meta.reshape(N, T)),
                np.ascontiguousarray(word_bits.reshape(word_bits.shape[0], N, T, 8)),
                np.ascontiguousarray(word_meta.reshape(N, T)))

    def scan_long_stream(self, segments, use_cache=True):
        segs = self._segments_array(segments)
        N, T = segs.shape
        if N <= 1:
            return self.scan_long(segs, use_cache=use_cache)
        flat = np.ascontiguousarray(segs.reshape(1, N * T))
        bits, meta = self.scan_long(flat, use_cache=use_cache)
        return np.ascontiguousarray(bits.reshape(N, T, 8)), np.ascontiguousarray(meta.reshape(N, T))

    def scan_word_bigram_stream(self, segments, use_cache=True):
        segs = self._segments_array(segments)
        N, T = segs.shape
        if N <= 1:
            return self.scan_word_bigram(segs, use_cache=use_cache)
        flat = np.ascontiguousarray(segs.reshape(1, N * T))
        bits, meta = self.scan_word_bigram(flat, use_cache=use_cache)
        return (np.ascontiguousarray(bits.reshape(bits.shape[0], N, T, 8)),
                np.ascontiguousarray(meta.reshape(N, T)))

    def _segments_array(self, segments):
        segs = np.asarray(segments, dtype=np.uint8)
        if segs.ndim == 1:
            segs = segs[None, :]
        if segs.ndim != 2:
            raise ValueError("segments must be 1D or 2D uint8 array")
        return np.ascontiguousarray(segs)

    def scan_long(self, segments, use_cache=True):
        if not self.long_orders:
            raise ValueError("long corpus memory is not configured")
        segs = self._segments_array(segments)
        N, T = segs.shape
        key = self._tagged_key(segs, "long", f"{self.long_orders}:{self.long_alpha}")
        cache_path = (self.cache_dir / f"long_{key}.npz") if self.cache_dir is not None else None
        def scan_fn():
            kind, lib = _get_corpus_memory_lib()
            if kind != "c":
                raise RuntimeError("corpus memory requires a C++ compiler")
            import ctypes
            cpath, ex_span, holdout = self._active_corpus()
            orders = np.asarray(self.long_orders, dtype=np.int32)
            alphas = np.asarray([self.long_alpha], dtype=np.float64)
            bits = np.zeros((1, N, T, 8), dtype=np.float32)
            meta = np.zeros((N, T), dtype=np.int32)
            rc = lib.sscf_corpus_context_scan(
                cpath.encode(), ctypes.c_longlong(ex_span[0]), ctypes.c_longlong(ex_span[1]),
                ctypes.c_longlong(holdout), int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
                int(len(orders)), ctypes.c_void_p(orders.ctypes.data), 1,
                ctypes.c_void_p(alphas.ctypes.data), ctypes.c_void_p(bits.ctypes.data),
                ctypes.c_void_p(meta.ctypes.data))
            if rc != 0:
                raise RuntimeError(f"long corpus memory scan failed: {rc}")
            return bits[0], meta
        if not use_cache:
            return scan_fn()
        return self._load_or_scan(segs, key, cache_path, scan_fn)

    def scan_word_bigram(self, segments, use_cache=True):
        if not self.word_bigram_betas:
            raise ValueError("word-bigram corpus memory is not configured")
        segs = self._segments_array(segments)
        N, T = segs.shape
        key = self._tagged_key(segs, "word_bigram", f"{self.word_K}:{self.word_bigram_betas}")
        cache_path = (self.cache_dir / f"word_bigram_{key}.npz") if self.cache_dir is not None else None
        def scan_fn():
            kind, lib = _get_corpus_memory_lib()
            if kind != "c":
                raise RuntimeError("corpus memory requires a C++ compiler")
            import ctypes
            cpath, ex_span, holdout = self._active_corpus()
            betas = np.asarray(self.word_bigram_betas, dtype=np.float64)
            bits = np.zeros((len(betas), N, T, 8), dtype=np.float32)
            meta = np.zeros((N, T), dtype=np.int32)
            rc = lib.sscf_corpus_word_bigram_scan(
                cpath.encode(), ctypes.c_longlong(ex_span[0]), ctypes.c_longlong(ex_span[1]),
                ctypes.c_longlong(holdout), int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
                int(self.word_K), int(len(betas)), ctypes.c_void_p(betas.ctypes.data),
                ctypes.c_void_p(bits.ctypes.data), ctypes.c_void_p(meta.ctypes.data))
            if rc in (3, 5):
                bits[:] = 0.0; meta[:] = 0
            elif rc != 0:
                raise RuntimeError(f"word-bigram corpus memory scan failed: {rc}")
            return bits, meta
        if not use_cache:
            return scan_fn()
        return self._load_or_scan(segs, key, cache_path, scan_fn)

    def _rag_scan_direct(self, segments):
        segs = self._segments_array(segments)
        N, T = segs.shape
        kind, lib = _get_corpus_memory_lib()
        if kind != "c":
            raise RuntimeError("corpus memory requires a C++ compiler")
        import ctypes
        cpath, ex_span, holdout = self._active_corpus()
        bits = np.zeros((3, N, T, 8), dtype=np.float32)
        meta = np.zeros((N, T), dtype=np.int32)
        rc = lib.sscf_corpus_rag_scan(
            cpath.encode(), ctypes.c_longlong(ex_span[0]), ctypes.c_longlong(ex_span[1]),
            ctypes.c_longlong(holdout), int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
            int(self.rag_group_rows), int(self.rag_chunk), int(self.rag_win),
            int(self.rag_topk), float(self.rag_neg_word),
            ctypes.c_void_p(bits.ctypes.data), ctypes.c_void_p(meta.ctypes.data))
        if rc != 0:
            raise RuntimeError(f"corpus rag scan failed: {rc}")
        return bits, meta

    def scan_rag(self, segments, use_cache=False):
        return self._rag_scan_direct(segments)

    def scan_ctx_matrix(self, segments, orders, alpha_matrix, use_cache=False):
        """Causal context scan with per-channel, per-order smoothing coefficients."""
        segs = self._segments_array(segments)
        N, T = segs.shape
        orders_a = np.asarray(orders, dtype=np.int32)
        mat = np.asarray(alpha_matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[1] != len(orders_a):
            raise ValueError("alpha_matrix must be [n_channels, n_orders]")
        kind, lib = _get_corpus_memory_lib()
        if kind != "c":
            raise RuntimeError("corpus memory requires a C++ compiler")
        import ctypes
        cpath, ex_span, holdout = self._active_corpus()
        bits = np.zeros((mat.shape[0], N, T, 8), dtype=np.float32)
        meta = np.zeros((N, T), dtype=np.int32)
        rc = lib.sscf_corpus_context_matrix_scan(
            cpath.encode(), ctypes.c_longlong(ex_span[0]), ctypes.c_longlong(ex_span[1]),
            ctypes.c_longlong(holdout), int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
            int(len(orders_a)), ctypes.c_void_p(orders_a.ctypes.data),
            int(mat.shape[0]), ctypes.c_void_p(mat.ctypes.data),
            ctypes.c_void_p(bits.ctypes.data), ctypes.c_void_p(meta.ctypes.data))
        if rc != 0:
            raise RuntimeError(f"corpus context matrix scan failed: {rc}")
        return bits, meta

    def scan_adaptive(self, segments, use_cache=True):
        """Causal in-stream adaptive PPM scan (only already-observed stream bytes)."""
        if not self.adaptive_orders:
            raise ValueError("adaptive in-stream memory is not configured")
        segs = self._segments_array(segments)
        N, T = segs.shape
        key = self._tagged_key(segs, "adaptive", f"{self.adaptive_orders}:{self.adaptive_alphas}")
        cache_path = (self.cache_dir / f"adaptive_{key}.npz") if self.cache_dir is not None else None
        def scan_fn():
            kind, lib = _get_corpus_memory_lib()
            if kind != "c":
                raise RuntimeError("corpus memory requires a C++ compiler")
            import ctypes
            orders = np.asarray(self.adaptive_orders, dtype=np.int32)
            alphas = np.asarray(self.adaptive_alphas, dtype=np.float64)
            bits = np.zeros((len(alphas), N, T, 8), dtype=np.float32)
            meta = np.zeros((N, T), dtype=np.int32)
            rc = lib.sscf_corpus_adaptive_scan(
                int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
                int(len(orders)), ctypes.c_void_p(orders.ctypes.data),
                int(len(alphas)), ctypes.c_void_p(alphas.ctypes.data),
                ctypes.c_void_p(bits.ctypes.data), ctypes.c_void_p(meta.ctypes.data))
            if rc != 0:
                raise RuntimeError(f"adaptive corpus memory scan failed: {rc}")
            return bits, meta
        if not use_cache:
            return scan_fn()
        return self._load_or_scan(segs, key, cache_path, scan_fn)

    def router_expert_bits(self, segments, name):
        if name == "corpus_memory":
            return self.bits_for_segments(segments)
        if name == "corpus_memory_long":
            bits, _meta = self.scan_long(segments)
            return bits
        if name == "corpus_memory_word_bigram":
            bits, _meta = self.scan_word_bigram(segments)
            return bits[0]
        if name.startswith("corpus_memory_v2_ctx"):
            idx = int(name.rsplit("ctx", 1)[-1])
            return self.scan_v2(segments)[0][idx]
        if name.startswith("corpus_memory_v2_word"):
            idx = int(name.rsplit("word", 1)[-1])
            return self.scan_v2(segments)[2][idx]
        raise ValueError(f"unknown corpus memory expert: {name}")


DEFAULT_DYNAMIC_EVAL_CONFIG = {
    "enabled": False,
    "modules": ("notokenlm", "bytelm"),
    "lr": 1e-4,
    "optimizer": "sgd",
    "block": 256,
    "steps": 1,
    "max_grad_norm": 1.0,
    "loss_scale": 1.0,
    "weight_decay": 0.0,
    "nt_views": "all",
    "freeze_patcher": True,
    "restore_after": True,
}


def normalize_dynamic_eval_config(cfg=None):
    out = dict(DEFAULT_DYNAMIC_EVAL_CONFIG)
    if isinstance(cfg, dict):
        out.update({k: v for k, v in cfg.items() if k in out})
    out["enabled"] = bool(out.get("enabled", False))
    mods = out.get("modules") or ()
    if isinstance(mods, str):
        mods = [x.strip().lower() for x in mods.split(",") if x.strip()]
    out["modules"] = tuple(str(x).strip().lower() for x in mods if str(x).strip())
    bad = [m for m in out["modules"] if m not in ("canonical", "notokenlm", "bytelm")]
    if bad:
        raise ValueError(f"unknown dynamic-eval modules: {bad}")
    out["lr"] = float(out.get("lr", 1e-4))
    out["optimizer"] = str(out.get("optimizer", "sgd")).lower()
    if out["optimizer"] not in ("sgd", "adamw"):
        raise ValueError("dynamic_eval.optimizer must be 'sgd' or 'adamw'")
    out["block"] = max(2, int(out.get("block", 256)))
    out["steps"] = max(1, int(out.get("steps", 1)))
    out["max_grad_norm"] = float(out.get("max_grad_norm", 1.0))
    out["loss_scale"] = float(out.get("loss_scale", 1.0))
    out["weight_decay"] = float(out.get("weight_decay", 0.0))
    ntv = out.get("nt_views", "all")
    if isinstance(ntv, str) and ntv.strip().lower() != "all":
        ntv = [x.strip() for x in ntv.split(",") if x.strip()]
    out["nt_views"] = ntv
    out["freeze_patcher"] = bool(out.get("freeze_patcher", True))
    out["restore_after"] = bool(out.get("restore_after", True))
    if out["lr"] < 0 or out["loss_scale"] < 0:
        raise ValueError("dynamic_eval lr/loss_scale must be non-negative")
    return out


def normalize_extra_router_views(cfg):
    """Validate/normalize optional inference-only extra router views."""
    if not cfg:
        return []
    if isinstance(cfg, (str, bytes)):
        try:
            cfg = json.loads(cfg)
        except Exception:
            return []
    if isinstance(cfg, dict):
        cfg = [dict(v, _name=k) if isinstance(v, dict) else v for k, v in cfg.items()]
    if not isinstance(cfg, (list, tuple)):
        return []
    out = []
    seen = set()
    for i, v in enumerate(cfg):
        if not isinstance(v, dict):
            continue
        kind = str(v.get("kind", "notokenlm"))
        if kind not in ("notokenlm", "bytelm_local64"):
            raise ValueError(f"unsupported extra router view kind: {kind}")
        vid = str(v.get("id") or f"extra_{kind}_{i}")
        if vid in seen:
            raise ValueError(f"duplicate extra router view id: {vid}")
        seen.add(vid)
        v = dict(v); v["id"] = vid; v["kind"] = kind
        v["bit_temperature"] = float(v.get("bit_temperature", 1.0))
        if kind == "notokenlm":
            if "theta" not in v:
                raise ValueError(f"extra notokenlm view {vid} requires theta")
            v["theta"] = float(v["theta"])
        else:
            v["local_window"] = int(v.get("local_window", 64))
        out.append(v)
    return out


DEFAULT_BACKBONE_STREAM_CONTEXT_CONFIG = {
    "enabled": False,
    "canonical": 1024,
    "notokenlm": 1024,
    "bytelm": 256,
    "bytelm_local": 128,
    "canonical_state_carry": False,
    "notokenlm_full_stream": False,
    "full_stream_retrieval": False,
    "full_byte_alignment": False,
}


def normalize_backbone_stream_context_config(cfg=None):
    """Runtime/config block for causal contiguous-stream backbone context."""
    out = dict(DEFAULT_BACKBONE_STREAM_CONTEXT_CONFIG)
    if isinstance(cfg, bool):
        out["enabled"] = bool(cfg)
    elif isinstance(cfg, dict):
        out.update({k: v for k, v in cfg.items() if k in out})
    out["enabled"] = bool(out.get("enabled", False))
    for k in ("canonical", "notokenlm", "bytelm", "bytelm_local"):
        out[k] = max(0, int(out.get(k, DEFAULT_BACKBONE_STREAM_CONTEXT_CONFIG[k])))
    for k in ("canonical_state_carry", "notokenlm_full_stream", "full_stream_retrieval", "full_byte_alignment"):
        out[k] = bool(out.get(k, False))
    return out


DEFAULT_ONLINE_ADAPTATION_CONFIG = {
    "enabled": False,
    "lr": 2e-3,
    "weight_decay": 0.01,
    "strategy_alpha": 1.0,
    "strategy_gamma": 0.995,
    "base_prior": 2.0,
    "use_bias_strategy": True,
    "use_feature_strategy": False,
    "feature_lr": 0.05,
    "feature_eps": 1.0,
    "per_bit": False,
    "update_rule": "sgd",
    "accumulate_grad": False,
    "rms_decay": 0.95,
    "max_grad_norm": 1.0,
    "temperature_grid": (0.92, 1.08),
    "update_every": 1,
}


def normalize_online_adaptation_config(cfg=None):
    out = dict(DEFAULT_ONLINE_ADAPTATION_CONFIG)
    if isinstance(cfg, dict):
        out.update({k: v for k, v in cfg.items() if k in out})
    out["enabled"] = bool(out.get("enabled", False))
    out["lr"] = float(out.get("lr", 2e-3))
    out["weight_decay"] = float(out.get("weight_decay", 0.01))
    out["strategy_alpha"] = float(out.get("strategy_alpha", 1.0))
    out["strategy_gamma"] = float(out.get("strategy_gamma", 0.995))
    out["base_prior"] = float(out.get("base_prior", 2.0))
    out["use_bias_strategy"] = bool(out.get("use_bias_strategy", True))
    out["use_feature_strategy"] = bool(out.get("use_feature_strategy", False))
    out["feature_lr"] = float(out.get("feature_lr", 0.05))
    out["feature_eps"] = float(out.get("feature_eps", 1.0))
    out["per_bit"] = bool(out.get("per_bit", False))
    rule = str(out.get("update_rule", "sgd")).strip().lower()
    if rule not in ("sgd", "adagrad", "rmsprop"):
        raise ValueError("online adaptation update_rule must be sgd/adagrad/rmsprop")
    out["update_rule"] = rule
    out["accumulate_grad"] = bool(out.get("accumulate_grad", False))
    out["rms_decay"] = float(out.get("rms_decay", 0.95))
    out["max_grad_norm"] = float(out.get("max_grad_norm", 1.0))
    out["temperature_grid"] = tuple(float(x) for x in (out.get("temperature_grid") or ()))
    out["update_every"] = max(1, int(out.get("update_every", 1)))
    if out["lr"] < 0 or out["weight_decay"] < 0:
        raise ValueError("online adaptation lr/weight_decay must be non-negative")
    if not (0.0 < out["strategy_gamma"] <= 1.0):
        raise ValueError("online adaptation strategy_gamma must be in (0,1]")
    if out["strategy_alpha"] < 0:
        raise ValueError("online adaptation strategy_alpha must be non-negative")
    if out["feature_lr"] < 0 or out["feature_eps"] <= 0:
        raise ValueError("online feature adaptation lr must be >=0 and eps >0")
    return out


class CausalRetrievalFusionHead(torch.nn.Module):
    """Small residual cached-feature fusion head over router+retrieval features."""
    def __init__(self, fin=39, hid=128):
        super().__init__()
        self.fin = int(fin); self.hid = int(hid)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(self.fin, self.hid), torch.nn.GELU(),
            torch.nn.Linear(self.hid, self.hid), torch.nn.GELU(),
            torch.nn.Linear(self.hid, 1))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, r):
        return r + self.net(x).squeeze(-1)

    def forward_online(self, x_bits, r_bits, y_bits, cfg=None):
        """Strictly causal test-time adaptation without offline training.

        Adapts the fusion head during the observed stream using only already-seen
        bytes.  Supports the original shared last-layer SGD adapter, optional
        per-bit last-layer weights, AdaGrad/RMSprop update rules, accumulated
        gradients over ``update_every`` bytes, and an optional online per-bit
        feature adapter.  Output for byte t is produced before observing
        y_bits[:, t]; updates from byte t affect only t+1 onward.
        """
        cfg = normalize_online_adaptation_config(cfg)
        dev = x_bits.device
        B, T, _bits, fin = x_bits.shape
        with torch.no_grad():
            h = x_bits.float()
            for layer in list(self.net)[:-1]:
                h = layer(h)
            w_prior = self.net[-1].weight.detach().float().to(dev).reshape(-1)
            b_prior = self.net[-1].bias.detach().float().to(dev).reshape(-1)[:1]
            base_resid = (h @ w_prior) + b_prior  # [B,T,8]
            r = r_bits.float()
            y = y_bits.float()
            z_base = r + base_resid
            use_bias = bool(cfg["use_bias_strategy"])
            use_feat = bool(cfg["use_feature_strategy"])
            per_bit = bool(cfg["per_bit"])
            rule = str(cfg["update_rule"])
            accum = bool(cfg["accumulate_grad"])
            temps = tuple(cfg["temperature_grid"])
            n_strat = 2 + (1 if use_bias else 0) + (1 if use_feat else 0) + len(temps)
            lw = torch.zeros((B, n_strat), device=dev, dtype=torch.float32)
            lw[:, 0] = float(cfg["base_prior"])
            m = lw.max(dim=-1, keepdim=True).values
            lw = lw - (m + torch.log2(torch.exp2(lw - m).sum(dim=-1, keepdim=True)))
            if per_bit:
                w_full = w_prior.view(1, 1, -1).expand(B, 8, -1).clone()
                b_full = b_prior.view(1, 1).expand(B, 8).clone()
            else:
                w_full = w_prior.unsqueeze(0).expand(B, -1).clone()
                b_full = b_prior.expand(B).clone()
            b_bias = b_prior.expand(B).clone()
            w_ref = w_full.clone()
            b_ref = b_full.clone()
            H = w_prior.numel()
            if rule in ("adagrad", "rmsprop"):
                agw = torch.full_like(w_full, 1e-3); agb = torch.full_like(b_full, 1e-3)
            else:
                agw = agb = None

            if use_feat:
                wf = torch.zeros((B, 8, fin), device=dev, dtype=torch.float32)
                bf = torch.zeros((B, 8), device=dev, dtype=torch.float32)
                agf = torch.full((B, 8, fin), float(cfg["feature_eps"]), device=dev, dtype=torch.float32)
                agfb = torch.full((B, 8), float(cfg["feature_eps"]), device=dev, dtype=torch.float32)
            else:
                wf = bf = agf = agfb = None
            outs = []
            lr = float(cfg["lr"])
            wd = float(cfg["weight_decay"])
            strat_alpha = float(cfg["strategy_alpha"])
            strat_gamma = float(cfg["strategy_gamma"])
            max_gn = float(cfg["max_grad_norm"])
            upd = int(cfg["update_every"])
            feat_lr = float(cfg["feature_lr"])
            inv_ln2 = 1.4426950408889634
            if accum:
                g_w_acc = torch.zeros_like(w_full)
                g_b_acc = torch.zeros_like(b_full)
                g_f_acc = torch.zeros_like(wf) if use_feat else None
                g_fb_acc = torch.zeros_like(bf) if use_feat else None
                g_count = 0
            def _apply_update(gw, gb, agw_, agb_, w, b, ref_w, ref_b, upd_lr):
                if rule == "adagrad":
                    agw_.addcmul_(gw, gw)
                    agb_.addcmul_(gb, gb)
                    gw = gw / (agw_.sqrt() + 1e-8)
                    gb = gb / (agb_.sqrt() + 1e-8)
                elif rule == "rmsprop":
                    dec = float(cfg["rms_decay"])
                    agw_.mul_(dec).addcmul_(gw, gw, value=1.0 - dec)
                    agb_.mul_(dec).addcmul_(gb, gb, value=1.0 - dec)
                    gw = gw / (agw_.sqrt() + 1e-8)
                    gb = gb / (agb_.sqrt() + 1e-8)
                if max_gn > 0:
                    if gw.ndim == 3:
                        gn = gw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                        gw = gw * torch.minimum(torch.ones_like(gn), max_gn / gn)
                    else:
                        gn = gw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                        gw = gw * torch.minimum(torch.ones_like(gn), max_gn / gn)
                    gb = torch.clamp(gb, -max_gn, max_gn)
                w.mul_(1.0 - upd_lr * wd).add_(ref_w, alpha=upd_lr * wd).add_(gw, alpha=-upd_lr)
                b.mul_(1.0 - upd_lr * wd).add_(ref_b, alpha=upd_lr * wd).add_(gb, alpha=-upd_lr)
            for t in range(T):
                h_t = h[:, t]                     # [B,8,H]
                r_t = r[:, t]                     # [B,8]
                z0 = z_base[:, t]                 # [B,8]
                if per_bit:
                    zf = r_t + (h_t * w_full).sum(dim=-1) + b_full
                else:
                    zf = r_t + torch.einsum("bhd,bd->bh", h_t, w_full) + b_full[:, None]
                z_bias = z0 + (b_bias - b_prior)[:, None]
                if use_feat:
                    x_t = x_bits[:, t].float()
                    z_feat = r_t + torch.einsum("bhf,bhf->bh", x_t, wf) + bf
                zs = [z0, zf]
                if use_bias:
                    zs.append(z_bias)
                if use_feat:
                    zs.append(z_feat)
                for temp in temps:
                    zs.append(float(temp) * z0)
                zs = torch.stack(zs, dim=1)       # [B,S,8]
                if t == 0:
                    out_t = r_t.clone()
                else:
                    lm = lw.max(dim=-1, keepdim=True).values
                    sw = torch.exp2(lw - lm)
                    sw = sw / sw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    ps = torch.sigmoid(zs.clamp(-30.0, 30.0))
                    pmix = (sw.unsqueeze(-1) * ps).sum(dim=1).clamp(1e-7, 1.0 - 1e-7)
                    out_t = torch.log(pmix / (1.0 - pmix))
                outs.append(out_t)
                # causal update: only observed y[:,t] enters future predictions
                y_t = y[:, t]
                ps = torch.sigmoid(zs.clamp(-30.0, 30.0))
                ll = (y_t.unsqueeze(1) * torch.log(ps.clamp_min(1e-7)) +
                      (1.0 - y_t.unsqueeze(1)) * torch.log((1.0 - ps).clamp_min(1e-7))).sum(dim=-1) * inv_ln2
                lw = lw + strat_alpha * ll
                lm = lw.max(dim=-1, keepdim=True).values
                lw = lw - (lm + torch.log2(torch.exp2(lw - lm).sum(dim=-1, keepdim=True).clamp_min(1e-30)))
                lw = lw * strat_gamma
                lm = lw.max(dim=-1, keepdim=True).values
                lw = lw - (lm + torch.log2(torch.exp2(lw - lm).sum(dim=-1, keepdim=True).clamp_min(1e-30)))
                # hidden last-layer gradient (causal: uses current observed y_t only)
                pf = torch.sigmoid(zf.clamp(-30.0, 30.0))
                err = pf - y_t
                if per_bit:
                    gw = err.unsqueeze(-1) * h_t
                    gb = err
                else:
                    gw = torch.einsum("bh,bhd->bd", err, h_t) / 8.0
                    gb = err.mean(dim=-1)
                if use_feat:
                    pef = torch.sigmoid(z_feat.clamp(-30.0, 30.0))
                    errf = pef - y_t
                    gf = errf.unsqueeze(-1) * x_t
                    gfb = errf
                if accum:
                    g_w_acc.add_(gw); g_b_acc.add_(gb); g_count += 1
                    if use_feat:
                        g_f_acc.add_(gf); g_fb_acc.add_(gfb)
                do_update = ((t + 1) % upd == 0) or (t == T - 1)
                if do_update:
                    if accum:
                        scale = 1.0 / max(1, g_count)
                        cur_gw = g_w_acc * scale; cur_gb = g_b_acc * scale
                        if use_feat:
                            cur_gf = g_f_acc * scale; cur_gfb = g_fb_acc * scale
                        g_w_acc.zero_(); g_b_acc.zero_(); g_count = 0
                        if use_feat:
                            g_f_acc.zero_(); g_fb_acc.zero_()
                    else:
                        cur_gw, cur_gb = gw, gb
                        if use_feat:
                            cur_gf, cur_gfb = gf, gfb
                    _apply_update(cur_gw, cur_gb, agw, agb, w_full, b_full, w_ref, b_ref, lr)
                    if use_bias:
                        pb = torch.sigmoid(z_bias.clamp(-30.0, 30.0))
                        eb = pb - y_t
                        gbb = eb.mean(dim=-1)
                        if max_gn > 0:
                            gbb = torch.clamp(gbb, -max_gn, max_gn)
                        b_bias = b_bias - (2.0 * lr) * gbb - lr * wd * (b_bias - b_prior)
                    if use_feat:
                        agf.addcmul_(cur_gf, cur_gf)
                        agfb.addcmul_(cur_gfb, cur_gfb)
                        wf = wf - feat_lr * cur_gf / (agf.sqrt() + 1e-8)
                        bf = bf - feat_lr * cur_gfb / (agfb.sqrt() + 1e-8)
                        if wd > 0:
                            wf = wf * (1.0 - feat_lr * wd * 0.01)
            return torch.stack(outs, dim=1)

    @staticmethod
    def build_features(router, experts, ctx_bits, ctx_meta, word_bits, word_meta, y):
        router = router.float()
        ctx_bits = [c.float() for c in ctx_bits]
        word_bits = [w.float() for w in word_bits]
        yf = y.float()
        N, T, _ = router.shape
        order = (ctx_meta >> 24).float() / 16.0
        count = torch.log1p((ctx_meta & 0xffffff).float()) / 10.0
        cov = ((ctx_meta & 0xffffff) > 0).float()
        wlen = (word_meta >> 24).float() / 16.0
        wcount = torch.log1p((word_meta & 0xffffff).float()) / 10.0
        wcov = ((word_meta & 0xffffff) > 0).float()
        order = order[:, :, None].expand(-1, -1, 8)
        count = count[:, :, None].expand(-1, -1, 8)
        cov = cov[:, :, None].expand(-1, -1, 8)
        wlen = wlen[:, :, None].expand(-1, -1, 8)
        wcount = wcount[:, :, None].expand(-1, -1, 8)
        wcov = wcov[:, :, None].expand(-1, -1, 8)
        ctx1 = ctx_bits[1]; word0 = word_bits[0]
        corder = (ctx_meta >> 24).float()[:, :, None]
        wlen_i = (word_meta >> 24).float()[:, :, None]
        wcnt_i = (word_meta & 0xffffff).float()[:, :, None]
        yb = (yf > 0.5)
        pref = torch.zeros((N, T, 8, 7), device=router.device, dtype=torch.float32)
        for b in range(1, 8):
            for j in range(b):
                pref[:, :, b, j] = yb[:, :, j].float()
        bitoh = torch.eye(8, device=router.device, dtype=torch.float32).view(1, 1, 8, 8).expand(N, T, 8, 8)
        e = experts.float().permute(0, 2, 3, 1)
        stats = torch.stack([e.mean(-1), e.std(-1, unbiased=False), e.amax(-1), e.amin(-1)], -1)
        feats = [router.unsqueeze(-1)] + [c.unsqueeze(-1) for c in ctx_bits] + [w.unsqueeze(-1) for w in word_bits]
        feats += [pref, bitoh, stats,
                  order.unsqueeze(-1), count.unsqueeze(-1), cov.unsqueeze(-1),
                  wlen.unsqueeze(-1), wcount.unsqueeze(-1), wcov.unsqueeze(-1),
                  (ctx1 * (corder >= 8).float()).unsqueeze(-1),
                  (ctx1 * (corder >= 12).float()).unsqueeze(-1),
                  (ctx1 * ((ctx_meta & 0xffffff) < 10).float()[:, :, None]).unsqueeze(-1),
                  (ctx1 * ((ctx_meta & 0xffffff) >= 100).float()[:, :, None]).unsqueeze(-1),
                  (word0 * (wlen_i >= 4).float()).unsqueeze(-1),
                  (word0 * (wlen_i >= 6).float()).unsqueeze(-1),
                  (word0 * (wcnt_i < 100).float()).unsqueeze(-1)]
        return torch.cat(feats, -1).contiguous()


class CausalBitSequenceFusionHead(torch.nn.Module):
    """Causal bit-level recurrent sequence fusion head.

    Consumes the cached feature slice of each bit position together with the
    already-observed previous byte's bits and a bit-position embedding.  Eight
    bit streams are processed independently per byte (shared GRU weights), so
    output for bit ``b`` never sees features for later bits of the same byte;
    the only cross-byte state is the causal GRU recurrence over earlier bytes.
    """

    is_sequence_head = True
    kind = "bit_sequence_gru"

    def __init__(self, fin=39, hid=96, num_layers=1, dropout=0.0):
        super().__init__()
        self.fin = int(fin)
        self.hid = int(hid)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        dim_in = self.fin + 8 + 8
        self.inp = torch.nn.Sequential(
            torch.nn.Linear(dim_in, self.hid), torch.nn.GELU(),
            torch.nn.Dropout(self.dropout),
            torch.nn.Linear(self.hid, self.hid), torch.nn.GELU(),
        )
        self.gru = torch.nn.GRU(self.hid, self.hid, num_layers=self.num_layers,
                                batch_first=True, dropout=self.dropout if self.num_layers > 1 else 0.0)
        self.out = torch.nn.Linear(self.hid, 1)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    def _seq_forward(self, x, prev_bits):
        # x [B,T,8,F]; prev_bits [B,T,8] -> residual [B,T,8]
        B, T, _, Fdim = x.shape
        dev = x.device
        eye = torch.eye(8, device=dev, dtype=x.dtype).view(1, 1, 8, 8).expand(B, T, 8, 8)
        prev = prev_bits.unsqueeze(2).expand(B, T, 8, 8)
        z = torch.cat([x, prev, eye], dim=-1)                     # [B,T,8,F+16]
        z = self.inp(z).reshape(B * 8, T, self.hid)
        out, _state = self.gru(z)
        out = self.out(out).reshape(B, 8, T).permute(0, 2, 1)     # [B,T,8]
        return out

    def forward(self, x, r, y_bits=None, stream_carry=False):
        """Return full byte-bit logits [B,T,8] with causal GRU correction."""
        B, T, _, Fdim = x.shape
        dev = x.device
        if stream_carry and B > 1:
            xs = x.reshape(1, B * T, 8, Fdim)
            rs = r.reshape(1, B * T, 8)
            ys = y_bits.reshape(1, B * T, 8) if y_bits is not None else None
            if ys is None:
                raise ValueError("sequence head requires observed bit labels for previous-byte state")
            prev = torch.zeros_like(ys)
            if B * T > 1:
                prev[:, 1:, :] = ys[:, :-1, :].float()
            out = self._seq_forward(xs.float(), prev)
            return (rs.float() + out).reshape(B, T, 8)
        xf = x.float()
        if y_bits is None:
            prev = torch.zeros((B, T, 8), device=dev, dtype=torch.float32)
        else:
            yf = y_bits.float()
            prev = torch.zeros_like(yf)
            if T > 1:
                prev[:, 1:, :] = yf[:, :-1, :]
        out = self._seq_forward(xf, prev)
        return r.float() + out


DEFAULT_CONTEXT_ROUTER_CONFIG = {
    "enabled": False,
    "alpha_bucket": 1.0,
    "gamma_bucket": 0.98,
    "beta": 0.5,
    "num_classes": 6,
}


def normalize_context_router_config(cfg=None):
    out = dict(DEFAULT_CONTEXT_ROUTER_CONFIG)
    if isinstance(cfg, bool):
        out["enabled"] = bool(cfg)
    elif isinstance(cfg, dict):
        out.update({k: v for k, v in cfg.items() if k in out})
    out["enabled"] = bool(out.get("enabled", False))
    out["alpha_bucket"] = float(out.get("alpha_bucket", 1.0))
    out["gamma_bucket"] = float(out.get("gamma_bucket", 0.98))
    out["beta"] = float(out.get("beta", 0.5))
    out["num_classes"] = max(1, int(out.get("num_classes", 6)))
    if out["alpha_bucket"] < 0 or out["beta"] < 0:
        raise ValueError("context router alpha_bucket/beta must be non-negative")
    if not (0.0 < out["gamma_bucket"] <= 1.0):
        raise ValueError("context router gamma_bucket must be in (0,1]")
    return out


DEFAULT_EXPERT_TEMPERATURE_CONFIG = {
    "enabled": False,
    "lr": 0.01,
    "weight_decay": 0.01,
    "per_bit": True,
    "a_min": 0.25,
    "a_max": 4.0,
    "b_max": 4.0,
}


def normalize_expert_temperature_config(cfg=None):
    out = dict(DEFAULT_EXPERT_TEMPERATURE_CONFIG)
    if isinstance(cfg, bool):
        out["enabled"] = bool(cfg)
    elif isinstance(cfg, dict):
        out.update({k: v for k, v in cfg.items() if k in out})
    out["enabled"] = bool(out.get("enabled", False))
    out["lr"] = float(out.get("lr", 0.01))
    out["weight_decay"] = float(out.get("weight_decay", 0.01))
    out["per_bit"] = bool(out.get("per_bit", True))
    out["a_min"] = float(out.get("a_min", 0.25))
    out["a_max"] = float(out.get("a_max", 4.0))
    out["b_max"] = float(out.get("b_max", 4.0))
    if out["lr"] < 0 or out["weight_decay"] < 0:
        raise ValueError("expert temperature lr/weight_decay must be non-negative")
    if not (0.0 < out["a_min"] < 1.0 < out["a_max"]):
        raise ValueError("expert temperature requires 0 < a_min < 1 < a_max")
    return out


def byte_context_class(byte_values):
    """Causal coarse byte class: space, lower, upper, digit, punct, other."""
    b = np.asarray(byte_values, dtype=np.int32)
    cls = np.full(b.shape, 4, dtype=np.int32)
    cls[b == 32] = 0
    cls[(b == 10) | (b == 13) | (b == 9)] = 0
    cls[(b >= 97) & (b <= 122)] = 1
    cls[(b >= 65) & (b <= 90)] = 2
    cls[(b >= 48) & (b <= 57)] = 3
    cls[(b >= 128)] = 5
    return cls


def byte_context_classes_from_bits(y_bits):
    """Derive previous-byte context classes from causal target bit labels."""
    y = np.asarray(y_bits, dtype=np.float32)
    flat = y.reshape(-1)
    T = flat.size // 8
    bits = flat[:T * 8].reshape(T, 8) > 0.5
    shifts = np.array([128, 64, 32, 16, 8, 4, 2, 1], dtype=np.int32)
    bytes_arr = (bits.astype(np.int32) * shifts).sum(-1)
    cls = np.zeros(T, dtype=np.int32)
    if T > 1:
        cls[1:] = byte_context_class(bytes_arr[:-1])
    return cls


def online_expert_temperature_numpy(z_experts, y, cfg=None):
    """Causal per-expert online Platt/temperature adaptation (numpy path)."""
    cfg = normalize_expert_temperature_config(cfg)
    z = np.asarray(z_experts, dtype=np.float32)
    if z.ndim == 1:
        z = z[None, :]
    if z.ndim == 3:
        E0, T0, B0 = z.shape
        if B0 != 8:
            raise ValueError("z bit dimension must be 8")
        z = z.reshape(E0, T0 * 8)
    E, T8 = z.shape
    if T8 % 8 != 0:
        raise ValueError("z length must be divisible by 8")
    T = T8 // 8
    yb = np.asarray(y, dtype=np.float32).reshape(T, 8)
    zb = z.reshape(E, T, 8)
    per_bit = bool(cfg["per_bit"])
    if per_bit:
        a = np.ones((E, 8), dtype=np.float32); b = np.zeros((E, 8), dtype=np.float32)
    else:
        a = np.ones((E, 1), dtype=np.float32); b = np.zeros((E, 1), dtype=np.float32)
    out = np.zeros_like(zb)
    lr = float(cfg["lr"]); wd = float(cfg["weight_decay"])
    a_min, a_max, b_max = float(cfg["a_min"]), float(cfg["a_max"]), float(cfg["b_max"])
    for t in range(T):
        zt = zb[:, t, :]  # [E,8]
        zc = a * zt + b
        out[:, t, :] = np.clip(zc, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-np.clip(zc, -30.0, 30.0)))
        err = p - yb[t][None, :]  # [E,8]
        if per_bit:
            ga = err * zt; gb = err
        else:
            ga = (err * zt).mean(-1, keepdims=True); gb = err.mean(-1, keepdims=True)
        a = np.clip(a - lr * ga - lr * wd * (a - 1.0), a_min, a_max)
        b = np.clip(b - lr * gb - lr * wd * b, -b_max, b_max)
    return out.reshape(E, T8)


def _log2sumexp2_np(x, axis=-1, keepdims=True):
    m = np.max(x, axis=axis, keepdims=True)
    s = np.sum(np.exp2(x - m), axis=axis, keepdims=True)
    out = m + np.log2(np.maximum(s, 1e-30))
    return out if keepdims else np.squeeze(out, axis=axis)


def bayes_tier_router_context(z_experts, y, alpha, gamma, priors, context_classes,
                              alpha_bucket=1.0, gamma_bucket=0.98, beta=0.5,
                              num_classes=6):
    """Hierarchical per-bit-position + previous-byte-class Bayesian router."""
    z = np.asarray(z_experts, dtype=np.float32)
    if z.ndim == 1:
        z = z[None, :]
    if z.ndim == 3:
        E0, T0, B0 = z.shape
        if B0 != 8:
            raise ValueError("z bit dimension must be 8")
        z = z.reshape(E0, T0 * 8)
    E, T8 = z.shape
    if T8 % 8 != 0:
        raise ValueError("z length must be divisible by 8")
    T = T8 // 8
    yb = np.asarray(y, dtype=np.float32).reshape(T, 8)
    zb = z.reshape(E, T, 8)  # [E,T,8]
    if priors is None:
        pr = np.zeros(E, dtype=np.float32); pr[0] = 1.0
    else:
        pr = np.asarray(priors, dtype=np.float32).copy()
    lw = np.broadcast_to(pr[None, :, None], (8, E, 1)).copy()  # [8,E,1]
    lw = lw - _log2sumexp2_np(lw, axis=1, keepdims=True)
    bucket = np.zeros((8, num_classes, E), dtype=np.float32)
    cc = np.asarray(context_classes, dtype=np.int64).reshape(-1)
    if cc.size != T:
        raise ValueError("context_classes length mismatch")
    out = np.zeros((T, 8), dtype=np.float32)
    for t in range(T):
        c = int(cc[t])
        eff = lw + float(beta) * bucket[:, c, :, None]  # [8,E,1]
        eff = eff - _log2sumexp2_np(eff, axis=1, keepdims=True)
        w = np.exp2(eff)[:, :, 0]  # [8,E]
        zt = zb[:, t, :].T  # [8,E]
        p = 1.0 / (1.0 + np.exp(-np.clip(zt, -30.0, 30.0)))
        pmix = np.sum(w * p, axis=1)
        pmix = np.clip(pmix, 1e-9, 1.0 - 1e-9)
        out[t, :] = np.log(pmix / (1.0 - pmix))
        yt = yb[t]  # [8]
        pt = np.where(yt[:, None] > 0.5, p, 1.0 - p)
        ll = np.log2(np.clip(pt, 1e-12, 1.0))  # [8,E]
        lw = lw + float(alpha) * ll[:, :, None]
        lw = lw - _log2sumexp2_np(lw, axis=1, keepdims=True)
        if gamma < 1.0:
            lw = lw * float(gamma)
            lw = lw - _log2sumexp2_np(lw, axis=1, keepdims=True)
        # update bucket offset for this byte class
        bucket[:, c, :] = bucket[:, c, :] + float(alpha_bucket) * ll
        bucket[:, c, :] -= bucket[:, c, :].mean(axis=1, keepdims=True)
        if gamma_bucket < 1.0:
            bucket[:, c, :] *= float(gamma_bucket)
        bucket = np.clip(bucket, -8.0, 8.0)
    return out.reshape(-1).astype(np.float32)


def bayes_tier_router(z_experts, y, alpha=0.25, gamma=1.0, priors=None):
    z = np.ascontiguousarray(z_experts, dtype=np.float32)
    if z.ndim == 1:
        z = z[None, :]
    E, T = z.shape
    y = np.ascontiguousarray(y, dtype=np.float32)
    if len(y) != T:
        raise ValueError("y length must match T")
    if priors is None:
        pr = np.zeros(E, dtype=np.float32); pr[0] = 1.0
    else:
        pr = np.ascontiguousarray(priors, dtype=np.float32)
        if len(pr) != E:
            raise ValueError("priors length must match E")
    out = np.zeros(T, dtype=np.float32)
    kind, lib = _get_kernels()
    if kind == "c":
        import ctypes
        lib.bayes_mix(ctypes.c_void_p(z.ctypes.data), E, T, ctypes.c_void_p(y.ctypes.data),
                      float(alpha), float(gamma), ctypes.c_void_p(pr.ctypes.data),
                      ctypes.c_void_p(out.ctypes.data))
        return out
    lw = np.asarray(pr, dtype=np.float64).copy()
    lw -= np.log2(np.exp2(lw).sum())
    for t in range(T):
        p = 1.0 / (1.0 + np.exp(-np.clip(z[:, t], -30, 30)))
        pmix = float((np.exp2(lw) * p).sum())
        pmix = min(1 - 1e-9, max(1e-9, pmix))
        out[t] = math.log(pmix / (1 - pmix))
        yt = 1.0 if y[t] > 0.5 else 0.0
        pt = np.where(yt > 0.5, p, 1 - p)
        lw += alpha * np.log2(np.maximum(pt, 1e-12))
        lw -= np.log2(np.exp2(lw).sum())
        if gamma < 1.0:
            lw *= gamma
            lw -= np.log2(np.exp2(lw).sum())
    return out


def bayes_multiscale_predict(z_experts, y, sub_configs=((0.25, 1.0), (0.15, 0.995), (0.35, 0.98)),
                             alpha_top=0.2, gamma_top=1.0, priors=None, priors_top=None):
    z = np.ascontiguousarray(np.asarray(z_experts, dtype=np.float32), dtype=np.float32)
    if z.ndim == 1:
        z = z[None, :]
    sub = [bayes_tier_router(z, y, alpha=al, gamma=ga, priors=priors) for al, ga in sub_configs]
    ztop = np.ascontiguousarray(np.stack(sub, 0), dtype=np.float32)
    return bayes_tier_router(ztop, y, alpha=alpha_top, gamma=gamma_top, priors=priors_top)


def byte_dist_to_bit_logits(dist, observed_byte, clip=8.0):
    """Conditional bit logits for the 8 bits of one byte from a next-byte distribution."""
    out = np.zeros(8, dtype=np.float32)
    vals = np.asarray(dist, dtype=np.float64).reshape(-1)
    prefix = 0
    for b in range(8):
        width = 1 << (8 - b)
        lo = prefix * width; mid = lo + width // 2; hi = lo + width
        m0 = float(vals[lo:mid].sum()); m1 = float(vals[mid:hi].sum())
        p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9)
        p1 = min(1 - 1e-7, max(1e-7, p1))
        out[b] = np.clip(math.log(p1 / (1 - p1)), -clip, clip)
        prefix = (prefix << 1) | ((int(observed_byte) >> (7 - b)) & 1)
    return out


def bit_logits_from_byte_logits(byte_logits, seg_bytes, clip=12.0):
    """Causal byte logits [L,256] -> aligned bit logits [8*len(seg_bytes)]."""
    seg = np.asarray(seg_bytes, dtype=np.uint8)
    probs = torch.softmax(torch.from_numpy(np.asarray(byte_logits, dtype=np.float32)), dim=-1).numpy()
    out = np.zeros(len(seg) * 8, dtype=np.float32)
    for t in range(1, len(seg)):
        out[t * 8:(t + 1) * 8] = byte_dist_to_bit_logits(probs[t - 1], int(seg[t]))
    return np.clip(out, -clip, clip)


def bpb(z, y):
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    return float(-np.mean(np.log2(np.maximum(p, 1e-9)) * y + np.log2(np.maximum(1 - p, 1e-9)) * (1 - y)) * 8)


def _gaps(data, start, L, rng):
    out = []; src = start
    while len(out) < L:
        n = min(int(rng.integers(128, 769)), L - len(out)); out.extend(data[src:src + n]); src += n
        n = min(int(rng.integers(1, 34)), L - len(out)); out.extend(rng.integers(0, 2, n))
    return np.asarray(out, dtype=np.uint8)


def build_standard_segments(wiki_train, wiki_valid, dev_file):
    """Reconstruct the exact 12 evaluation segments used by the M3 benchmark."""
    wv_raw = np.fromfile(wiki_valid, dtype=np.uint8)
    dv_raw = np.fromfile(dev_file, dtype=np.uint8)
    wv_bits = np.unpackbits(wv_raw); dev_bits = np.unpackbits(dv_raw)
    mm = np.memmap(str(wiki_train), mode="r", dtype=np.uint8)
    segs = {}
    for j in range(4):
        b0 = CAL_OFFSET // 8
        segs[f"train_calib__{j}"] = np.asarray(mm[b0 + j * 2048:b0 + (j + 1) * 2048]).copy()
    for j, frac in enumerate((1, 3)):
        off = ((len(wv_bits) - 16384) * frac // 4) // 8 * 8
        segs[f"wiki_valid_clean__{j}"] = np.packbits(wv_bits[off:off + 16384]).astype(np.uint8)
        segs[f"wiki_valid_noise__{j}"] = np.packbits(_gaps(wv_bits, off, 16384, np.random.default_rng(34510 + j)))
    for j, frac in enumerate((0, 2)):
        off = ((len(dev_bits) - 16384) * frac // 4) // 8 * 8
        segs[f"dev_clean__{j}"] = np.packbits(dev_bits[off:off + 16384]).astype(np.uint8)
        segs[f"dev_noise__{j}"] = np.packbits(_gaps(dev_bits, off, 16384, np.random.default_rng(34510 + j)))
    return segs


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------
# Unified system
# ----------------------------------------------------------------------------------------------
class SSCFUnifiedSystem:
    FORMAT = "sscf-unified-v1"
    DEFAULT_CONFIG = {
        "name": "SSCF Unified Multi-timescale G4",
        "router": {
            "experts": ["static_warm", "online_gated_lr0.02", "base", "wiki_adapter"],
            "sub_configs": [[0.25, 1.0], [0.15, 0.995], [0.35, 0.98]],
            "alpha_top": 0.2, "gamma_top": 1.0,
            "priors": [1.0, 0.0, 0.0, 0.5],
            "wiki_prior": 0.5, "online_lr": 0.02,
        },
        "base_model": {"class": "HashContextStream50M_v3", "chunk": 64, "file": "bytectx50m_v3c.pt"},
        "feature_spec": {
            "X_dim": 132, "rawn_dim": 50, "feature_dim": 182,
            "order": "concat([X, rawn], axis=1)",
            "mask": "(ex >= 12) | (rss > 0.05)",
            "bit_order": "per-byte MSB-first; np.unpackbits(uint8_bytes)",
            "calibration_note": "X and rawn must match the M3 calibration standardization used by m2_data.npz",
        },
        "wiki_adapter": {"class": "HybridExpert", "hidden": 128, "kernel": 5, "doms": ["wiki"]},
    }

    def __init__(self, checkpoint, base_checkpoint=None, device="auto", verbose=False):
        if isinstance(checkpoint, dict):
            self.checkpoint_path = "<memory>"
            ck = checkpoint
        else:
            self.checkpoint_path = str(checkpoint)
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if ck.get("format") != SSCFUnifiedSystem.FORMAT:
            raise ValueError(f"Unsupported checkpoint format: {ck.get('format')}")
        self.checkpoint_meta = ck.get("meta", {})
        self.config = ck["config"]
        self.feature_spec = self.config.get("feature_spec", self.DEFAULT_CONFIG["feature_spec"])
        rcfg = self.config["router"]
        self.sub_configs = tuple(tuple(float(v) for v in pair) for pair in rcfg["sub_configs"])
        self.alpha_top = float(rcfg["alpha_top"]); self.gamma_top = float(rcfg["gamma_top"])
        self.online_lr = float(rcfg.get("online_lr", 0.02))
        self.wiki_prior = float(rcfg.get("wiki_prior", 0.5))
        self.priors = [float(x) for x in rcfg.get("priors", [1, 0, 0, 0.5])]

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # base trunk: embedded fat weights or external frozen incumbent artifact
        base_meta = self.config.get("base_model", {})
        base_sd = ck.get("weights", {}).get("base_state_dict")
        if base_sd is None:
            base_path = self._resolve_base(base_checkpoint, base_meta)
            payload = torch.load(base_path, map_location="cpu", weights_only=False)
            want_sha = base_meta.get("sha256")
            if want_sha and _sha256_file(base_path) != want_sha:
                raise ValueError("Frozen base checkpoint SHA256 does not match unified checkpoint metadata")
            base_sd = payload["weights"] if isinstance(payload, dict) and "weights" in payload else payload
        base_cls = str(base_meta.get("class", "HashContextStream50M_v3"))
        if base_cls in ("CausalByteTransformer", "FreshByteTransformer50M"):
            bcfg = dict(base_meta.get("model_config") or {})
            self.base = CausalByteTransformer(**bcfg).to(self.device)
        else:
            self.base = HashContextStream50M_v3(chunk=int(base_meta.get("chunk", 64))).to(self.device)
        self.base.load_state_dict(base_sd, strict=True)
        self.base.eval()
        for p in self.base.parameters():
            p.requires_grad_(False)

        # wiki adapter
        w = ck["weights"]
        self.m3_warm_w = np.asarray(w["m3_warm_w"], dtype=np.float32)
        if self.m3_warm_w.shape != (int(self.feature_spec["feature_dim"]),):
            raise ValueError("m3_warm_w shape mismatch")
        wcfg = self.config.get("wiki_adapter", self.DEFAULT_CONFIG["wiki_adapter"])
        w_din = int(wcfg.get("din", 608))
        self.wiki_shared = HybridExpert(Din=w_din, hidden=int(wcfg.get("hidden", 128)),
                                        kernel=int(wcfg.get("kernel", 5))).to(self.device)
        self.wiki_delta = HybridExpert(Din=w_din, hidden=int(wcfg.get("hidden", 128)),
                                       kernel=int(wcfg.get("kernel", 5))).to(self.device)
        self.wiki_shared.load_state_dict(w["wiki_shared"], strict=True)
        self.wiki_delta.load_state_dict(w["wiki_delta_wiki"], strict=True)
        self.wiki_shared.eval(); self.wiki_delta.eval()
        for p in list(self.wiki_shared.parameters()) + list(self.wiki_delta.parameters()):
            p.requires_grad_(False)
        self._kernels = _get_kernels()
        if verbose:
            print(f"SSCFUnifiedSystem loaded on {self.device}; kernels={self._kernels[0]}; "
                  f"base_params={sum(p.numel() for p in self.base.parameters())}; "
                  f"m3_warm_w={self.m3_warm_w.shape}", flush=True)

    def _resolve_base(self, explicit, base_meta):
        name = base_meta.get("file", "bytectx50m_v3c.pt")
        cands = []
        if explicit:
            cands.append(Path(explicit))
        env = os.environ.get("SSCF_BASE_CKPT")
        if env:
            cands.append(Path(env))
        cands.append(Path(self.checkpoint_path).resolve().with_name(name))
        cands.append(Path("/storage/emulated/0/Download") / name)
        for root in ("/kaggle/input", os.path.expanduser("~/.cache"), os.path.expanduser("~")):
            if os.path.isdir(root):
                for dp, dn, fn in os.walk(root):
                    if name in fn:
                        cands.append(Path(dp) / name)
                    # bounded traversal for /kaggle/input
                    if root == "/kaggle/input" and len(cands) > 12:
                        break
                if len(cands) > 12:
                    break
        for c in cands:
            if c.exists():
                return c
        raise FileNotFoundError(f"Frozen base checkpoint {name} not found. Provide base_checkpoint= or set SSCF_BASE_CKPT.")

    # -------- feature helpers --------
    def mask_from_evidence(self, ex, rss):
        ex = np.asarray(ex); rss = np.asarray(rss)
        return np.ascontiguousarray((((ex >= 12) | (rss > 0.05))).astype(np.float32))

    def _feature_matrix(self, X, rawn=None):
        X = np.asarray(X, dtype=np.float32)
        if rawn is not None:
            rawn = np.asarray(rawn, dtype=np.float32)
            X = np.concatenate([X, rawn], axis=1)
        X = np.ascontiguousarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != int(self.feature_spec["feature_dim"]):
            raise ValueError(f"Expected feature matrix [T,{self.feature_spec['feature_dim']}], got {X.shape}")
        return X

    @torch.no_grad()
    def wiki_bit_logits_from_segment(self, segment_bytes, clip=12.0):
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        out = np.zeros(T * 8, dtype=np.float32)
        if T <= 1:
            return out
        x = torch.from_numpy(seg.astype(np.int64))[None].to(self.device)
        with torch.no_grad():
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    bl, hf, _ = self.base.forward_hidden(x[:, :-1])
            else:
                bl, hf, _ = self.base.forward_hidden(x[:, :-1])
            logits = (bl.float() + self.wiki_shared(hf.float()) + self.wiki_delta(hf.float()))[0]
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        for t in range(1, T):
            out[t * 8:(t + 1) * 8] = byte_dist_to_bit_logits(probs[t - 1], int(seg[t]), clip=8.0)
        return np.clip(out, -clip, clip)

    # -------- router / scoring --------
    def predict_bits(self, X, y, zbase, rawn=None, mask=None, ex=None, rss=None,
                     wiki_bits=None, use_wiki_expert=True):
        Xf = self._feature_matrix(X, rawn)
        y = np.ascontiguousarray(np.asarray(y, dtype=np.float32))
        zbase = np.ascontiguousarray(np.asarray(zbase, dtype=np.float32))
        T = len(y)
        if Xf.shape[0] != T or zbase.shape[0] != T:
            raise ValueError("X/y/zbase length mismatch")
        if mask is None:
            mask = self.mask_from_evidence(ex, rss) if (ex is not None and rss is not None) else np.ones(T, dtype=np.float32)
        mask = np.ascontiguousarray(np.asarray(mask, dtype=np.float32))
        z_static = (zbase + Xf @ self.m3_warm_w).astype(np.float32)
        z_online = online_mix_adapt(Xf, y, zbase, mask, self.m3_warm_w, lr=self.online_lr)
        experts = [z_static, z_online, zbase]
        priors = [1.0, 0.0, 0.0]
        if use_wiki_expert:
            if wiki_bits is None:
                raise ValueError("use_wiki_expert=True requires wiki_bits (or call score_segment with segment_bytes)")
            wb = np.ascontiguousarray(np.asarray(wiki_bits, dtype=np.float32))
            if wb.shape != (T,):
                raise ValueError("wiki_bits length mismatch")
            experts.append(wb)
            priors = [float(p) for p in self.config["router"].get("priors", self.priors)]
        z = np.ascontiguousarray(np.stack(experts, 0), dtype=np.float32)
        return bayes_multiscale_predict(z, y, sub_configs=self.sub_configs, alpha_top=self.alpha_top,
                                        gamma_top=self.gamma_top, priors=np.asarray(priors, dtype=np.float32),
                                        priors_top=None)

    def score_segment(self, segment_bytes, X, y, zbase, rawn=None, ex=None, rss=None, use_wiki_expert=True):
        wiki_bits = self.wiki_bit_logits_from_segment(segment_bytes) if use_wiki_expert else None
        pred = self.predict_bits(X, y, zbase, rawn=rawn, ex=ex, rss=rss, wiki_bits=wiki_bits,
                                 use_wiki_expert=use_wiki_expert)
        return {"bit_logits": pred, "bpb": bpb(pred, np.asarray(y, dtype=np.float32))}

    def score_m2_bundle(self, m2_path, segment_bytes=None, prefixes=None, use_wiki_expert=True):
        """Score segments from a cached m2_data.npz bundle.

        segment_bytes: optional dict prefix->uint8 byte array; when provided and use_wiki_expert=True,
        the wiki Hybrid adapter tier is used. Without it, falls back to G3 (3 experts).
        """
        Z = np.load(m2_path)
        allp = [f"train_calib__{j}" for j in range(4)] + \
               [f"{n}__{j}" for n in ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise") for j in (0, 1)]
        if prefixes is None:
            prefixes = [p for p in allp if (p + "__y") in Z]
        out = {}
        for pref in prefixes:
            X = np.concatenate([Z[pref + "__X"], Z[pref + "__rawn"]], axis=1).astype(np.float32)
            y = Z[pref + "__y"].astype(np.float32)
            zb = Z[pref + "__zbase"].astype(np.float32)
            ex = Z[pref + "__ex"] if (pref + "__ex") in Z else None
            rss = Z[pref + "__rss"] if (pref + "__rss") in Z else None
            mask = self.mask_from_evidence(ex, rss) if (ex is not None and rss is not None) else np.ones(len(y), dtype=np.float32)
            if use_wiki_expert and segment_bytes is not None and pref in segment_bytes:
                wiki_bits = self.wiki_bit_logits_from_segment(segment_bytes[pref])
                pred = self.predict_bits(X[:, :132], y, zb, rawn=X[:, 132:], mask=mask,
                                         wiki_bits=wiki_bits, use_wiki_expert=True)
            else:
                pred = self.predict_bits(X[:, :132], y, zb, rawn=X[:, 132:], mask=mask,
                                         use_wiki_expert=False)
            out[pref] = round(bpb(pred, y), 4)
        return out


# ----------------------------------------------------------------------------------------------
# Checkpoint builder + CLI
# ----------------------------------------------------------------------------------------------
def make_unified_checkpoint(base_ckpt, m3_warm_w, wiki_adapter_ckpt, out_path, include_base=False,
                            config=None, metrics=None):
    base_ckpt = Path(base_ckpt); out_path = Path(out_path)
    cfg = json.loads(json.dumps(SSCFUnifiedSystem.DEFAULT_CONFIG))
    if config:
        cfg.update(config)
    base_meta = cfg["base_model"]
    base_meta["file"] = base_ckpt.name
    base_meta["size"] = base_ckpt.stat().st_size
    base_meta["sha256"] = _sha256_file(base_ckpt)
    w = np.load(m3_warm_w).astype(np.float32)
    wck = torch.load(wiki_adapter_ckpt, map_location="cpu", weights_only=False)
    state = wck.get("state", wck)
    doms = wck.get("doms", list(state.get("deltas", {}).keys()))
    if "wiki" not in state["deltas"]:
        raise ValueError(f"wiki adapter checkpoint lacks deltas['wiki']; doms={doms}")
    weights = {
        "m3_warm_w": torch.from_numpy(w),
        "wiki_shared": {k: v.detach().cpu().clone() for k, v in state["shared"].items()},
        "wiki_delta_wiki": {k: v.detach().cpu().clone() for k, v in state["deltas"]["wiki"].items()},
    }
    if include_base:
        payload = torch.load(base_ckpt, map_location="cpu", weights_only=False)
        bsd = payload["weights"] if isinstance(payload, dict) and "weights" in payload else payload
        weights["base_state_dict"] = {k: v.detach().cpu().clone() for k, v in bsd.items()}
    ckpt = {
        "format": SSCFUnifiedSystem.FORMAT,
        "config": cfg,
        "weights": weights,
        "meta": {
            "created_unix": int(time.time()),
            "m3_warm_w_source": str(m3_warm_w) if isinstance(m3_warm_w, (str, Path)) else "embedded",
            "frozen_base_reference": {"file": base_ckpt.name, "size": base_ckpt.stat().st_size,
                                      "sha256": base_meta["sha256"], "embedded": bool(include_base)},
            "metrics": metrics or {
                "wiki_valid_clean": 1.2109, "wiki_valid_noise": 2.4936,
                "dev_clean": 2.3434, "dev_noise": 3.0637,
            },
        },
    }
    torch.save(ckpt, out_path)
    return ckpt



class SSCFUnifiedHybrid100MSystem(SSCFUnifiedSystem):
    """Updated unified 100M SSCF: pretrained 50M canonical stack + dense MoE residual.

    The canonical frozen 50M base, wiki experts, M3 feature contract and
    multi-timescale Bayesian router are retained verbatim.  A ~49.25M-parameter
    dense mixture-of-experts residual adapter is mounted on the frozen base
    hidden state and canonical byte logits.  Its final expert projections are
    zero-initialized, so before training the unified model reproduces the
    canonical 1.2109 Wiki-clean BPB exactly.  The combined served model is
    ~99.92M parameters (~50M pretrained canonical + ~49.25M new dense adapter).
    """

    FORMAT = "sscf-unified-hybrid100m-v1"

    def __init__(self, checkpoint, base_checkpoint=None, device="auto", verbose=False):
        raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict) or raw.get("format") != self.FORMAT:
            raise ValueError(f"Unsupported checkpoint format: {raw.get('format') if isinstance(raw, dict) else type(raw)}")
        cfg_full = raw.get("config", {})
        weights_full = raw.get("weights", {})
        if "adapter" not in cfg_full or "adapter" not in weights_full:
            raise ValueError("hybrid 100m checkpoint requires adapter config and weights")
        adapter_cfg = dict(cfg_full["adapter"])
        if "dilations" in adapter_cfg:
            adapter_cfg["dilations"] = tuple(int(x) for x in adapter_cfg["dilations"])
        canonical_cfg = {k: v for k, v in cfg_full.items() if k != "adapter"}
        canonical_weights = {k: v for k, v in weights_full.items() if k != "adapter"}
        canonical = {
            "format": SSCFUnifiedSystem.FORMAT,
            "config": canonical_cfg,
            "weights": canonical_weights,
            "meta": raw.get("meta", {}),
        }
        super().__init__(canonical, base_checkpoint=base_checkpoint, device=device, verbose=False)
        try:
            from binarylm.sscf_hybrid100m import DenseMoEAdapter, DenseMoEConfig
        except ImportError:
            from sscf_hybrid100m import DenseMoEAdapter, DenseMoEConfig
        self.adapter_config = DenseMoEConfig(**adapter_cfg)
        self.adapter = DenseMoEAdapter(self.adapter_config).to(self.device)
        self.adapter.load_state_dict(weights_full["adapter"], strict=True)
        self.adapter.eval()
        for p in self.adapter.parameters():
            p.requires_grad_(False)
        self.checkpoint_path = str(checkpoint)
        self.checkpoint_meta = raw.get("meta", {})
        if verbose:
            print(f"SSCFUnifiedHybrid100MSystem loaded on {self.device}; "
                  f"total_params={self.param_count()} adapter_params={self.adapter.param_count()}; "
                  f"kernels={self._kernels[0]}", flush=True)

    def param_count(self):
        n = sum(p.numel() for p in self.base.parameters())
        n += sum(p.numel() for p in self.wiki_shared.parameters())
        n += sum(p.numel() for p in self.wiki_delta.parameters())
        n += int(self.m3_warm_w.size)
        n += self.adapter.param_count()
        return int(n)

    @torch.no_grad()
    def wiki_bit_logits_from_segment(self, segment_bytes, clip=12.0, state=None):
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        out = np.zeros(T * 8, dtype=np.float32)
        if T <= 1:
            return out
        x = torch.from_numpy(seg.astype(np.int64))[None].to(self.device)
        with torch.no_grad():
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    bl, hf, _ = self.base.forward_hidden(x[:, :-1])
            else:
                bl, hf, _ = self.base.forward_hidden(x[:, :-1])
            logits = bl.float() + self.wiki_shared(hf.float()) + self.wiki_delta(hf.float())
            residual, _ = self.adapter(hf.float(), logits)
            probs = torch.softmax((logits + residual)[0], dim=-1).cpu().numpy()
        for t in range(1, T):
            out[t * 8:(t + 1) * 8] = byte_dist_to_bit_logits(probs[t - 1], int(seg[t]), clip=8.0)
        return np.clip(out, -clip, clip)


def make_unified_hybrid100m_checkpoint(adapter_state, adapter_config,
                                       source_unified_checkpoint, out_path,
                                       metrics=None, meta=None):
    """Combine the canonical 50M unified checkpoint with a dense MoE adapter."""
    base_ck = torch.load(source_unified_checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(base_ck, dict) or base_ck.get("format") != SSCFUnifiedSystem.FORMAT:
        raise ValueError("source_unified_checkpoint must be a canonical sscf-unified-v1 checkpoint")
    cfg = json.loads(json.dumps(base_ck["config"]))
    cfg["name"] = "SSCF Unified Hybrid 100M (50M canonical + dense MoE residual)"
    cfg["adapter"] = {k: (list(v) if isinstance(v, tuple) else v)
                      for k, v in adapter_config.__dict__.items()}
    weights = {k: (v.detach().cpu().clone() if torch.is_tensor(v) else
                   {kk: vv.detach().cpu().clone() for kk, vv in v.items()})
               for k, v in base_ck["weights"].items()}
    weights["adapter"] = {k: v.detach().cpu().clone() for k, v in adapter_state.items()}
    adapter_params = int(sum(v.numel() for v in adapter_state.values()))
    ckpt = {
        "format": SSCFUnifiedHybrid100MSystem.FORMAT,
        "config": cfg,
        "weights": weights,
        "meta": {
            "created_unix": int(time.time()),
            "source_unified_checkpoint": str(source_unified_checkpoint),
            "adapter_parameters": adapter_params,
            "metrics": metrics or {},
            **(meta or {}),
        },
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_path)
    return ckpt


def _cmd_self_test(a):
    _probe = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    _cls = (SSCFUnifiedHybrid100MSystem if isinstance(_probe, dict) and
            _probe.get("format") == SSCFUnifiedHybrid100MSystem.FORMAT else SSCFUnifiedSystem)
    sysm = _cls(a.checkpoint, base_checkpoint=a.base_ckpt, device=a.device, verbose=True)
    segs = None
    if a.wiki_train and a.wiki_valid and a.dev_file:
        segs = build_standard_segments(a.wiki_train, a.wiki_valid, a.dev_file)
    preds = sysm.score_m2_bundle(a.m2_data, segment_bytes=segs, use_wiki_expert=(segs is not None))
    print(json.dumps({"predictions": preds}, indent=2), flush=True)
    for nm in ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise"):
        vals = [preds.get(f"{nm}__{j}") for j in (0, 1) if pod_ok(preds, f"{nm}__{j}")]
        if len(vals) == 2:
            print(f"GATE {nm}: {round(float(np.mean(vals)), 4)}", flush=True)
    if a.assert_metrics:
        gates = {}
        for nm in ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise"):
            vals = [preds.get(f"{nm}__{j}") for j in (0, 1) if pod_ok(preds, f"{nm}__{j}")]
            if len(vals) == 2:
                gates[nm] = float(np.mean(vals))
        exp = sysm.checkpoint_meta.get("metrics", {})
        bad = {k: (gates[k], exp[k]) for k in gates if k in exp and abs(gates[k] - exp[k]) > 1e-3}
        if bad:
            raise AssertionError(f"Gate mismatch vs checkpoint metadata: {bad}")
        print("SELF_TEST_ASSERTIONS_PASS", flush=True)


def pod_ok(preds, key):
    return key in preds and preds.get(key) is not None


def _cmd_make_checkpoint(a):
    ckpt = make_unified_checkpoint(a.base, a.m3_warm_w, a.wiki_adapter, a.out,
                                   include_base=a.include_base)
    print("WROTE", a.out, "format", ckpt["format"], "base_sha256", ckpt["config"]["base_model"]["sha256"])
    w = ckpt["weights"]
    print("WEIGHTS", {k: (sum(t.numel() for t in v.values()) if isinstance(v, dict) else int(v.numel()))
                      for k, v in w.items()})



# ============================================================================
# Optimized NoTokenLM native kernels (Triton RWKV-7 recurrence + RMSNorm)
# ============================================================================

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None
    _HAS_TRITON = False


def triton_available():
    return _HAS_TRITON and torch.cuda.is_available()


if _HAS_TRITON:
    @triton.jit
    def _rms_fwd_kernel(x_ptr, w_ptr, y_ptr, rstd_ptr, n_cols, eps,
                        BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        offs = row * n_cols + cols
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        ms = tl.sum(x * x, axis=0) / n_cols
        r = tl.rsqrt(ms + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * r * w
        tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)
        tl.store(rstd_ptr + row, r)

    @triton.jit
    def _rms_bwd_dx_kernel(x_ptr, w_ptr, dy_ptr, rstd_ptr, dx_ptr, n_cols,
                           BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        offs = row * n_cols + cols
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(rstd_ptr + row)
        dot = tl.sum(dy * x * w, axis=0) / n_cols
        dx = r * (dy * w - x * r * r * dot)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rms_bwd_dw_kernel(x_ptr, dy_ptr, rstd_ptr, dw_ptr, n_rows, n_cols,
                           BD: tl.constexpr, BR: tl.constexpr):
        pid_c = tl.program_id(0)
        pid_r = tl.program_id(1)
        cols = pid_c * BD + tl.arange(0, BD)
        mask = cols < n_cols
        r0 = pid_r * BR
        r1 = tl.minimum(r0 + BR, n_rows)
        acc = tl.zeros((BD,), dtype=tl.float32)
        for row in range(r0, r1):
            offs = row * n_cols + cols
            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(rstd_ptr + row)
            acc += dy * x * r
        tl.atomic_add(dw_ptr + cols, acc, mask=mask)


class _TritonRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        D = x.shape[-1]
        x2 = x.contiguous().view(-1, D)
        rows = x2.shape[0]
        y = torch.empty_like(x2)
        rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(D)
        _rms_fwd_kernel[(rows,)](x2, w, y, rstd, D, eps, BLOCK=BLOCK,
                                 num_warps=4)
        ctx.save_for_backward(x2, w, rstd)
        ctx.orig_shape = x.shape
        ctx.D = D
        ctx.rows = rows
        return y.view(x.shape)

    @staticmethod
    def backward(ctx, dy):
        x, w, rstd = ctx.saved_tensors
        D, rows = ctx.D, ctx.rows
        dy2 = dy.contiguous().view(-1, D)
        dx = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(D)
        _rms_bwd_dx_kernel[(rows,)](x, w, dy2, rstd, dx, D, BLOCK=BLOCK,
                                    num_warps=4)
        dw = torch.zeros_like(w, dtype=torch.float32)
        BD = 128
        BR = 64
        grid = (triton.cdiv(D, BD), triton.cdiv(rows, BR))
        _rms_bwd_dw_kernel[grid](x, dy2, rstd, dw, rows, D, BD=BD, BR=BR,
                                 num_warps=4)
        return dx.view(ctx.orig_shape), dw, None


def _rms_norm_fallback(x, w, eps=1e-6):
    x32 = x.float()
    y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    return y.to(x.dtype)


def triton_rms_norm(x, w, eps=1e-6):
    if (not triton_available()) or x.shape[-1] > 4096 or \
       not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16, torch.float32) or \
       w.dtype != torch.float32 or w.stride(-1) != 1 or w.numel() != x.shape[-1]:
        return _rms_norm_fallback(x, w, eps)
    return _TritonRMSNormFn.apply(x, w, eps)


if _HAS_TRITON:
    @triton.jit
    def _wkv7_recur_fwd_kernel(
        r_ptr, lw_ptr, k_ptr, v_ptr, kk_ptr, a_ptr, y_ptr,
        reset_ptr, len_ptr, chk_ptr,
        T, H,
        N: tl.constexpr, BI: tl.constexpr, SAVE_STATES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_ib = N // BI
        hb = pid // n_ib
        ib = pid % n_ib
        b = hb // H
        h = hb % H
        i_idx = ib * BI + tl.arange(0, BI)
        n_idx = tl.arange(0, N)
        stride_t = H * N
        base = b * T * stride_t + h * N
        length = tl.load(len_ptr + b)
        S = tl.zeros((BI, N), dtype=tl.float32)
        for t in range(length):
            off = base + t * stride_t
            rst = tl.load(reset_ptr + b * T + t).to(tl.float32)
            S = S * (1.0 - rst)
            if SAVE_STATES:
                chk_base = ((b * H + h) * T + t) * N * N
                tl.store(chk_ptr + chk_base + i_idx[:, None] * N + n_idx[None, :], S)
            r = tl.load(r_ptr + off + n_idx).to(tl.float32)
            kk = tl.load(kk_ptr + off + n_idx).to(tl.float32)
            k = tl.load(k_ptr + off + n_idx).to(tl.float32)
            a = tl.load(a_ptr + off + n_idx).to(tl.float32)
            lw = tl.load(lw_ptr + off + n_idx).to(tl.float32)
            v_i = tl.load(v_ptr + off + i_idx).to(tl.float32)
            d = tl.exp(lw)
            bvec = kk * a
            Q = tl.sum(S * kk[None, :], axis=1)
            S = S * d[None, :] - Q[:, None] * bvec[None, :] + v_i[:, None] * k[None, :]
            yv = tl.sum(S * r[None, :], axis=1)
            tl.store(y_ptr + off + i_idx, yv)

    @triton.jit
    def _wkv7_recur_bwd_kernel(
        r_ptr, lw_ptr, k_ptr, v_ptr, kk_ptr, a_ptr, dy_ptr,
        reset_ptr, len_ptr, chk_ptr,
        gr_ptr, glw_ptr, gk_ptr, gv_ptr, gkk_ptr, ga_ptr,
        T, H, N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // H
        h = pid % H
        i_idx = tl.arange(0, N)[:, None]
        j_idx = tl.arange(0, N)[None, :]
        vec_idx = tl.arange(0, N)
        stride_t = H * N
        base = b * T * stride_t + h * N
        length = tl.load(len_ptr + b)
        chk_base_bh = (b * H + h) * T
        G_next = tl.zeros((N, N), dtype=tl.float32)
        for rev in range(length):
            t = length - 1 - rev
            off = base + t * stride_t
            r = tl.load(r_ptr + off + vec_idx).to(tl.float32)
            lw = tl.load(lw_ptr + off + vec_idx).to(tl.float32)
            k = tl.load(k_ptr + off + vec_idx).to(tl.float32)
            v = tl.load(v_ptr + off + vec_idx).to(tl.float32)
            kk = tl.load(kk_ptr + off + vec_idx).to(tl.float32)
            a = tl.load(a_ptr + off + vec_idx).to(tl.float32)
            dy = tl.load(dy_ptr + off + vec_idx).to(tl.float32)
            rst = tl.load(reset_ptr + b * T + t).to(tl.float32)
            chk_off = (chk_base_bh + t) * N * N + i_idx * N + j_idx
            S_pre = tl.load(chk_ptr + chk_off)
            d = tl.exp(lw)
            bvec = kk * a
            Q = tl.sum(S_pre * kk[None, :], axis=1)
            S_post = S_pre * d[None, :] - Q[:, None] * bvec[None, :] + v[:, None] * k[None, :]
            G = G_next + dy[:, None] * r[None, :]
            dv = tl.sum(G * k[None, :], axis=1)
            dr = tl.sum(dy[:, None] * S_post, axis=0)
            dQ = -tl.sum(G * bvec[None, :], axis=1)
            db = -tl.sum(G * Q[:, None], axis=0)
            dkk = tl.sum(dQ[:, None] * S_pre, axis=0) + db * a
            da = db * kk
            dk = tl.sum(G * v[:, None], axis=0)
            dlw = d * tl.sum(G * S_pre, axis=0)
            G_pre = G * d[None, :] + dQ[:, None] * kk[None, :]
            G_next = G_pre * (1.0 - rst)
            tl.store(gv_ptr + off + vec_idx, dv)
            tl.store(gr_ptr + off + vec_idx, dr)
            tl.store(gk_ptr + off + vec_idx, dk)
            tl.store(gkk_ptr + off + vec_idx, dkk)
            tl.store(ga_ptr + off + vec_idx, da)
            tl.store(glw_ptr + off + vec_idx, dlw)


def triton_wkv7_recur_fwd(r, lw, k, v, kk, a, reset, lengths, BI=8, num_warps=2):
    """Standalone forward for parity tests (no checkpoint saving)."""
    if not triton_available():
        return None
    B, T, H, N = r.shape
    y = torch.zeros_like(r)
    rst = reset.to(torch.float32).contiguous()
    lens = lengths.to(torch.int32).contiguous()
    dummy = torch.empty(0, device=r.device, dtype=torch.float32)
    grid = (B * H * (N // BI),)
    _wkv7_recur_fwd_kernel[grid](
        r.contiguous(), lw.contiguous(), k.contiguous(), v.contiguous(),
        kk.contiguous(), a.contiguous(), y, rst, lens, dummy,
        T, H, N=N, BI=BI, SAVE_STATES=False, num_warps=num_warps,
    )
    return y


class _TritonWKV7RecurFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, lw, k, v, kk, a, reset, lengths, save_states):
        B, T, H, N = r.shape
        r, lw, k, v, kk, a = (x.contiguous() for x in (r, lw, k, v, kk, a))
        rst = reset.to(torch.float32).contiguous()
        lens = lengths.to(torch.int32).contiguous()
        y = torch.zeros_like(r)
        if save_states:
            chk = torch.empty((B, H, T, N, N), device=r.device, dtype=torch.float32)
        else:
            chk = torch.empty(0, device=r.device, dtype=torch.float32)
        BI = 8
        grid = (B * H * (N // BI),)
        _wkv7_recur_fwd_kernel[grid](
            r, lw, k, v, kk, a, y, rst, lens, chk,
            T, H, N=N, BI=BI, SAVE_STATES=bool(save_states), num_warps=2,
        )
        ctx.save_for_backward(r, lw, k, v, kk, a, rst, lens, chk)
        ctx.save_states = bool(save_states)
        ctx.shape = (B, T, H, N)
        return y

    @staticmethod
    def backward(ctx, dy):
        r, lw, k, v, kk, a, rst, lens, chk = ctx.saved_tensors
        B, T, H, N = ctx.shape
        dy = dy.contiguous()
        gbuffer = torch.zeros((6, B, T, H, N), device=r.device, dtype=torch.float32)
        gr, glw, gk, gv, gkk, ga = gbuffer[0], gbuffer[1], gbuffer[2], gbuffer[3], gbuffer[4], gbuffer[5]
        grid = (B * H,)
        _wkv7_recur_bwd_kernel[grid](
            r, lw, k, v, kk, a, dy, rst, lens, chk,
            gr, glw, gk, gv, gkk, ga,
            T, H, N=N, num_warps=8,
        )
        return gr, glw, gk, gv, gkk, ga, None, None, None


def triton_wkv7_recur(r, lw, k, v, kk, a, reset, lengths):
    """Autograd-enabled RWKV-7 token recurrence on CUDA (N=64 fast path)."""
    if (not triton_available()) or not r.is_cuda or r.shape[-1] != 64 or r.dtype != torch.float32:
        return None
    return _TritonWKV7RecurFn.apply(r, lw, k, v, kk, a, reset, lengths, torch.is_grad_enabled())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("self-test")
    st.add_argument("--checkpoint", required=True); st.add_argument("--m2-data", required=True)
    st.add_argument("--base-ckpt", default=None)
    st.add_argument("--wiki-train", default=None); st.add_argument("--wiki-valid", default=None)
    st.add_argument("--dev-file", default=None); st.add_argument("--device", default="auto")
    st.add_argument("--assert-metrics", action="store_true")
    mk = sub.add_parser("make-checkpoint")
    mk.add_argument("--base", required=True); mk.add_argument("--m3-warm-w", required=True)
    mk.add_argument("--wiki-adapter", required=True); mk.add_argument("--out", required=True)
    mk.add_argument("--include-base", action="store_true")
    a = ap.parse_args()
    if a.cmd == "self-test":
        _cmd_self_test(a)
    else:
        _cmd_make_checkpoint(a)


if __name__ == "__main__":
    main()
