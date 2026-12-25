"""Causal online context-mixing front end (PAQ-style bit-level logistic mixer).

Consumes byte stream and precomputed causal base expert bit logits [N,T,C,8]
and produces M online-mixed bit-logit channels.  Every step is strictly causal:
prediction for bit b of byte t uses only observed bytes < t, current-byte prefix
bits < b (through the base logits / match prefix), and online counts updated
strictly after each observed bit/byte.

Local experts added online per stream:
  - 13 byte-context count models: 6 gapped/sparse (including a lowercase
    context) plus 7 contiguous orders 1,2,3,4,5,6,8
  - 5 bit-level context count models (orders 0..4 over preceding bytes + prefix)
  - 1 local match model (longest continuation among recent repeated contexts)
  - 1 word-prefix completion count model
  - bias feature
Existing corpus/adaptive base logits are also mixer experts.  The base
experts are un-clamped up to +/-30 (previously +/-8) to preserve strong
corpus channels.
Mixer weights are adapted prequentially with AdaGrad logistic updates, indexed
by bit position and an optional causal feature bucket (previous-byte class or
match-length bucket).
"""
from __future__ import annotations

import ctypes
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

_CXX = r'''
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

static const int N_BYTE_EXP = 13;
static const int N_BIT_EXP = 5;
static const int N_LOCAL_EXPERTS = 21; // 13 byte + 5 bit + 1 match + 1 bias + 1 word
static const int BYTE_OFF[13][8] = {
    {1, 2, 3, 5, 0, 0, 0, 0}, {1, 3, 5, 7, 0, 0, 0, 0},
    {2, 3, 4, 0, 0, 0, 0, 0}, {1, 4, 8, 0, 0, 0, 0, 0},
    {1, 2, 4, 8, 0, 0, 0, 0}, {1, 2, 3, 0, 0, 0, 0, 0},
    {1, 0, 0, 0, 0, 0, 0, 0}, {1, 2, 0, 0, 0, 0, 0, 0},
    {1, 2, 3, 0, 0, 0, 0, 0}, {1, 2, 3, 4, 0, 0, 0, 0},
    {1, 2, 3, 4, 5, 0, 0, 0}, {1, 2, 3, 4, 5, 6, 0, 0},
    {1, 2, 3, 4, 5, 6, 7, 8}
};
static const int BYTE_LEN[13] = {4, 4, 3, 3, 4, 3, 1, 2, 3, 4, 5, 6, 8};
static const int BYTE_LOWER[13] = {0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0};
static const double BYTE_BETA[13] = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
                                     0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
static const int BIT_ORDERS[5] = {0, 1, 2, 3, 4};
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
    const int new_bit_idx = n_base + 19;
    const int word_expert_idx = n_base + 20;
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
        unordered_map<u64, SmallCounts> word_map;
        word_map.reserve(1024);
        u64 word_hash = 0;
        int word_len = 0;
        vector<float> x(n_experts);
        vector<float> byte_logit((size_t)N_BYTE_EXP * 8);
        float word_logit[8];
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
            // Word-prefix model key (history bytes since last non-word byte).
            u64 wkey = mix64(word_hash * 1000003ULL +
                             (u64)word_len * 0x9e3779b97f4a7c15ULL + 0x51ULL);
            {
                auto wit = word_map.find(wkey);
                if (wit != word_map.end())
                    byte_expert_logits(wit->second, y, 0.5, word_logit);
                else
                    for (int b = 0; b < 8; b++) word_logit[b] = 0.0f;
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
                // original 4 local bit-context experts
                for (int om = 0; om < 4; om++, e++)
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
                // additional contiguous byte-context experts m=6..12
                for (int m = 6; m < N_BYTE_EXP; m++)
                    x[e++] = byte_logit[(size_t)m * 8 + b];
                // additional bit context order-4 expert
                x[e++] = bit_ctx_logit(bit_maps[4], 4, BIT_ORDERS[4],
                                       b, pfx, s, t);
                // word-prefix expert
                x[e++] = word_logit[b];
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
            word_map[wkey].add(y);
            if ((y >= 'a' && y <= 'z') || (y >= 'A' && y <= 'Z') ||
                (y >= '0' && y <= '9') || y == '\'') {
                u8 lc = lower_ascii(y);
                word_hash = word_hash * 1000003ULL + (u64)lc + 17ULL;
                if (word_len < 24) word_len++;
            } else {
                word_hash = 0;
                word_len = 0;
            }
            if (out_meta) out_meta[(size_t)row * T + t] = match_len_cur;
        }
    }
    return 0;
}
'''

_LIB = None


def get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    tmp = Path(tempfile.mkdtemp(prefix="sscf_online_mix_"))
    src = tmp / "om.cpp"; so = tmp / "om.so"
    src.write_text(_CXX)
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
    _LIB = lib
    return lib


def scan_online_mixer(segments: np.ndarray, base_logits: np.ndarray,
                      mode_configs: Sequence[dict],
                      base_mask: Optional[Sequence[int]] = None,
                      init_weights: Optional[np.ndarray] = None,
                      uniform_base_init: bool = False):
    """Return (bits [M,N,T,8] float32, meta [N,T] int32 match lengths).

    Expert indices 0..n_base-1 are base logits, 20..25 (n_base=20) original
    byte/bit/local experts, 30 match, 31 bias; newly added contiguous/word
    experts follow at n_base+12..n_base+20.  Raw expert indices used by old
    configs therefore stay stable.  With ``uniform_base_init=True`` and no
    explicit ``init_weights``, all base channels start with equal weight
    1/n_base, avoiding the cold-start 0-logit penalty.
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
    n_experts = n_base + 21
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
    rc = get_lib().sscf_online_mixer_scan(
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
