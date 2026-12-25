"""Bayesian corpus-prior + in-stream count context mixer.

For each query stream, counts exact byte contexts in the full train-only corpus
(excluding calibration span and holdout) and combines them at every order with
causal local counts observed earlier in the same stream.  A Witten-Bell-style
sequential interpolation over orders then yields strictly causal bit logits.
This is an online context-mixing front end at count level (corpus counts as
prior, stream evidence added causally) rather than mixing only final logits.

The scanner expands the sequential interpolation recurrence into sparse
contributions over orders so each byte/channel costs a few 256-wide passes
instead of one dense pass per order; it is suitable for multi-thousand-row
training pools as well as single calibration streams.
"""
from __future__ import annotations

import ctypes
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

_CXX = r'''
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

_LIB = None


def get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    tmp = Path(tempfile.mkdtemp(prefix="sscf_clmix_"))
    src = tmp / "clmix.cpp"; so = tmp / "clmix.so"
    src.write_text(_CXX)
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
    _LIB = lib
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
    rc = get_lib().sscf_corpus_local_mix_scan(
        str(corpus_path).encode(), ctypes.c_longlong(exclude_span[0]),
        ctypes.c_longlong(exclude_span[1]), ctypes.c_longlong(holdout_bytes),
        int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
        int(len(oa)), ctypes.c_void_p(oa.ctypes.data),
        int(len(aa)), ctypes.c_void_p(aa.ctypes.data), ctypes.c_void_p(wa.ctypes.data),
        ctypes.c_void_p(out.ctypes.data), ctypes.c_void_p(meta.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"corpus local mix scan failed rc={rc}")
    return out, meta
