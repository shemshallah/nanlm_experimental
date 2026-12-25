"""Bayesian corpus-prior + in-stream count context mixer.

For each query stream, counts exact byte contexts in the full train-only corpus
(excluding calibration span and holdout) and combines them at every order with
causal local counts observed earlier in the same stream.  A Witten-Bell-style
sequential interpolation over orders then yields strictly causal bit logits.
This is an online context-mixing front end at count level (corpus counts as
prior, stream evidence added causally) rather than mixing only final logits.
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
#include <algorithm>
#include <omp.h>
using namespace std;
using u8 = uint8_t; using u16 = uint16_t; using u32 = uint32_t; using u64 = uint64_t;

struct SmallCounts {
    vector<pair<u8, u32>> v; // byte -> local count
    inline void add(u8 c) {
        for (auto& p : v) if (p.first == c) { if (p.second < 1000000000u) p.second++; return; }
        if (v.size() < 256) v.push_back({c, 1});
    }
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
    vector<u64> pow257((size_t)max(max_order + 2, 512)); pow257[0] = 1;
    for (int i = 1; i < (int)pow257.size(); i++) pow257[i] = pow257[i-1] * 257ULL;
    long long NB = (long long)N * T;
    vector<u8> calib(queries, queries + (size_t)NB);
    vector<u64> bh_pow(100); // unused
    struct OrderData {
        int L = 0, nk = 0;
        vector<int> qid;
        vector<u32> counts;
        vector<int> tot, dist;
    };
    vector<OrderData> OD(n_orders);
    #pragma omp parallel for schedule(dynamic)
    for (int oi = 0; oi < n_orders; oi++) {
        int L = orders[oi];
        OrderData od; od.L = L;
        if (L <= 0 || L >= T) { OD[oi] = std::move(od); continue; }
        od.qid.assign((size_t)NB, -1);
        unordered_map<u64, int> mp; mp.reserve((size_t)N * (T - L) + 10);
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
            const u32 BM = (1u << 23);
            vector<u64> bloom((BM + 63) / 64, 0);
            auto bh = [&](u64 x) {
                return (u32)((x ^ (x >> 33) ^ (x >> 17)) * 0x9E3779B97F4A7C15ULL & (BM - 1));
            };
            for (auto& kv : mp) { u32 x = bh(kv.first); bloom[x >> 6] |= (1ULL << (x & 63)); }
            od.counts.assign((size_t)nk * 256, 0);
            if (limit > L) {
                u64 h = 0; for (int i = 0; i < L; i++) h = h * 257ULL + corpus[i];
                for (long long pos = L; pos < limit; pos++) {
                    bool bad = (pos >= ex_lo && (pos - L) < ex_hi);
                    if (!bad) {
                        u32 x = bh(h);
                        if (bloom[x >> 6] & (1ULL << (x & 63))) {
                            auto it = mp.find(h);
                            if (it != mp.end())
                                od.counts[(size_t)it->second * 256 + corpus[(size_t)pos]]++;
                        }
                    }
                    if (pos + 1 < limit)
                        h = (h - (u64)corpus[(size_t)(pos-L)] * pow257[L-1]) * 257ULL + corpus[(size_t)pos];
                }
            }
            od.tot.assign(nk, 0); od.dist.assign(nk, 0);
            for (int id = 0; id < nk; id++) {
                u32* cnt = &od.counts[(size_t)id * 256];
                u32 tot = 0; int dist = 0;
                for (int k = 0; k < 256; k++) { tot += cnt[k]; if (cnt[k]) dist++; }
                od.tot[id] = (int)tot; od.dist[id] = dist;
            }
        }
        OD[oi] = std::move(od);
    }
    vector<u64> packed_pow(512);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int row = 0; row < N; row++) {
        const u8* s = &calib[(size_t)row * T];
        // local counts per order keyed by global qid
        vector<unordered_map<int, SmallCounts>> local(n_orders);
        for (int oi = 0; oi < n_orders; oi++) local[oi].reserve(T / 4 + 16);
        vector<double> p((size_t)n_ch * 256);
        double comb[256];
        vector<double> cum(257);
        for (int i = 0; i < T; i++) {
            for (int c = 0; c < n_ch; c++)
                for (int v = 0; v < 256; v++) p[(size_t)c * 256 + v] = 1.0 / 256.0;
            int maxL_used = 0; u32 maxcov = 0;
            for (int oi = 0; oi < n_orders; oi++) {
                OrderData& od = OD[oi];
                int id = od.qid[(size_t)row * T + i];
                if (id < 0) continue;
                const u32* cc = &od.counts[(size_t)id * 256];
                int totc = od.tot[id];
                auto lit = local[oi].find(id);
                bool has_local = (lit != local[oi].end() && !lit->second.v.empty());
                if (totc == 0 && !has_local) continue;
                int L = od.L; if (L > maxL_used) maxL_used = L;
                if ((u32)totc > maxcov) maxcov = (u32)totc;
                for (int c = 0; c < n_ch; c++) {
                    double wl = wlocals[c];
                    double tot = 0.0; int dist = 0;
                    if (wl == 0.0 || !has_local) {
                        for (int v = 0; v < 256; v++) {
                            double val = (double)cc[v];
                            comb[v] = val;
                            if (val > 0.0) { tot += val; dist++; }
                        }
                    } else {
                        for (int v = 0; v < 256; v++) comb[v] = (double)cc[v];
                        for (const auto& pr : lit->second.v) comb[pr.first] += wl * (double)pr.second;
                        for (int v = 0; v < 256; v++) {
                            if (comb[v] > 0.0) { tot += comb[v]; dist++; }
                        }
                    }
                    double alpha = alphas[c];
                    if (alpha < 0.0) alpha = (-alpha) * (double)dist;
                    if (alpha < 1e-9) alpha = 1e-9;
                    double inv = 1.0 / (tot + alpha);
                    double* pp = &p[(size_t)c * 256];
                    for (int v = 0; v < 256; v++) pp[v] = (comb[v] + alpha * pp[v]) * inv;
                }
            }
            int y = s[i];
            for (int c = 0; c < n_ch; c++) {
                const double* pp = &p[(size_t)c * 256];
                cum[0] = 0.0;
                for (int v = 0; v < 256; v++) cum[v+1] = cum[v] + pp[v];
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
