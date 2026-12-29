"""Causal context-mixing retrieval experts over the full train-only corpus.

Adds discounted/PPM-style smoothed character context channels that differ from
the Witten-Bell interpolation in sscf_unified.py: interpolated absolute
discounting (Kneser-Ney-style) subtracts a discount from observed counts and
backs off with weight D*distinct/total, using the corpus unigram as the base.
Queries are strictly causal (contexts use only preceding bytes; conditional
bit logits use only target prefix bits < b).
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
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstddef>
using namespace std;
using u8 = uint8_t; using u32 = uint32_t;
extern "C" int sscf_absdisc_scan(
    const char* corpus_path, long long ex_lo, long long ex_hi, long long holdout,
    int N, int T, const unsigned char* queries,
    int n_orders, const int* orders,
    int n_disc, const double* discounts,
    float* out_bits, int* out_meta) {
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<u8> corpus((size_t)clen);
    fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    long long limit = clen - holdout;
    int max_order = 1;
    for (int i = 0; i < n_orders; i++) max_order = max(max_order, orders[i]);
    vector<uint64_t> pow257((size_t)max(max_order + 2, 258)); pow257[0] = 1;
    for (int i = 1; i < (int)pow257.size(); i++) pow257[i] = pow257[i-1] * 257ULL;
    long long NB = (long long)N * T;
    vector<u8> calib(queries, queries + (size_t)NB);
    // corpus unigram containing counts + small smoothing
    vector<double> unigram(256, 0.5);
    for (long long p = 0; p < limit; p++) {
        if (ex_hi > ex_lo && p >= ex_lo && p < ex_hi) continue;
        unigram[corpus[(size_t)p]] += 1.0;
    }
    double usum = 0.0; for (double v : unigram) usum += v;
    for (double& v : unigram) v /= usum;
    // p[channel][idx][256]
    vector<vector<double>> probs((size_t)n_disc,
        vector<double>((size_t)NB * 256, 0.0));
    for (int c = 0; c < n_disc; c++)
        for (long long idx = 0; idx < NB; idx++)
            for (int v = 0; v < 256; v++) probs[c][(size_t)idx*256+v] = unigram[v];
    vector<int32_t> meta((size_t)NB, 0);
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
        unordered_map<uint64_t, int> mp;
        mp.reserve((size_t)N * (T - L) + 10);
        for (int b = 0; b < N; b++) {
            uint64_t h = 0; const u8* s = &calib[(size_t)b * T];
            for (int i = 0; i < L; i++) h = h * 257ULL + s[i];
            for (int i = L; i < T; i++) {
                auto it = mp.find(h); int id;
                if (it == mp.end()) { id = (int)mp.size(); mp.emplace(h, id); }
                else id = it->second;
                od.qid[(size_t)b * T + i] = id;
                if (i + 1 < T)
                    h = (h - (uint64_t)s[i-L] * pow257[L-1]) * 257ULL + s[i];
            }
        }
        int nk = (int)mp.size(); od.nk = nk;
        if (nk > 0) {
            const uint32_t BM = (1u << 23);
            vector<uint64_t> bloom((BM + 63) / 64, 0);
            auto bh = [&](uint64_t x) {
                return (uint32_t)((x ^ (x >> 33) ^ (x >> 17)) * 0x9E3779B97F4A7C15ULL & (BM - 1));
            };
            for (auto& kv : mp) {
                uint32_t x = bh(kv.first);
                bloom[x >> 6] |= (1ULL << (x & 63));
            }
            od.counts.assign((size_t)nk * 256, 0);
            if (limit > L) {
                uint64_t h = 0;
                for (int i = 0; i < L; i++) h = h * 257ULL + corpus[i];
                for (long long pos = L; pos < limit; pos++) {
                    bool bad = (pos >= ex_lo && (pos - L) < ex_hi);
                    if (!bad) {
                        uint32_t x = bh(h);
                        if (bloom[x >> 6] & (1ULL << (x & 63))) {
                            auto it = mp.find(h);
                            if (it != mp.end())
                                od.counts[(size_t)it->second * 256 + corpus[(size_t)pos]]++;
                        }
                    }
                    if (pos + 1 < limit)
                        h = (h - (uint64_t)corpus[(size_t)(pos-L)] * pow257[L-1]) * 257ULL + corpus[(size_t)pos];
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
            int id = od.qid[(size_t)idx]; if (id < 0) continue;
            uint32_t* cnt = &od.counts[(size_t)id * 256];
            uint32_t tot = (uint32_t)od.tot[id]; if (tot == 0) continue;
            int dist = od.dist[id];
            for (int c = 0; c < n_disc; c++) {
                double D = discounts[c];
                if (D < 0.0) D = 0.0; if (D > 0.999999) D = 0.999999;
                double* p = &probs[c][(size_t)idx * 256];
                double back = D * (double)dist / (double)tot;
                double inv = 1.0 / (double)tot;
                for (int v = 0; v < 256; v++) {
                    double hi = (cnt[v] > 0) ? ((double)cnt[v] - D) * inv : 0.0;
                    p[v] = hi + back * p[v];
                }
            }
            uint32_t cval = tot > 0xffffff ? 0xffffff : tot;
            meta[(size_t)idx] = (int32_t)((L << 24) | cval);
        }
    }
    size_t ob = 0;
    for (int c = 0; c < n_disc; c++) {
        for (long long idx = 0; idx < NB; idx++) {
            if ((idx % T) == 0) {
                for (int bit = 0; bit < 8; bit++)
                    out_bits[ob + (size_t)idx * 8 + bit] = 0.0f;
                continue;
            }
            const double* p = &probs[c][(size_t)idx * 256];
            double cs[257]; cs[0] = 0.0;
            for (int v = 0; v < 256; v++) cs[v+1] = cs[v] + p[v];
            int y = calib[(size_t)idx]; int pfx = 0;
            for (int bit = 0; bit < 8; bit++) {
                int width = 1 << (8 - bit); int lo = pfx * width;
                int mid = lo + (width >> 1), hi = lo + width;
                double m0 = cs[mid] - cs[lo], m1 = cs[hi] - cs[mid];
                double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                double full = log(p1 / (1.0 - p1));
                if (full < -8.0) full = -8.0; if (full > 8.0) full = 8.0;
                out_bits[ob + (size_t)idx * 8 + bit] = (float)full;
                pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
            }
        }
        ob += (size_t)NB * 8;
    }
    for (long long i = 0; i < NB; i++) out_meta[i] = meta[i];
    return 0;
}
'''

_CXX_PPM = r'''
// Causal in-stream PPM with full exclusion (Method C and discounted variants).
extern "C" int sscf_local_ppm_scan(
    int N, int T, const unsigned char* queries,
    int n_orders, const int* orders,
    int n_modes, const double* discounts,
    float* out_bits, int* out_meta) {
    if (N <= 0 || T <= 0 || n_orders <= 0 || n_modes <= 0) return 1;
    long long NB = (long long)N * T;
    for (long long i = 0; i < NB * 8 * (long long)n_modes; i++) out_bits[i] = 0.0f;
    for (long long i = 0; i < NB; i++) out_meta[i] = 0;
    int maxT = T + 2;
    vector<uint64_t> pow257((size_t)maxT + 1); pow257[0] = 1;
    for (int i = 1; i <= maxT; i++) pow257[i] = pow257[i-1] * 257ULL;
    vector<double> p(256);
    vector<int> idx_orders(n_orders);
    for (int i = 0; i < n_orders; i++) idx_orders[i] = i;
    sort(idx_orders.begin(), idx_orders.end(),
         [&](int a, int b) { return orders[a] > orders[b]; });
    for (int b = 0; b < N; b++) {
        const uint8_t* s = queries + (size_t)b * T;
        vector<vector<int>> qid(n_orders, vector<int>(T, -1));
        vector<int> nk(n_orders, 0);
        for (int oi = 0; oi < n_orders; oi++) {
            int L = orders[oi];
            if (L <= 0 || L >= T) continue;
            unordered_map<uint64_t, int> mp; mp.reserve((size_t)T * 2 + 10);
            uint64_t h = 0;
            for (int i = 0; i < L; i++) h = h * 257ULL + (uint64_t)s[i] + 1ULL;
            for (int i = L; i < T; i++) {
                auto it = mp.find(h); int id;
                if (it == mp.end()) { id = (int)mp.size(); mp.emplace(h, id); }
                else id = it->second;
                qid[oi][i] = id;
                if (i + 1 < T)
                    h = (h - ((uint64_t)s[i-L] + 1ULL) * pow257[L-1]) * 257ULL
                        + (uint64_t)s[i] + 1ULL;
            }
            nk[oi] = (int)mp.size();
        }
        vector<vector<uint32_t>> counts(n_orders), tots(n_orders);
        vector<vector<uint16_t>> dists(n_orders);
        for (int oi = 0; oi < n_orders; oi++) {
            counts[oi].assign((size_t)nk[oi] * 256, 0);
            tots[oi].assign((size_t)nk[oi], 0);
            dists[oi].assign((size_t)nk[oi], 0);
        }
        vector<uint8_t> excluded(256);
        for (int i = 0; i < T; i++) {
            int maxL_used = 0; uint32_t maxcov = 0;
            for (int mi = 0; mi < n_modes; mi++) {
                double D = discounts[mi];
                if (D < 0.0) D = 0.0; if (D > 0.999999) D = 0.999999;
                fill(p.begin(), p.end(), 0.0);
                fill(excluded.begin(), excluded.end(), 0);
                double weight = 1.0;
                for (int kk = 0; kk < n_orders; kk++) {
                    int oi = idx_orders[kk];
                    int id = qid[oi][i]; if (id < 0) continue;
                    uint32_t* cnt = &counts[oi][(size_t)id * 256];
                    uint32_t tot_e = 0; int dist_e = 0;
                    for (int v = 0; v < 256; v++) {
                        if (!excluded[v] && cnt[v] > 0) { tot_e += cnt[v]; dist_e++; }
                    }
                    if (tot_e == 0) continue;
                    int L = orders[oi];
                    if (L > maxL_used) maxL_used = L;
                    if (tot_e > maxcov) maxcov = tot_e;
                    double esc, factor;
                    if (D <= 0.0) {
                        double denom = (double)tot_e + (double)dist_e;
                        esc = (double)dist_e / denom;
                        factor = weight / denom;
                    } else {
                        esc = D * (double)dist_e / (double)tot_e;
                        factor = weight / (double)tot_e;
                    }
                    if (esc < 0.0) esc = 0.0; if (esc > 1.0) esc = 1.0;
                    for (int v = 0; v < 256; v++) {
                        if (!excluded[v] && cnt[v] > 0) {
                            double val = (D <= 0.0) ? ((double)cnt[v] * factor)
                                                    : (((double)cnt[v] - D) * factor);
                            p[v] += val;
                            excluded[v] = 1;
                        }
                    }
                    weight *= esc;
                    if (weight < 1e-12) break;
                }
                int remaining = 0;
                for (int v = 0; v < 256; v++) if (!excluded[v]) remaining++;
                if (remaining > 0 && weight > 0.0) {
                    double add = weight / (double)remaining;
                    for (int v = 0; v < 256; v++) if (!excluded[v]) p[v] += add;
                }
                double sum = 0.0; for (int v = 0; v < 256; v++) sum += p[v];
                if (sum <= 0.0) {
                    double u = 1.0 / 256.0;
                    for (int v = 0; v < 256; v++) p[v] = u;
                }
                double cum[257]; cum[0] = 0.0;
                for (int v = 0; v < 256; v++) cum[v+1] = cum[v] + p[v];
                int y = s[i]; int pfx = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int width = 1 << (8 - bit); int lo = pfx * width;
                    int mid = lo + (width >> 1), hi = lo + width;
                    double m0 = cum[mid] - cum[lo], m1 = cum[hi] - cum[mid];
                    double p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9);
                    if (p1 < 1e-7) p1 = 1e-7; if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                    double full = log(p1 / (1.0 - p1));
                    if (full < -8.0) full = -8.0; if (full > 8.0) full = 8.0;
                    out_bits[((size_t)mi * NB + (size_t)b * T + i) * 8 + bit] = (float)full;
                    pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
                }
            }
            out_meta[(size_t)b * T + i] = (int32_t)((min(maxL_used, 255) << 24) |
                (maxcov > 0xffffff ? 0xffffff : maxcov));
            for (int oi = 0; oi < n_orders; oi++) {
                int id = qid[oi][i]; if (id < 0) continue;
                uint32_t& cv = counts[oi][(size_t)id * 256 + s[i]];
                if (cv == 0) dists[oi][id]++;
                cv++; tots[oi][id]++;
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
    tmp = Path(tempfile.mkdtemp(prefix="sscf_cm_"))
    src = tmp / "cm.cpp"; so = tmp / "cm.so"
    src.write_text(_CXX + _CXX_PPM)
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-fopenmp",
                    "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    lib.sscf_absdisc_scan.restype = ctypes.c_int
    lib.sscf_absdisc_scan.argtypes = [
        ctypes.c_char_p, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_longlong,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.sscf_local_ppm_scan.restype = ctypes.c_int
    lib.sscf_local_ppm_scan.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    _LIB = lib
    return lib


def scan_absdisc(corpus_path: str, segments: np.ndarray,
                 orders: Sequence[int] = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32),
                 discounts: Sequence[float] = (0.25, 0.5, 0.75, 0.9),
                 exclude_span=(17_500_000, 17_508_192),
                 holdout_bytes: int = 2_000_000):
    segs = np.asarray(segments, dtype=np.uint8)
    if segs.ndim == 1:
        segs = segs[None, :]
    segs = np.ascontiguousarray(segs)
    N, T = segs.shape
    oa = np.ascontiguousarray(np.asarray(orders, dtype=np.int32))
    da = np.ascontiguousarray(np.asarray(discounts, dtype=np.float64))
    bits = np.zeros((len(da), N, T, 8), dtype=np.float32)
    meta = np.zeros((N, T), dtype=np.int32)
    rc = get_lib().sscf_absdisc_scan(
        str(corpus_path).encode(), ctypes.c_longlong(exclude_span[0]),
        ctypes.c_longlong(exclude_span[1]), ctypes.c_longlong(holdout_bytes),
        int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
        int(len(oa)), ctypes.c_void_p(oa.ctypes.data),
        int(len(da)), ctypes.c_void_p(da.ctypes.data),
        ctypes.c_void_p(bits.ctypes.data), ctypes.c_void_p(meta.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"absdisc scan failed rc={rc}")
    return bits, meta


def scan_local_ppm(segments: np.ndarray,
                   orders: Sequence[int] = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32),
                   discounts: Sequence[float] = (0.0, 0.5, 0.75)):
    segs = np.asarray(segments, dtype=np.uint8)
    if segs.ndim == 1:
        segs = segs[None, :]
    segs = np.ascontiguousarray(segs)
    N, T = segs.shape
    oa = np.ascontiguousarray(np.asarray(orders, dtype=np.int32))
    da = np.ascontiguousarray(np.asarray(discounts, dtype=np.float64))
    bits = np.zeros((len(da), N, T, 8), dtype=np.float32)
    meta = np.zeros((N, T), dtype=np.int32)
    rc = get_lib().sscf_local_ppm_scan(
        int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
        int(len(oa)), ctypes.c_void_p(oa.ctypes.data),
        int(len(da)), ctypes.c_void_p(da.ctypes.data),
        ctypes.c_void_p(bits.ctypes.data), ctypes.c_void_p(meta.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"local ppm scan failed rc={rc}")
    return bits, meta
