"""Exact full-corpus suffix-array long-context retrieval channel.

Non-parametric frontier retrieval expert: builds a suffix array over the
train-only masked corpus with calibration span and holdout region zeroed, then
answers strictly causal long-context queries by finding the longest matching
context in the suffix index and counting next-byte outcomes over all (or a
deterministic evenly-spaced sample of) matching suffixes.  Bit logits are
computed conditionally on prefix bits exactly like the other retrieval
channels.

No model weights, no tokenizer and no third-party architecture are involved;
only the suffix index construction optionally uses the MIT/BSD-licensed
pydivsufsort helper.  Queries are always read-only.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

_CXX = r'''
#include <vector>
#include <fstream>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <omp.h>
using namespace std;
using u8 = uint8_t; using u32 = uint32_t;
static inline int cmp_suffix_prefix(const vector<u8>& corpus, long long clen,
                                    u32 pos, const u8* q, int qlen) {
    long long avail = clen - (long long)pos;
    int n = (int)min<long long>(qlen, avail);
    for (int k = 0; k < n; k++) {
        u8 a = corpus[(size_t)pos + k], b = q[k];
        if (a < b) return -1;
        if (a > b) return 1;
    }
    if (n < qlen) return -1; // suffix ended before pattern
    return 0;
}
extern "C" int sscf_suffix_scan(
    const char* corpus_path, const char* sa_path,
    int N, int T, const unsigned char* queries,
    int n_lens, const int* lens, int min_len, int max_scan,
    int n_betas, const double* betas,
    float* out_bits, int* out_meta) {
    ifstream fc(corpus_path, ios::binary | ios::ate);
    if (!fc) return 1;
    long long clen = fc.tellg(); fc.seekg(0);
    vector<u8> corpus((size_t)clen);
    fc.read((char*)corpus.data(), clen);
    if (!fc) return 2;
    ifstream fs(sa_path, ios::binary | ios::ate);
    if (!fs) return 3;
    long long nsa_bytes = fs.tellg(); fs.seekg(0);
    long long nsa = nsa_bytes / (long long)sizeof(int32_t);
    vector<int32_t> sa((size_t)nsa);
    fs.read((char*)sa.data(), nsa_bytes);
    if (!fs) return 4;
    // Basic validation: SA entries must be valid corpus positions.
    for (long long j = 0; j < min<long long>(1024, nsa); j++) {
        if (sa[j] < 0 || (long long)sa[j] >= clen) return 5;
    }
    long long NB = (long long)N * T;
    for (long long i = 0; i < NB * 8 * (long long)n_betas; i++) out_bits[i] = 0.0f;
    for (long long i = 0; i < NB; i++) out_meta[i] = 0;
    vector<int> uniq_lens;
    for (int li = 0; li < n_lens; li++) {
        int L = lens[li];
        if (L >= min_len && L < T) uniq_lens.push_back(L);
    }
    sort(uniq_lens.begin(), uniq_lens.end(), greater<int>());
    uniq_lens.erase(unique(uniq_lens.begin(), uniq_lens.end()), uniq_lens.end());
    if (uniq_lens.empty()) return 6;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int b = 0; b < N; b++) {
        const u8* s = queries + (size_t)b * T;
        vector<u32> cnt(256);
        long long cum[257];
        for (int i = 1; i < T; i++) {
            int foundL = 0;
            long long lo = 0, hi = 0;
            for (int L0 : uniq_lens) {
                int L = min(L0, i);
                if (L < min_len) continue;
                const u8* q = s + (i - L);
                // lower_bound: first suffix with cmp >= 0
                long long l = 0, r = nsa;
                while (l < r) {
                    long long mid = (l + r) >> 1;
                    int c = cmp_suffix_prefix(corpus, clen, (u32)sa[(size_t)mid], q, L);
                    if (c < 0) l = mid + 1; else r = mid;
                }
                long long lb = l;
                // upper_bound: first suffix with cmp > 0
                l = lb; r = nsa;
                while (l < r) {
                    long long mid = (l + r) >> 1;
                    int c = cmp_suffix_prefix(corpus, clen, (u32)sa[(size_t)mid], q, L);
                    if (c <= 0) l = mid + 1; else r = mid;
                }
                long long ub = l;
                if (ub > lb) { foundL = L; lo = lb; hi = ub; break; }
            }
            if (foundL == 0) continue;
            fill(cnt.begin(), cnt.end(), 0u);
            long long matches = hi - lo;
            long long step = 1;
            if (matches > (long long)max_scan) step = (matches + max_scan - 1) / max_scan;
            unsigned int sampled = 0;
            for (long long j = lo; j < hi; j += step) {
                long long p0 = (long long)sa[(size_t)j];
                long long nxt = p0 + foundL;
                if (nxt < clen) { cnt[corpus[(size_t)nxt]]++; sampled++; }
            }
            if (sampled == 0) continue;
            cum[0] = 0;
            for (int v = 0; v < 256; v++) cum[v + 1] = cum[v] + (long long)cnt[v];
            int dist = 0;
            for (int v = 0; v < 256; v++) if (cnt[v] > 0) dist++;
            int y = s[i];
            for (int bi = 0; bi < n_betas; bi++) {
                double beta = betas[bi];
                if (beta < 0.0) beta = (-beta) * (double)dist;
                if (beta < 1e-6) beta = 1e-6;
                int pfx = 0;
                for (int bit = 0; bit < 8; bit++) {
                    int width = 1 << (8 - bit);
                    int a = pfx * width, mid = a + (width >> 1), hi2 = a + width;
                    double m0 = (double)(cum[mid] - cum[a]);
                    double m1 = (double)(cum[hi2] - cum[mid]);
                    double p1 = (m1 + beta) / (m0 + m1 + 2.0 * beta);
                    if (p1 < 1e-7) p1 = 1e-7;
                    if (p1 > 1.0 - 1e-7) p1 = 1.0 - 1e-7;
                    double full = log(p1 / (1.0 - p1));
                    if (full < -8.0) full = -8.0;
                    if (full > 8.0) full = 8.0;
                    out_bits[((size_t)bi * NB + (size_t)b * T + i) * 8 + bit] = (float)full;
                    pfx = (pfx << 1) | ((y >> (7 - bit)) & 1);
                }
            }
            long long cval = sampled > 0xffffff ? 0xffffff : sampled;
            out_meta[(size_t)b * T + i] = (int32_t)((foundL << 24) | cval);
        }
    }
    return 0;
}
'''

_LIB_CACHE = None


def get_suffix_lib():
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    tmp = Path(tempfile.mkdtemp(prefix="sscf_suffix_retr_"))
    src = tmp / "suffix_scan.cpp"
    so = tmp / "suffix_scan.so"
    src.write_text(_CXX)
    subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-fopenmp",
                    "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    lib.sscf_suffix_scan.restype = ctypes.c_int
    lib.sscf_suffix_scan.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    _LIB_CACHE = lib
    return lib


def prepare_zeroed_corpus(src_corpus: str, out_corpus: str,
                          exclude_span=(17_500_000, 17_508_192),
                          holdout_bytes: int = 2_000_000) -> str:
    """Copy corpus and zero the calibration span and tail holdout."""
    out = Path(out_corpus)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size == Path(src_corpus).stat().st_size:
        return str(out)
    data = bytearray(Path(src_corpus).read_bytes())
    lo, hi = int(exclude_span[0]), int(exclude_span[1])
    if hi > lo:
        data[lo:hi] = b"\x00" * (hi - lo)
    if holdout_bytes > 0:
        cut = max(0, len(data) - int(holdout_bytes))
        data[cut:] = b"\x00" * (len(data) - cut)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    return str(out)


def build_suffix_array(corpus_path: str, sa_path: str, chunk_check: bool = False) -> str:
    """Build full suffix array (int32 .npy) with pydivsufsort."""
    import pydivsufsort
    out = Path(sa_path)
    if out.exists() and out.stat().st_size > 0:
        return str(out)
    raw = Path(corpus_path).read_bytes()
    if chunk_check:
        raw = raw[:1 << 20]
    sa = pydivsufsort.divsufsort(raw)
    arr = np.asarray(sa, dtype=np.int32)
    tmp = out.with_name(out.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, out)
    return str(out)


def scan_suffix(corpus_path: str, sa_path: str, segments: np.ndarray,
                lens: Sequence[int] = (128, 64, 48, 32), min_len: int = 32,
                betas: Sequence[float] = (0.25, 1.0, -4.0),
                max_scan: int = 2048):
    """Return (bits [C,N,T,8], meta [N,T]) strictly causal suffix channel."""
    segs = np.asarray(segments, dtype=np.uint8)
    if segs.ndim == 1:
        segs = segs[None, :]
    segs = np.ascontiguousarray(segs)
    N, T = segs.shape
    lens_a = np.ascontiguousarray(np.asarray(lens, dtype=np.int32))
    betas_a = np.ascontiguousarray(np.asarray(betas, dtype=np.float64))
    bits = np.zeros((len(betas_a), N, T, 8), dtype=np.float32)
    meta = np.zeros((N, T), dtype=np.int32)
    lib = get_suffix_lib()
    rc = lib.sscf_suffix_scan(
        str(corpus_path).encode(), str(sa_path).encode(),
        int(N), int(T), ctypes.c_void_p(segs.ctypes.data),
        int(len(lens_a)), ctypes.c_void_p(lens_a.ctypes.data),
        int(min_len), int(max_scan),
        int(len(betas_a)), ctypes.c_void_p(betas_a.ctypes.data),
        ctypes.c_void_p(bits.ctypes.data), ctypes.c_void_p(meta.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"suffix scan failed rc={rc}")
    return bits, meta
