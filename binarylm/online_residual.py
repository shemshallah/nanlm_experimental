"""Causal top-level online logistic residual mixer over model + retrieval experts.

Strictly prequential: at each byte/bit it predicts before observing the target
bit, then updates AdaGrad logistic weights from that observed bit.  Weights are
initialized to the identity on the fused model logit (w_full=1, others=0), so
the first prediction equals the base model.  Weight sets are selected by bit
position (8) and previous-byte character class (5 classes), strictly using the
previous observed byte.
"""
from __future__ import annotations

import ctypes
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

_CXX = r'''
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
    float* out_logits) {        // [N,T,8]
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
                    g2[ee] += xe * xe;
                    double nw = w[ee] + lr * err * xe / sqrt(g2[ee] + 1e-5);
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

_LIB = None


def get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    tmp = Path(tempfile.mkdtemp(prefix="sscf_online_resid_"))
    src = tmp / "or.cpp"; so = tmp / "or.so"
    src.write_text(_CXX)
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
    ]
    _LIB = lib
    return lib


def online_residual_mix(base_logits: np.ndarray, core_logits: np.ndarray,
                        retr_logits: Optional[np.ndarray],
                        target_bits: np.ndarray,
                        retr_mask: Optional[Sequence[int]] = None,
                        lr: float = 0.02, buckets: int = 5,
                        initial_prev_byte: int = 0) -> np.ndarray:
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
    rc = get_lib().sscf_online_residual_mix(
        int(N), int(T), int(C),
        ctypes.c_void_p(base.ctypes.data), ctypes.c_void_p(core.ctypes.data),
        ctypes.c_void_p(r.ctypes.data), ctypes.c_void_p(rm.ctypes.data),
        ctypes.c_void_p(y.ctypes.data), float(lr), int(buckets),
        int(initial_prev_byte),
        ctypes.c_void_p(out.ctypes.data))
    if rc != 0:
        raise RuntimeError(f"online residual mix failed rc={rc}")
    return out
