from __future__ import annotations

import numpy as np

from binarylm.online_residual_memory import (
    bernoulli_bpb, build_online_keys, evaluate_online_stream,
)


def _uniform_stream(n=120):
    raw = np.tile(np.array([10, 20], dtype=np.uint8), n // 2)
    z = np.zeros((len(raw), 8), dtype=np.float64)
    mask = np.ones((len(raw), 8), dtype=bool)
    return raw, z, mask


def test_bernoulli_bpb_is_bits_per_byte():
    p = np.full((4, 8), 0.5, dtype=np.float64)
    bits = np.zeros((4, 8), dtype=np.float64)
    assert abs(bernoulli_bpb(p, bits) - 8.0) < 1e-12


def test_keys_are_prefix_causal_and_ignore_later_stream():
    raw, _, _ = _uniform_stream(40)
    base = build_online_keys(raw, 2)
    # Changing the LSB target bit at byte 20 must not change any key at t<=20:
    # the LSB is never part of any earlier observed prefix, and context uses t-1 bytes.
    changed = raw.copy()
    changed[20] ^= 1
    altered = build_online_keys(changed, 2)
    np.testing.assert_array_equal(base[:21], altered[:21])
    # Changing an MSB target bit changes later bit-prefix keys at the same byte
    # but never the MSB key itself or earlier bytes.
    changed2 = raw.copy()
    changed2[20] ^= 128
    altered2 = build_online_keys(changed2, 2)
    np.testing.assert_array_equal(base[:20], altered2[:20])
    np.testing.assert_array_equal(base[20, 0:1], altered2[20, 0:1])


def test_zero_mask_is_exact_identity():
    raw, z, _ = _uniform_stream(40)
    mask = np.zeros((len(raw), 8), dtype=bool)
    out = evaluate_online_stream(
        raw, z, mask, context_bytes=1, strength=0.5, count_scale=2.0,
        max_correction=0.4,
    )
    assert out["candidate_bpb"] == out["incumbent_bpb"]
    assert out["delta_bpb"] == 0.0
    assert out["coverage"] == 0.0


def test_online_repeated_context_learns_and_beats_controls():
    raw, z, mask = _uniform_stream(200)
    kwargs = dict(context_bytes=1, strength=0.5, count_scale=2.0,
                  max_correction=0.4)
    true = evaluate_online_stream(raw, z, mask, **kwargs)
    sign = evaluate_online_stream(raw, z, mask, control="sign", seed=7, **kwargs)
    mism = evaluate_online_stream(raw, z, mask, control="mismatch", seed=7, **kwargs)
    assert true["candidate_bpb"] < true["incumbent_bpb"]
    assert true["candidate_bpb"] < sign["candidate_bpb"]
    assert true["candidate_bpb"] < mism["candidate_bpb"]
    assert true["covered_events"] > 0
