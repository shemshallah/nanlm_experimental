from __future__ import annotations

import numpy as np
import pytest

import test_adapter_bootstrap
test_adapter_bootstrap.bootstrap()

from binarylm.prequential_residual_memory import (
    build_residual_memory, correct_logits, evaluate_residual_memory,
    query_residual_memory, save_residual_memory, load_residual_memory, bit_bpb,
)


def fixture():
    rng = np.random.default_rng(41)
    targets = rng.integers(0, 256, 512, dtype=np.uint8)
    contexts = rng.integers(0, 256, (512, 4), dtype=np.uint8)
    logits = rng.normal(0, 0.8, (512, 8)).astype(np.float32)
    return contexts, targets, logits


def test_residual_memory_roundtrip_and_sorted_keys(tmp_path):
    c, y, z = fixture()
    m = build_residual_memory(c, y, z, protocol="prequential",
                              source_sha256="source", model_sha256="model")
    assert np.all(m["keys"][1:] > m["keys"][:-1])
    path = tmp_path / "residual.npz"
    save_residual_memory(path, m)
    loaded = load_residual_memory(path)
    assert loaded["protocol"] == "prequential"
    for key in ("keys", "residual_sum", "abs_residual_sum", "counts"):
        np.testing.assert_array_equal(loaded[key], m[key])


def test_zero_support_is_exact_identity():
    z = np.random.default_rng(3).normal(size=(3, 8)).astype(np.float32)
    out = correct_logits(z, np.zeros_like(z), np.zeros_like(z),
                         strength=2.0, count_scale=4)
    np.testing.assert_array_equal(out, z)


def test_query_uses_observed_bit_prefix_and_returns_support():
    c, y, z = fixture()
    m = build_residual_memory(c, y, z, protocol="disjoint",
                              source_sha256="source", model_sha256="model")
    sums, absolute, counts = query_residual_memory(m, c[:10], y[:10])
    assert sums.shape == absolute.shape == counts.shape == (10, 8)
    assert np.all(counts >= 1)
    # Changing a future target bit cannot change earlier-bit keys.
    y2 = y[:1].copy() ^ np.uint8(1)
    s1, _, n1 = query_residual_memory(m, c[:1], y[:1])
    s2, _, n2 = query_residual_memory(m, c[:1], y2)
    np.testing.assert_array_equal(s1[:, :7], s2[:, :7])
    np.testing.assert_array_equal(n1[:, :7], n2[:, :7])


def test_rejects_noncausal_or_unprovenanced_build():
    c, y, z = fixture()
    with pytest.raises(ValueError, match="protocol"):
        build_residual_memory(c, y, z, protocol="in_sample",
                              source_sha256="s", model_sha256="m")
    with pytest.raises(ValueError, match="required"):
        build_residual_memory(c, y, z, protocol="prequential",
                              source_sha256="", model_sha256="m")


def test_controls_and_metrics_are_reported():
    c, y, z = fixture()
    m = build_residual_memory(c, y, z, protocol="prequential",
                              source_sha256="source", model_sha256="model")
    result = evaluate_residual_memory(m, c, y, z, seed=9)
    assert set(("incumbent_bpb", "residual_memory_bpb",
                "sign_destroyed_control_bpb", "mismatched_context_control_bpb",
                "coverage", "mean_support", "support_bins")) <= set(result)


def test_source_and_paired_derivative_are_excluded():
    from binarylm.prequential_residual_memory import exclude_source_segments
    candidates = ["wiki_valid_clean__0", "wiki_valid_noise__0",
                  "wiki_valid_clean__1", "dev_clean__0"]
    kept = exclude_source_segments(
        candidates, "wiki_valid_clean__0", "wiki_valid_noise__0")
    assert kept == ["wiki_valid_clean__1", "dev_clean__0"]
    with pytest.raises(ValueError, match="absent"):
        exclude_source_segments(candidates, "missing", "wiki_valid_noise__0")

def test_bit_bpb_reports_bits_per_byte():
    z = np.zeros((4, 8), dtype=np.float32)
    y = np.zeros(4, dtype=np.uint8)
    assert abs(bit_bpb(z, y) - 8.0) < 1e-12

