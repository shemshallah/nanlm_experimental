from __future__ import annotations

import numpy as np

from binarylm.temporal_residual_field import (
    build_temporal_residual_memory, query_temporal_residual_memory,
    correct_temporal_logits, evaluate_temporal_residual_memory,
)


def test_temporal_field_detects_persistent_and_alternating_states():
    # Same context/target key recurs in four chronological blocks. All rows
    # share identical causal keys; logits encode controlled signed residuals.
    c = np.zeros((8, 2), dtype=np.uint8)
    y = np.zeros(8, dtype=np.uint8)
    # For target bit 0, p=0.8 gives residual -0.8. Keep that
    # direction in every chronological block.
    z = np.zeros((8, 8), dtype=np.float32)
    z[:, 0] = 1.386
    m = build_temporal_residual_memory(
        c, y, z, block_size=2, protocol="prequential",
        source_sha256="s", model_sha256="m")
    mean, support, coherence = query_temporal_residual_memory(
        m, c[:1], y[:1], decay_rate=0.0)
    assert support[0, 0] > 0
    # Blocks 0-3 contain a persistent sign for bit 0; its coherence is high.
    assert coherence[0, 0] > 0.9


def test_regime_decay_prefers_recent_block():
    c = np.zeros((4, 1), dtype=np.uint8)
    # The bit-0 target changes from 0 to 1 while its causal key remains
    # identical (bit 0 has an empty observed-prefix).
    y = np.array([0, 0, 128, 128], dtype=np.uint8)
    z = np.zeros((4, 8), dtype=np.float32)
    # Old regime: p(bit=1) high when target is 0. New regime: p(bit=1)
    # low when target is 1. Residual direction genuinely reverses.
    z[:2, 0] = 2.0
    z[2:, 0] = -2.0
    m = build_temporal_residual_memory(
        c, y, z, block_size=2, protocol="prequential",
        source_sha256="s", model_sha256="m")
    old, _, _ = query_temporal_residual_memory(m, c[:1], y[:1], decay_rate=0.0)
    recent, _, _ = query_temporal_residual_memory(m, c[:1], y[:1], decay_rate=2.0)
    assert recent[0, 0] > old[0, 0]


def test_zero_evidence_is_exact_identity():
    z = np.random.default_rng(4).normal(size=(2, 8)).astype(np.float32)
    out = correct_temporal_logits(z, np.zeros_like(z), np.zeros_like(z),
                                  np.zeros_like(z), strength=1)
    np.testing.assert_array_equal(out, z)

def test_alternating_residuals_are_suppressed():
    c = np.zeros((8, 1), dtype=np.uint8)
    y = np.array([0, 0, 128, 128, 0, 0, 128, 128], dtype=np.uint8)
    z = np.zeros((8, 8), dtype=np.float32)
    z[:, 0] = np.array([2.0, 2.0, -2.0, -2.0, 2.0, 2.0, -2.0, -2.0])
    m = build_temporal_residual_memory(
        c, y, z, block_size=2, protocol="prequential",
        source_sha256="s", model_sha256="m")
    _, support, coherence = query_temporal_residual_memory(
        m, c[:1], y[:1], decay_rate=0.0)
    assert support[0, 0] > 0
    assert coherence[0, 0] < 0.05
    query_mean, query_support, query_coherence = query_temporal_residual_memory(
        m, c, y, decay_rate=0.0)
    corrected = correct_temporal_logits(
        z, query_mean, query_support, query_coherence,
        strength=1.0, min_coherence=0.15)
    np.testing.assert_array_equal(corrected[:, 0], z[:, 0])

def test_fractional_decay_support_preserves_weighted_residual_mean():
    z = np.zeros((1, 8), dtype=np.float32)
    mean = np.full((1, 8), 0.4, dtype=np.float64)
    support = np.full((1, 8), 0.25, dtype=np.float64)
    coherence = np.ones((1, 8), dtype=np.float64)
    out = correct_temporal_logits(
        z, mean, support, coherence, strength=1.0,
        count_scale=1.0, max_correction=0.15, min_coherence=0.15)
    # p'=0.5 + (0.25/1.25)*0.4 = 0.58
    expected = np.log(0.58 / 0.42)
    np.testing.assert_allclose(out[0, 0], expected, rtol=1e-6, atol=1e-6)

def test_temporal_evaluator_reports_controls_and_calibration_can_skip_them():
    c = np.zeros((12, 1), dtype=np.uint8)
    y = np.array([0, 0, 128, 128] * 3, dtype=np.uint8)
    z = np.zeros((12, 8), dtype=np.float32)
    z[:, 0] = np.tile([2.0, 2.0, -2.0, -2.0], 3)
    memory = build_temporal_residual_memory(
        c, y, z, block_size=2, protocol="prequential",
        source_sha256="s", model_sha256="m")
    full = evaluate_temporal_residual_memory(memory, c, y, z)
    light = evaluate_temporal_residual_memory(
        memory, c, y, z, include_controls=False)
    assert "sign_destroyed_control_bpb" in full
    assert "mismatched_context_control_bpb" in full
    assert "sign_destroyed_control_bpb" not in light
    assert np.isfinite(full["temporal_bpb"])
