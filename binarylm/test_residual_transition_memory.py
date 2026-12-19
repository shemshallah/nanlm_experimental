from __future__ import annotations
import numpy as np
from binarylm.residual_transition_memory import (
    surprise_signature, build_transition_memory, query_transition_memory,
    evaluate_transition_memory,
)


def test_surprise_signature_encodes_realized_probability():
    y = np.array([0, 255], dtype=np.uint8)
    z = np.zeros((2, 8), dtype=np.float32)
    z[0] = 3.0
    z[1] = -3.0
    sig = surprise_signature(y, z)
    assert sig.shape == (2,) and sig.dtype == np.uint16
    assert int(sig[0]) == int(sig[1])


def test_first_row_has_no_transition_evidence():
    c = np.zeros((6, 2), dtype=np.uint8)
    y = np.array([0, 255, 0, 255, 0, 255], dtype=np.uint8)
    z = np.zeros((6, 8), dtype=np.float32)
    z[:, 0] = np.array([2, -2, 2, -2, 2, -2])
    m = build_transition_memory(c, y, z, protocol="prequential",
                                source_sha256="s", model_sha256="m")
    sums, _, counts = query_transition_memory(m, c, y, z)
    assert not np.any(counts[0])
    assert np.any(counts[1:] > 0)
    assert np.all(np.isfinite(sums))


def test_transition_memory_rejects_context_width_above_four():
    c = np.zeros((3, 5), dtype=np.uint8)
    y = np.zeros(3, dtype=np.uint8)
    z = np.zeros((3, 8), dtype=np.float32)
    try:
        build_transition_memory(c, y, z, protocol="prequential",
                                source_sha256="s", model_sha256="m")
    except ValueError as exc:
        assert "context_bytes" in str(exc)
    else:
        raise AssertionError("context width >4 must fail closed")


def test_evaluator_reports_controls_and_finite_scores():
    c = np.zeros((12, 2), dtype=np.uint8)
    y = np.array([0, 255] * 6, dtype=np.uint8)
    z = np.zeros((12, 8), dtype=np.float32)
    z[:, 0] = np.tile([2.0, -2.0], 6)
    m = build_transition_memory(c, y, z, protocol="prequential",
                                source_sha256="s", model_sha256="m")
    result = evaluate_transition_memory(m, c, y, z)
    assert np.isfinite(result["transition_bpb"])
    assert "sign_destroyed_control_bpb" in result
    assert "mismatched_context_control_bpb" in result
    assert result["corrected_logits"].shape == (12, 8)
