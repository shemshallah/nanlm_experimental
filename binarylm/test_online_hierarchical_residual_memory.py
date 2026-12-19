import numpy as np

from binarylm.online_hierarchical_residual_memory import evaluate_online_residual_memory


def test_segment_local_memory_starts_empty_and_first_bit_is_incumbent():
    c = np.zeros((16, 4), dtype=np.uint8)
    y = np.array([0, 255] * 8, dtype=np.uint8)
    z = np.zeros((16, 8), dtype=np.float32)
    z[:, 0] = 2.0
    out = evaluate_online_residual_memory(
        c, y, z, hierarchy_widths=(2,), strength=0.8,
        count_scale=1.0, min_support=1, min_coherence=0.0,
    )
    assert out["corrected_logits"][0, 0] == z[0, 0]
    assert np.isfinite(out["online_bpb"])


def test_hierarchical_backoff_uses_broader_state_when_exact_is_sparse():
    c = np.zeros((12, 4), dtype=np.uint8)
    # Unique four-byte contexts, but identical two-byte suffixes and target stream.
    c[:, 0] = np.arange(12, dtype=np.uint8)
    c[:, 1] = np.arange(12, dtype=np.uint8) * 7
    c[:, 2:] = 9
    y = np.zeros(12, dtype=np.uint8)
    z = np.full((12, 8), 2.0, dtype=np.float32)
    out = evaluate_online_residual_memory(
        c, y, z, hierarchy_widths=(4, 2, 1, 0), strength=0.8,
        count_scale=1.0, min_support=2, min_coherence=0.0,
    )
    assert out["backoff_histogram"]["1"] > 0 or out["backoff_histogram"]["2"] > 0 or out["backoff_histogram"]["3"] > 0


def test_memory_is_reset_between_segments():
    c = np.zeros((8, 2), dtype=np.uint8)
    y = np.zeros(8, dtype=np.uint8)
    z = np.full((8, 8), 2.0, dtype=np.float32)
    kwargs = dict(hierarchy_widths=(2, 1, 0), strength=0.5,
                  count_scale=2.0, min_support=2, min_coherence=0.0)
    a = evaluate_online_residual_memory(c, y, z, **kwargs)
    b = evaluate_online_residual_memory(c, y, z, **kwargs)
    np.testing.assert_array_equal(a["corrected_logits"], b["corrected_logits"])
    assert a["online_bpb"] == b["online_bpb"]


def test_invalid_hierarchy_fails_closed():
    c = np.zeros((3, 2), dtype=np.uint8)
    y = np.zeros(3, dtype=np.uint8)
    z = np.zeros((3, 8), dtype=np.float32)
    try:
        evaluate_online_residual_memory(c, y, z, hierarchy_widths=(1, 2))
    except ValueError as exc:
        assert "descending" in str(exc)
    else:
        raise AssertionError("unordered hierarchy must fail closed")

def test_online_controls_are_deterministic_and_reported():
    c = np.zeros((20, 4), dtype=np.uint8)
    y = np.array([0, 255] * 10, dtype=np.uint8)
    z = np.zeros((20, 8), dtype=np.float32)
    z[:, 0] = 2.0
    kwargs = dict(hierarchy_widths=(4, 2, 1, 0), strength=0.5,
                  count_scale=2.0, min_support=1, min_coherence=0.0)
    sign = evaluate_online_residual_memory(c, y, z, control="sign_destroyed", seed=7, **kwargs)
    mismatch = evaluate_online_residual_memory(c, y, z, control="context_mismatch", seed=7, **kwargs)
    assert sign["control"] == "sign_destroyed"
    assert mismatch["control"] == "context_mismatch"
    assert np.isfinite(sign["online_bpb"]) and np.isfinite(mismatch["online_bpb"])
