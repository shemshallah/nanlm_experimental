from __future__ import annotations

import numpy as np

from binarylm.online_hierarchical_residual_memory import (
    build_hierarchy_keys,
    context_free_dominance_from_level_stats,
    evaluate_online_hierarchical_stream,
)
from binarylm.online_residual_memory import evaluate_online_stream


def _fixture():
    raw = np.tile(np.array([10, 20, 10, 30, 20, 10, 40, 20], dtype=np.uint8), 8)
    z = np.zeros((len(raw), 8), dtype=np.float64)
    z[:, 0] = 0.7
    z[:, 3] = -1.1
    mask = np.ones((len(raw), 8), dtype=bool)
    mask[::7, 2] = False
    return raw, z, mask


def test_hierarchy_exact_width_matches_original_reference():
    raw, z, mask = _fixture()
    kwargs = dict(strength=0.2, count_scale=64.0, max_correction=0.15)
    for width in (1, 2, 4):
        for control, hcontrol in (("none", "none"), ("sign", "sign"),
                                  ("mismatch", "mismatch")):
            ref = evaluate_online_stream(
                raw, z, mask, context_bytes=width, control=control,
                seed=17, **kwargs
            )
            new = evaluate_online_hierarchical_stream(
                raw, z, mask, hierarchy_widths=(width,), control=hcontrol,
                seed=17, **kwargs
            )
            assert abs(ref["incumbent_bpb"] - new["incumbent_bpb"]) < 1e-12
            assert abs(ref["candidate_bpb"] - new["online_bpb"]) < 1e-12
            assert abs(ref["delta_bpb"] - new["delta_bpb"]) < 1e-12


def test_context_free_keys_depend_only_on_bit_and_observed_prefix():
    raw = np.array([1, 130, 3, 1, 255], dtype=np.uint8)
    keys = build_hierarchy_keys(raw, (0,))[0]
    assert keys.shape == (len(raw), 8)
    assert np.all(keys[:, 0] == keys[0, 0])
    assert np.array_equal(keys[0], keys[3])
    assert keys[1, 1] != keys[0, 1]


def test_zero_mask_is_exact_identity_and_no_updates():
    raw, z, _ = _fixture()
    mask = np.zeros((len(raw), 8), dtype=bool)
    out = evaluate_online_hierarchical_stream(
        raw, z, mask, hierarchy_widths=(4, 2, 1, 0), strength=0.8,
        count_scale=1.0,
    )
    assert out["online_bpb"] == out["incumbent_bpb"]
    assert out["delta_bpb"] == 0.0
    assert out["selected_events"] == 0
    assert out["masked_events"] == 0
    assert all(v["stored_states"] == 0 for v in out["level_stats"].values())


def test_only_masked_events_update_memory():
    raw, z, _ = _fixture()
    mask = np.zeros((len(raw), 8), dtype=bool)
    mask[-1, 0] = True
    out = evaluate_online_hierarchical_stream(
        raw, z, mask, hierarchy_widths=(4, 2, 1, 0), strength=0.8,
        count_scale=1.0,
    )
    assert out["masked_events"] == 1
    assert out["selected_events"] == 0
    assert out["delta_bpb"] == 0.0
    assert all(v["stored_states"] == 1 for v in out["level_stats"].values())


def test_mask_gates_updates_and_level_statistics_are_reported():
    raw, z, mask = _fixture()
    out = evaluate_online_hierarchical_stream(
        raw, z, mask, hierarchy_widths=(4, 2, 1, 0), strength=0.4,
        count_scale=4.0,
    )
    assert out["masked_events"] == int(mask.sum())
    assert out["selected_events"] > 0
    assert set(out["level_stats"]) == {"4", "2", "1", "0"}
    contribution_sum = 0.0
    for stats in out["level_stats"].values():
        assert set(stats) == {
            "selected_events", "coverage", "mean_support_when_selected",
            "bpb_contribution", "stored_states",
        }
        assert stats["selected_events"] >= 0
        assert stats["coverage"] >= 0.0
        assert np.isfinite(stats["bpb_contribution"])
        contribution_sum += stats["bpb_contribution"]
    assert abs(out["sum_level_bpb_contribution"] + out["delta_bpb"]) < 1e-12
    assert abs(contribution_sum + out["delta_bpb"]) < 1e-12
    dominance = out["context_free_dominance"]
    assert dominance["context_free_dominated"] == bool(
        2.0 * abs(dominance["context_free_bpb_contribution"])
        > dominance["absolute_contribution_sum"] > 0.0
    )


def test_context_free_dominance_rule_uses_strict_majority():
    not_dominant = context_free_dominance_from_level_stats({
        "4": {"bpb_contribution": 0.0010},
        "2": {"bpb_contribution": 0.0005},
        "0": {"bpb_contribution": 0.0006},
    })
    assert not not_dominant["context_free_dominated"]
    assert abs(not_dominant["context_free_absolute_share"] - 0.0006 / 0.0021) < 1e-12
    dominant = context_free_dominance_from_level_stats({
        "4": {"bpb_contribution": 0.0005},
        "2": {"bpb_contribution": -0.0005},
        "0": {"bpb_contribution": 0.0012},
    })
    assert dominant["context_free_dominated"]
    assert dominant["largest_absolute_contributor"] == "0"


def test_segment_memory_starts_empty_and_is_reset():
    raw, z, mask = _fixture()
    kwargs = dict(hierarchy_widths=(4, 2, 1, 0), strength=0.4,
                  count_scale=4.0)
    a = evaluate_online_hierarchical_stream(raw, z, mask, **kwargs)
    b = evaluate_online_hierarchical_stream(raw, z, mask, **kwargs)
    assert a == b


def test_invalid_hierarchy_fails_closed():
    raw, z, mask = _fixture()
    try:
        evaluate_online_hierarchical_stream(
            raw, z, mask, hierarchy_widths=(1, 2)
        )
    except ValueError as exc:
        assert "descending" in str(exc)
    else:
        raise AssertionError("unordered hierarchy must fail closed")


def test_online_controls_are_deterministic_and_reported():
    raw, z, mask = _fixture()
    kwargs = dict(hierarchy_widths=(4, 2, 1, 0), strength=0.4,
                  count_scale=4.0, seed=7)
    a = evaluate_online_hierarchical_stream(raw, z, mask, **kwargs)
    b = evaluate_online_hierarchical_stream(raw, z, mask, **kwargs)
    sign = evaluate_online_hierarchical_stream(
        raw, z, mask, control="sign", **kwargs
    )
    mismatch = evaluate_online_hierarchical_stream(
        raw, z, mask, control="mismatch", **kwargs
    )
    assert a == b
    assert sign["control"] == "sign"
    assert mismatch["control"] == "mismatch"
    assert np.isfinite(sign["online_bpb"]) and np.isfinite(mismatch["online_bpb"])
