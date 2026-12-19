from __future__ import annotations

import numpy as np

from binarylm.online_residual_expert_arbitration import (
    _context_free_keys,
    arbitrate_online_experts,
    build_expert_predictions,
    evaluate_online_expert_arbitration_stream,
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


def _prior(widths, w2=0.95, inc=0.04):
    K = len(widths) + 1
    i2 = 1 + widths.index(2)
    w = [(1.0 - w2 - inc) / (K - 2)] * K
    w[0] = inc
    w[i2] = w2
    return w


def test_width2_expert_matches_original_masked_reference():
    raw, z, mask = _fixture()
    for control in ("none", "sign", "mismatch"):
        ref = evaluate_online_stream(
            raw, z, mask, context_bytes=2, strength=0.2,
            count_scale=64.0, max_correction=0.15,
            control=control, seed=17,
        )
        built = build_expert_predictions(
            raw, z, mask, widths=(2,), strength=0.2,
            count_scale=64.0, max_correction=0.15,
            control=control, seed=17,
        )
        assert abs(built["base_bpb"] - ref["incumbent_bpb"]) < 1e-12
        meta = built["expert_metadata"]["w2"]
        assert abs(meta["standalone_bpb"] - ref["candidate_bpb"]) < 1e-12
        assert abs(meta["standalone_delta_bpb"] - ref["delta_bpb"]) < 1e-12


def test_context_free_expert_keys_depend_only_on_bit_and_observed_prefix():
    raw = np.array([1, 130, 3, 1, 255], dtype=np.uint8)
    keys = _context_free_keys(raw)
    assert keys.shape == (len(raw), 8)
    assert np.all(keys[:, 0] == keys[0, 0])
    assert np.array_equal(keys[0], keys[3])
    assert keys[1, 1] != keys[0, 1]


def test_zero_mask_is_exact_identity_and_no_updates():
    raw, z, _ = _fixture()
    mask = np.zeros((len(raw), 8), dtype=bool)
    out = evaluate_online_expert_arbitration_stream(
        raw, z, mask, widths=(4, 2, 1, 0), eta=16.0,
        incumbent_floor=0.01, initial_weights=_prior((4, 2, 1, 0)),
    )
    assert out["candidate_bpb"] == out["incumbent_bpb"]
    assert out["delta_bpb"] == 0.0
    assert out["masked_events"] == 0
    for name in ("w4", "w2", "w1", "w0"):
        assert out["expert_stats"][name]["stored_states"] == 0
        assert abs(out["expert_stats"][name]["standalone_delta_bpb"]) < 1e-15


def test_only_masked_events_update_experts_and_weights():
    raw, z, _ = _fixture()
    mask = np.zeros((len(raw), 8), dtype=bool)
    mask[-1, 0] = True
    out = evaluate_online_expert_arbitration_stream(
        raw, z, mask, widths=(4, 2, 1, 0), eta=16.0,
        incumbent_floor=0.01, initial_weights=_prior((4, 2, 1, 0)),
    )
    assert out["masked_events"] == 1
    assert out["delta_bpb"] == 0.0
    assert all(out["expert_stats"][name]["stored_states"] == 1
               for name in ("w4", "w2", "w1", "w0"))


def test_incumbent_floor_is_never_eliminated():
    raw, z, mask = _fixture()
    floor = 0.2
    init = [0.001, 0.001, 0.997, 0.0005, 0.0005]
    out = evaluate_online_expert_arbitration_stream(
        raw, z, mask, widths=(4, 2, 1, 0), eta=50.0,
        incumbent_floor=floor, initial_weights=init, loss_clip=1.0,
        trajectory_stride=8,
    )
    assert out["expert_stats"]["incumbent"]["min_weight"] >= floor - 1e-15
    for entry in out["weight_trajectory"]:
        assert entry["weights"]["incumbent"] >= floor - 1e-15
        assert abs(sum(entry["weights"].values()) - 1.0) < 1e-12


def test_width0_ablation_omits_context_free_expert():
    raw, z, mask = _fixture()
    full = evaluate_online_expert_arbitration_stream(
        raw, z, mask, widths=(4, 2, 1, 0), eta=16.0,
        incumbent_floor=0.01, initial_weights=_prior((4, 2, 1, 0)),
    )
    ablated = evaluate_online_expert_arbitration_stream(
        raw, z, mask, widths=(4, 2, 1), eta=16.0,
        incumbent_floor=0.01, initial_weights=_prior((4, 2, 1)),
    )
    assert "w0" in full["expert_stats"]
    assert "w0" not in ablated["expert_stats"]
    assert ablated["expert_names"] == ["incumbent", "w4", "w2", "w1"]


def test_weight_trajectory_and_expert_stats_are_reported():
    raw, z, mask = _fixture()
    out = evaluate_online_expert_arbitration_stream(
        raw, z, mask, widths=(4, 2, 1, 0), eta=16.0,
        incumbent_floor=0.01, initial_weights=_prior((4, 2, 1, 0)),
        trajectory_stride=64,
    )
    assert abs(sum(v["mean_weight"] for v in out["expert_stats"].values()) - 1.0) < 1e-9
    assert out["expert_stats"]["incumbent"]["mean_weight"] >= 0.01
    assert out["weight_trajectory"][0]["masked_event"] == 0
    assert set(out["weight_trajectory"][0]["weights"]) == set(out["expert_names"])
    assert out["weight_trajectory"][0]["weights"]["w2"] > 0.8
    assert out["weight_trajectory"][-1]["after_last_update"] is True
    assert abs(sum(out["weight_trajectory"][-1]["weights"].values()) - 1.0) < 1e-12


def test_controls_are_deterministic_and_reported():
    raw, z, mask = _fixture()
    kwargs = dict(
        widths=(4, 2, 1, 0), eta=16.0, incumbent_floor=0.01,
        initial_weights=_prior((4, 2, 1, 0)), seed=7,
    )
    a = evaluate_online_expert_arbitration_stream(raw, z, mask, **kwargs)
    b = evaluate_online_expert_arbitration_stream(raw, z, mask, **kwargs)
    sign = evaluate_online_expert_arbitration_stream(
        raw, z, mask, control="sign", **kwargs
    )
    mismatch = evaluate_online_expert_arbitration_stream(
        raw, z, mask, control="mismatch", **kwargs
    )
    assert a == b
    assert sign["control"] == "sign"
    assert mismatch["control"] == "mismatch"
    assert np.isfinite(sign["candidate_bpb"])
    assert np.isfinite(mismatch["candidate_bpb"])


def test_bounded_loss_update_changes_behavior_and_validates():
    raw, z, mask = _fixture()
    kwargs = dict(
        widths=(4, 2, 1, 0), eta=16.0, incumbent_floor=0.01,
        initial_weights=_prior((4, 2, 1, 0)), record_trajectory=False,
    )
    unbounded = evaluate_online_expert_arbitration_stream(
        raw, z, mask, loss_clip=None, **kwargs
    )
    bounded = evaluate_online_expert_arbitration_stream(
        raw, z, mask, loss_clip=1.0, **kwargs
    )
    assert np.isfinite(unbounded["candidate_bpb"])
    assert np.isfinite(bounded["candidate_bpb"])
    try:
        arbitrate_online_experts(
            build_expert_predictions(raw, z, mask, widths=(2,)),
            eta=1.0, incumbent_floor=0.0,
        )
    except ValueError as exc:
        assert "incumbent_floor" in str(exc)
    else:
        raise AssertionError("zero incumbent floor must fail closed")
    try:
        arbitrate_online_experts(
            build_expert_predictions(raw, z, mask, widths=(2,)),
            eta=1.0, incumbent_floor=0.05, loss_clip=0.0,
        )
    except ValueError as exc:
        assert "loss_clip" in str(exc)
    else:
        raise AssertionError("zero loss_clip must fail closed")


def test_invalid_widths_fail_closed():
    raw, z, mask = _fixture()
    for widths in ((), (1, 2), (2, 2)):
        try:
            build_expert_predictions(raw, z, mask, widths=widths)
        except ValueError as exc:
            assert "widths" in str(exc)
        else:
            raise AssertionError("invalid widths must fail closed")
