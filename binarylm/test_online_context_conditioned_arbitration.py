from __future__ import annotations

import numpy as np

from binarylm.online_context_conditioned_arbitration import (
    arbitrate_context_conditioned,
)
from binarylm.online_residual_expert_arbitration import build_expert_predictions


def _fixture():
    raw = np.tile(np.array([10, 20, 10, 30, 20, 10, 40, 20], dtype=np.uint8), 16)
    z = np.zeros((len(raw), 8), dtype=np.float64)
    z[:, 0] = np.linspace(-1.5, 1.5, len(raw))
    z[:, 3] = -0.7
    mask = np.ones((len(raw), 8), dtype=bool)
    mask[::7, 2] = False
    return raw, z, mask


def _built():
    raw, z, mask = _fixture()
    return build_expert_predictions(
        raw, z, mask, widths=(4, 2, 1), strength=0.2,
        count_scale=64.0, max_correction=0.15,
    )


def _run(built, **kwargs):
    params = dict(
        eta_global=1.0, eta_local=2.0, incumbent_floor=0.01,
        loss_clip=1.0, shrinkage=64.0, disagreement_scale=0.01,
    )
    params.update(kwargs)
    return arbitrate_context_conditioned(built, **params)


def test_context_conditioned_is_deterministic_and_reports_four_states():
    built = _built()
    a = _run(built, record_trajectory=True, trajectory_stride=1)
    b = _run(built, record_trajectory=True, trajectory_stride=1)
    assert a == b
    assert set(a["state_counts"]) == {"0", "1", "2", "3"}
    assert sum(a["state_counts"].values()) == built["masked_events"]
    assert len(a["weight_trajectory"]) > 0


def test_global_only_variant_is_exactly_local_disabled():
    built = _built()
    a = _run(built, local_enabled=False)
    b = _run(built, local_enabled=False, disagreement_rate=False, shrinkage=0.0)
    assert a["candidate_bpb"] == b["candidate_bpb"]
    assert a["delta_bpb"] == b["delta_bpb"]


def test_local_shrinkage_and_disagreement_ablation_are_operational():
    built = _built()
    full = _run(built, local_enabled=True, disagreement_rate=True, shrinkage=64.0)
    no_disagreement = _run(built, local_enabled=True, disagreement_rate=False, shrinkage=64.0)
    no_shrinkage = _run(built, local_enabled=True, disagreement_rate=True, shrinkage=0.0)
    assert np.isfinite(full["candidate_bpb"])
    assert np.isfinite(no_disagreement["candidate_bpb"])
    assert np.isfinite(no_shrinkage["candidate_bpb"])
    assert full["candidate_bpb"] != no_disagreement["candidate_bpb"]


def test_empty_mask_is_identity():
    raw, z, _ = _fixture()
    mask = np.zeros((len(raw), 8), dtype=bool)
    built = build_expert_predictions(raw, z, mask, widths=(4, 2, 1))
    out = _run(built)
    assert out["candidate_bpb"] == out["incumbent_bpb"]
    assert out["delta_bpb"] == 0.0
    assert sum(out["state_counts"].values()) == 0


def test_scoring_is_uncapped_and_update_clip_is_reported():
    built = _built()
    out = _run(built, loss_clip=1.0)
    assert out["loss_clip"] == 1.0
    assert out["scoring"] == "all_bits_uncapped; masked_events_update_only"
