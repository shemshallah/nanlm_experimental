from __future__ import annotations

import numpy as np

from binarylm.online_context_conditioned_arbitration import arbitrate_context_conditioned
from binarylm.online_residual_expert_arbitration import build_expert_predictions
from binarylm.online_global_anchored_conditional import arbitrate_global_anchored_conditional


def _built(masked=True):
    raw = np.tile(np.array([10, 20, 10, 30, 20, 10, 40, 20], dtype=np.uint8), 12)
    z = np.zeros((len(raw), 8), dtype=np.float64)
    z[:, 0] = np.linspace(-1.5, 1.5, len(raw))
    z[:, 3] = -0.7
    mask = np.ones((len(raw), 8), dtype=bool)
    if not masked:
        mask[:] = False
    return build_expert_predictions(raw, z, mask, widths=(4, 2, 1),
                                    strength=0.2, count_scale=64.0,
                                    max_correction=0.15)


def test_disabled_conditional_is_global_hedge_equivalent():
    b = _built()
    prior = [0.04, 0.005, 0.95, 0.005]
    old = arbitrate_context_conditioned(
        b, eta_global=4.0, eta_local=0.0, incumbent_floor=0.01,
        local_enabled=False, initial_weights=prior, record_trajectory=False)
    new = arbitrate_global_anchored_conditional(
        b, eta_global=4.0, eta_conditional=0.0, incumbent_floor=0.01,
        conditional_enabled=False, initial_weights=prior)
    assert abs(old["candidate_bpb"] - new["candidate_bpb"]) < 1e-12


def test_zero_conditional_rate_is_global_only():
    b = _built()
    out = arbitrate_global_anchored_conditional(
        b, eta_global=16.0, eta_conditional=0.0, incumbent_floor=0.01,
        initial_weights=[0.04, 0.005, 0.95, 0.005])
    assert out["mean_correction_l1"] <= 1e-12
    reference = arbitrate_context_conditioned(
        b, eta_global=16.0, eta_local=0.0, incumbent_floor=0.01,
        local_enabled=False, initial_weights=[0.04, 0.005, 0.95, 0.005],
        record_trajectory=False)
    assert abs(out["candidate_bpb"] - reference["candidate_bpb"]) < 1e-12


def test_conditional_correction_respects_trust_region():
    b = _built()
    out = arbitrate_global_anchored_conditional(
        b, eta_global=16.0, eta_conditional=64.0, incumbent_floor=0.01,
        shrinkage=0.0, max_l1=0.025, max_logit=3.0,
        initial_weights=[0.04, 0.005, 0.95, 0.005],
        record_trajectory=True, trajectory_stride=1)
    assert out["mean_correction_l1"] <= 0.025 + 1e-9
    assert all(x["correction_l1"] <= 0.025 + 1e-8 for x in out["weight_trajectory"])


def test_empty_mask_is_identity():
    b = _built(masked=False)
    out = arbitrate_global_anchored_conditional(
        b, eta_global=16.0, eta_conditional=8.0, incumbent_floor=0.01,
        initial_weights=[0.04, 0.005, 0.95, 0.005])
    assert out["candidate_bpb"] == out["incumbent_bpb"]
    assert out["mean_correction_l1"] <= 1e-12


def test_continuous_context_mass_is_normalized():
    b = _built()
    out = arbitrate_global_anchored_conditional(
        b, eta_global=4.0, eta_conditional=2.0, incumbent_floor=0.01,
        initial_weights=[0.04, 0.005, 0.95, 0.005])
    assert abs(sum(out["state_kernel_mass"]) - b["masked_events"]) < 1e-7
    assert np.isfinite(out["candidate_bpb"])
