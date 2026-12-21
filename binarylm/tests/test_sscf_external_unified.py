from pathlib import Path

import numpy as np
import torch

from binarylm.sscf_external_unified import (
    DEFAULT_EXTERNAL_HYBRID_CONFIG,
    SSCFUnifiedExternalByteSystem,
    _normalize_state_dict_keys,
    external_hybrid_config_from_report,
    make_unified_external_checkpoint,
    validate_external_hybrid_config,
)
from binarylm.sscf_unified import bayes_tier_router
from binarylm.sscf_retrieval_unified import probs_to_bit_logits


def _selected_report():
    return {
        "selected_on_train_calib": {
            "can_temp": 0.6, "nt_temp": 1.1, "bytelm_temp": 1.2,
            "can_weight": 0.25, "nt_weight": 0.9,
            "experts": ["st", "wb", "wb", "wb", "byb"],
            "router_alpha": 1.75, "router_gamma": 0.95,
            "router_priors": [16.0, 0.0, 0.0, 0.0, 0.0],
        }
    }


def test_external_config_from_report_maps_selected_values():
    cfg = external_hybrid_config_from_report(_selected_report())
    assert cfg["canonical"]["bit_temperature"] == 0.6
    assert cfg["canonical"]["fusion_weight"] == 0.25
    nt = [e for e in cfg["experts"] if e["id"] == "notokenlm"][0]
    by = [e for e in cfg["experts"] if e["id"] == "bytelm"][0]
    assert nt["bit_temperature"] == 1.1 and nt["fusion_weight"] == 0.9
    assert by["bit_temperature"] == 1.2
    assert cfg["router"]["experts"] == ["static_warm", "fusion", "fusion", "fusion", "bytelm"]
    assert cfg["router"]["priors"] == [16.0, 0.0, 0.0, 0.0, 0.0]


def test_external_config_validation_rejects_bad_entries():
    bad = {"experts": [{"id": "x", "kind": "unknown"}], "router": {"experts": ["static_warm"], "alpha": 1.0}}
    try:
        validate_external_hybrid_config(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_make_unified_external_checkpoint_format(tmp_path):
    source = Path(__file__).resolve().parents[1] / "sscf_unified.pt"
    out = tmp_path / "unified_external.pt"
    cfg = external_hybrid_config_from_report(_selected_report())
    ck = make_unified_external_checkpoint(
        source, out, cfg,
        metrics={"calib_mean_bpb": 1.1093716, "panel_bpb": {"wiki_valid_clean": 0.99571666}},
        meta={"note": "unit-test"},
    )
    assert ck["format"] == SSCFUnifiedExternalByteSystem.FORMAT
    assert ck["config"]["external_hybrid"] == cfg
    assert "wiki_shared" in ck["weights"] and "m3_warm_w" in ck["weights"]
    loaded = torch.load(out, map_location="cpu", weights_only=False)
    assert loaded["format"] == "sscf-unified-external-byte-v1"
    assert loaded["meta"]["metrics"]["calib_mean_bpb"] == 1.1093716
    assert loaded["meta"]["parameter_accounting"]["combined"] == 570_822_276
    assert loaded["meta"]["external_hybrid"]["router"]["alpha"] == 1.75


def test_normalize_state_dict_keys_strips_compile_prefixes():
    sd = {"_orig_mod.module.layer.weight": torch.zeros(1), "module.bias": torch.ones(1)}
    out = _normalize_state_dict_keys(sd)
    assert set(out) == {"layer.weight", "bias"}


def test_compute_bits_and_pred_matches_reference_math():
    rng = np.random.default_rng(7)
    T = 6
    seg = np.concatenate([[0], rng.integers(0, 256, T - 1)]).astype(np.uint8)
    can_logits = rng.normal(0, 2.0, size=(T - 1, 256)).astype(np.float32)
    nt_logits = rng.normal(0, 2.0, size=(T - 1, 256)).astype(np.float32)
    by_logits = rng.normal(0, 2.0, size=(T - 1, 256)).astype(np.float32)
    X = rng.normal(size=(T * 8, 132)).astype(np.float32)
    rawn = rng.normal(size=(T * 8, 50)).astype(np.float32)
    zbase = rng.normal(size=(T * 8,)).astype(np.float32)
    y = rng.integers(0, 2, size=T * 8).astype(np.float32)
    W = rng.normal(size=182).astype(np.float32)

    cfg = external_hybrid_config_from_report(_selected_report())
    sysm = object.__new__(SSCFUnifiedExternalByteSystem)
    sysm.external_config = cfg
    sysm.m3_warm_w = W
    sysm.feature_spec = {"feature_dim": 182}
    pred, extras = sysm.compute_bits_and_pred(
        seg, X, y, zbase, rawn=rawn, canonical_logits=can_logits,
        external_logits={"notokenlm": nt_logits, "bytelm": by_logits})

    canb = probs_to_bit_logits(torch.softmax(0.6 * torch.from_numpy(can_logits), -1), seg)
    ntb = probs_to_bit_logits(torch.softmax(1.1 * torch.from_numpy(nt_logits), -1), seg)
    byb = probs_to_bit_logits(torch.softmax(1.2 * torch.from_numpy(by_logits), -1), seg)
    wb = (0.25 * canb + 0.9 * ntb).astype(np.float32)
    st = (zbase + np.concatenate([X, rawn], 1) @ W).astype(np.float32)
    z = np.ascontiguousarray(np.stack([st, wb, wb, wb, byb], 0), dtype=np.float32)
    expected = bayes_tier_router(
        z, y, alpha=1.75, gamma=0.95,
        priors=np.asarray([16.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert np.allclose(pred, expected, atol=1e-6, rtol=1e-6)
    assert np.allclose(extras["fusion"], wb, atol=1e-6)
    assert set(extras["external_bits"]) == {"notokenlm", "bytelm"}
    assert np.allclose(extras["external_bits"]["bytelm"], byb, atol=1e-6)
