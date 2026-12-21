import json
from pathlib import Path

import numpy as np
import torch

from binarylm.sscf_external_unified import (
    DEFAULT_EXTERNAL_HYBRID_CONFIG,
    LEGACY_EXTERNAL_HYBRID_CONFIG,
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


def test_default_config_is_latest_promoted_architecture():
    cfg = validate_external_hybrid_config(json.loads(json.dumps(DEFAULT_EXTERNAL_HYBRID_CONFIG)))
    assert cfg["version"] == 3
    experts = {e["id"]: e for e in cfg["experts"]}
    assert set(experts) == {"notokenlm_ft18", "notokenlm_ft16", "bytelm48"}
    assert experts["notokenlm_ft18"]["theta"] == 1.8
    assert experts["notokenlm_ft16"]["theta"] == 1.6
    assert experts["notokenlm_ft18"]["weights_file"] == "notokenlm_wiki_ft_best.pt"
    assert experts["notokenlm_ft18"]["weights_sha256"] == (
        "d08b7fab78a8f5d1b8a4f5534d01acffad3a65cafad6a8d6a225dbeb634c589f")
    assert experts["bytelm48"]["local_window"] == 48
    assert [f["name"] for f in cfg["fusion_experts"]] == ["wb_ft18", "wb_ft16"]
    assert cfg["fusion_experts"][0]["canonical_weight"] == 0.05
    assert cfg["fusion_experts"][0]["external_weights"] == {"notokenlm_ft18": 1.15}
    assert cfg["router"]["experts"] == [
        "static_warm", "wb_ft18", "wb_ft18", "wb_ft18",
        "bytelm48", "wb_ft16", "wb_ft16"]
    assert cfg["router"]["alpha"] == 1.75 and cfg["router"]["gamma"] == 0.95
    assert cfg["router"]["priors"] == [32.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    sysm = object.__new__(SSCFUnifiedExternalByteSystem)
    sysm.external_config = cfg
    sysm._external_models = {}
    sysm._loaded_models = {}
    assert sysm.external_param_count() == 520_149_196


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


def _multiview_config():
    cfg = json.loads(json.dumps(LEGACY_EXTERNAL_HYBRID_CONFIG))
    cfg["experts"] = [
        {"id": "nt_hi", "kind": "notokenlm", "model_id": "VeroLM/NoTokenLM-Gen-5.5",
         "params": 168_862_668, "bit_temperature": 1.05, "theta": 1.6},
        {"id": "nt_lo", "kind": "notokenlm", "model_id": "VeroLM/NoTokenLM-Gen-5.5",
         "params": 168_862_668, "bit_temperature": 1.05, "theta": 1.2},
        {"id": "by48", "kind": "bytelm_local64",
         "checkpoint_sha256": LEGACY_EXTERNAL_HYBRID_CONFIG["experts"][1]["checkpoint_sha256"],
         "params": 351_286_528, "bit_temperature": 1.25, "local_window": 48,
         "model_config": dict(LEGACY_EXTERNAL_HYBRID_CONFIG["experts"][1]["model_config"])},
    ]
    cfg["fusion_experts"] = [
        {"name": "wb16", "canonical_weight": 0.25, "external_weights": {"nt_hi": 0.9}},
        {"name": "wb12", "canonical_weight": 0.25, "external_weights": {"nt_lo": 0.9}},
    ]
    cfg.pop("fusion_expert", None)
    cfg["router"] = {"type": "bayes_tier_router",
                     "experts": ["static_warm", "wb16", "wb16", "wb16", "by48", "wb12", "wb12"],
                     "alpha": 2.25, "gamma": 0.95,
                     "priors": [24.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
    return validate_external_hybrid_config(cfg)


def test_multiview_config_deduplicates_shared_external_params():
    cfg = _multiview_config()
    # Simulate an object without loading weights to check deduplicated accounting.
    sysm = object.__new__(SSCFUnifiedExternalByteSystem)
    sysm.external_config = cfg
    sysm._external_models = {}
    sysm._loaded_models = {}
    assert sysm.external_param_count() == 520_149_196


def test_multiview_fusion_and_router_math():
    rng = np.random.default_rng(11)
    T = 5
    seg = np.concatenate([[0], rng.integers(0, 256, T - 1)]).astype(np.uint8)
    can_logits = rng.normal(0, 2.0, size=(T - 1, 256)).astype(np.float32)
    nt_hi = rng.normal(0, 2.0, size=(T - 1, 256)).astype(np.float32)
    nt_lo = rng.normal(0, 2.0, size=(T - 1, 256)).astype(np.float32)
    by48 = rng.normal(0, 2.0, size=(T - 1, 256)).astype(np.float32)
    X = rng.normal(size=(T * 8, 132)).astype(np.float32)
    rawn = rng.normal(size=(T * 8, 50)).astype(np.float32)
    zbase = rng.normal(size=(T * 8,)).astype(np.float32)
    y = rng.integers(0, 2, size=T * 8).astype(np.float32)
    W = rng.normal(size=182).astype(np.float32)

    sysm = object.__new__(SSCFUnifiedExternalByteSystem)
    sysm.external_config = _multiview_config()
    sysm.m3_warm_w = W
    sysm.feature_spec = {"feature_dim": 182}
    pred, extras = sysm.compute_bits_and_pred(
        seg, X, y, zbase, rawn=rawn, canonical_logits=can_logits,
        external_logits={"nt_hi": nt_hi, "nt_lo": nt_lo, "by48": by48})
    canb = probs_to_bit_logits(torch.softmax(0.6 * torch.from_numpy(can_logits), -1), seg)
    hi = probs_to_bit_logits(torch.softmax(1.05 * torch.from_numpy(nt_hi), -1), seg)
    lo = probs_to_bit_logits(torch.softmax(1.05 * torch.from_numpy(nt_lo), -1), seg)
    by = probs_to_bit_logits(torch.softmax(1.25 * torch.from_numpy(by48), -1), seg)
    wb16 = (0.25 * canb + 0.9 * hi).astype(np.float32)
    wb12 = (0.25 * canb + 0.9 * lo).astype(np.float32)
    st = (zbase + np.concatenate([X, rawn], 1) @ W).astype(np.float32)
    z = np.ascontiguousarray(np.stack([st, wb16, wb16, wb16, by, wb12, wb12], 0), dtype=np.float32)
    expected = bayes_tier_router(
        z, y, alpha=2.25, gamma=0.95,
        priors=np.asarray([24.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert np.allclose(pred, expected, atol=1e-6, rtol=1e-6)
    assert set(extras["fusion_experts"]) == {"wb16", "wb12"}
    assert np.allclose(extras["fusion_experts"]["wb12"], wb12, atol=1e-6)


def test_multiview_checkpoint_preserves_combined_param_count(tmp_path):
    source = Path(__file__).resolve().parents[1] / "sscf_unified.pt"
    out = tmp_path / "multiview.pt"
    cfg = _multiview_config()
    ck = make_unified_external_checkpoint(source, out, cfg)
    assert ck["meta"]["parameter_accounting"]["combined"] == 570_822_276
    assert len(ck["config"]["external_hybrid"]["fusion_experts"]) == 2


def test_apply_external_view_overrides_notokenlm_and_bytelm():
    from types import SimpleNamespace
    sysm = object.__new__(SSCFUnifiedExternalByteSystem)
    nt = SimpleNamespace(
        config=SimpleNamespace(theta=2.4163, patch_max_len=16, loc_window=32),
        enc=[SimpleNamespace(window=32)], dec=[SimpleNamespace(window=32)],
    )
    sysm._apply_external_view(nt, {"kind": "notokenlm", "theta": 1.6,
                                   "patch_max_len": 12, "loc_window": 24})
    assert nt.config.theta == 1.6 and nt.config.patch_max_len == 12
    assert nt.config.loc_window == 24
    assert nt.enc[0].window == 24 and nt.dec[0].window == 24
    blk = SimpleNamespace(attn=SimpleNamespace(window=64))
    by = SimpleNamespace(byte_decoder=SimpleNamespace(window=64, blocks=[blk]))
    sysm._apply_external_view(by, {"kind": "bytelm_local64", "local_window": 48})
    assert by.byte_decoder.window == 48 and blk.attn.window == 48


def test_resolve_weights_file_relative_to_checkpoint_and_sha(tmp_path):
    import hashlib
    sysm = object.__new__(SSCFUnifiedExternalByteSystem)
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"x")
    w = tmp_path / "ft.pt"
    w.write_bytes(b"weights")
    sysm._checkpoint_file = ckpt
    sysm.external_weights_dir = None
    sysm.external_cache_dir = tmp_path / "cache"
    sha = hashlib.sha256(b"weights").hexdigest()
    p = sysm._resolve_weights_file({"weights_file": "ft.pt", "weights_sha256": sha})
    assert p == w
    try:
        sysm._resolve_weights_file({"weights_file": "ft.pt", "weights_sha256": "0" * 64})
    except ValueError:
        pass
    else:
        raise AssertionError("expected SHA256 mismatch")
