import json
from pathlib import Path

import numpy as np
import torch

from binarylm.sscf_external_unified import (
    DEFAULT_EXTERNAL_HYBRID_CONFIG,
    LEGACY_EXTERNAL_HYBRID_CONFIG,
    V3_EXTERNAL_HYBRID_CONFIG,
    SSCFUnifiedExternalByteSystem,
    _apply_bytelm_weight_overlay,
    _external_model_key_from_exp,
    _external_plan,
    _normalize_state_dict_keys,
    external_backbone_specs,
    external_hybrid_config_from_report,
    external_view_specs,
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
    assert cfg["version"] == 5
    # Unified single-checkpoint symbiotic schema: two embedded backbones with nested views.
    assert [b["id"] for b in cfg["backbones"]] == ["notokenlm", "bytelm"]
    assert len(external_backbone_specs(cfg)) == 2
    plan = _external_plan(cfg)
    assert [len(views) for _bid, _bspec, views in plan] == [6, 1]
    nt_backbone = [b for b in cfg["backbones"] if b["id"] == "notokenlm"][0]
    assert nt_backbone["model_config"]["d"] == 768
    assert nt_backbone["model_config"]["pattern"] == ["R", "A", "R", "R"]
    assert nt_backbone["model_config"]["hash_rows"] == [103424] * 6
    views = {v["id"]: v for v in external_view_specs(cfg)}
    assert set(views) == {
        "notokenlm_ft18", "notokenlm_ft16", "notokenlm_ft14", "notokenlm_ft24",
        "notokenlm_ft10", "notokenlm_ft20", "bytelm56"}
    assert views["notokenlm_ft18"]["theta"] == 1.8
    assert views["notokenlm_ft16"]["theta"] == 1.6
    assert views["notokenlm_ft14"]["theta"] == 1.4
    assert views["notokenlm_ft24"]["theta"] == 2.4163
    assert views["notokenlm_ft10"]["theta"] == 1.0
    assert views["notokenlm_ft20"]["theta"] == 2.0
    assert views["notokenlm_ft18"]["weights_file"] == "notokenlm_wiki_full_ft_best.pt"
    assert views["notokenlm_ft18"]["weights_sha256"] == (
        "9fa1f46c67ec6f3f01ad2cc340fc2986b8dda776528c655425d3dfe639676aee")
    assert views["notokenlm_ft18"]["bit_temperature"] == 0.9
    assert views["bytelm56"]["local_window"] == 56
    assert views["bytelm56"]["bit_temperature"] == 1.2
    assert views["bytelm56"]["weights_scope"] == "full"
    assert views["bytelm56"]["weights_file"] == "bytelm_full_ft_best_fp16.pt"
    assert views["bytelm56"]["weights_sha256"] == (
        "d440cc28837383fbe7c09522508a3afdee8e96867f738fe9996ed2cd10a4d182")
    assert cfg["canonical"]["bit_temperature"] == 0.65
    assert cfg["canonical"]["fusion_weight"] == 0.03
    assert [f["name"] for f in cfg["fusion_experts"]] == [
        "wb_ft18", "wb_ft16", "wb_ft14", "wb_ft24", "wb_ft10", "syn20"]
    assert cfg["fusion_experts"][0]["canonical_weight"] == 0.03
    assert cfg["fusion_experts"][0]["external_weights"] == {"notokenlm_ft18": 1.13}
    syn = [f for f in cfg["fusion_experts"] if f["name"] == "syn20"][0]
    assert syn["canonical_weight"] == 0.048
    assert syn["external_weights"] == {"notokenlm_ft20": 0.678, "bytelm56": 0.4}
    assert cfg["router"]["experts"] == [
        "static_warm", "wb_ft18", "bytelm56", "wb_ft16", "wb_ft14",
        "wb_ft24", "wb_ft10", "syn20", "syn20", "syn20"]
    assert cfg["router"]["alpha"] == 2.0 and cfg["router"]["gamma"] == 0.95
    assert cfg["router"]["priors"] == [8192.0] + [0.0] * 9
    sysm = object.__new__(SSCFUnifiedExternalByteSystem)
    sysm.external_config = cfg
    sysm._backbones = {}
    assert sysm.external_param_count() == 520_149_196


def test_static_fusion_experts_config_validation():
    cfg = json.loads(json.dumps(DEFAULT_EXTERNAL_HYBRID_CONFIG))
    cfg["static_fusion_experts"] = [
        {"name": "sf_a", "static_weight": 0.5, "terms": {"notokenlm_ft20": 0.5, "bytelm56": 0.25}},
        {"name": "sf_c", "static_weight": 0.25, "terms": {"syn20": 1.0}},
    ]
    cfg["router"]["experts"] = list(cfg["router"]["experts"]) + ["sf_a", "sf_c"]
    cfg["router"]["priors"] = list(cfg["router"]["priors"]) + [0.0, 0.0]
    out = validate_external_hybrid_config(cfg)
    assert [e["name"] for e in out["static_fusion_experts"]] == ["sf_a", "sf_c"]
    bad = json.loads(json.dumps(cfg))
    bad["static_fusion_experts"][0]["terms"] = {"missing_view": 1.0}
    try:
        validate_external_hybrid_config(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for missing static-fusion term")


def test_v3_config_is_preserved_for_backward_compatibility():
    cfg = validate_external_hybrid_config(json.loads(json.dumps(V3_EXTERNAL_HYBRID_CONFIG)))
    assert cfg["version"] == 3
    experts = {e["id"]: e for e in cfg["experts"]}
    assert set(experts) == {"notokenlm_ft18", "notokenlm_ft16", "bytelm48"}
    assert experts["bytelm48"]["local_window"] == 48
    assert cfg["fusion_experts"][0]["external_weights"] == {"notokenlm_ft18": 1.15}
    assert cfg["router"]["priors"] == [32.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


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
    sysm._backbones = {}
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


def test_bytelm_overlay_keys_dedupe_only_shared_fine_weights():
    base = {"kind": "bytelm_local64", "checkpoint_sha256": "base", "model_config": {}}
    w48 = dict(base, id="by48", local_window=48, weights_file="ft.pt", weights_sha256="ftsha")
    w64 = dict(base, id="by64", local_window=64, weights_file="ft.pt", weights_sha256="ftsha")
    plain = dict(base, id="plain", local_window=48)
    assert _external_model_key_from_exp(w48) == _external_model_key_from_exp(w64)
    assert _external_model_key_from_exp(w48) != _external_model_key_from_exp(plain)


def test_bytelm_decoder_and_full_weight_overlays_apply(tmp_path):
    class FakeBy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = torch.nn.Linear(2, 2)
            self.byte_decoder = torch.nn.Linear(2, 2)

    model = FakeBy()
    new_dec = {"weight": torch.full((2, 2), 3.0), "bias": torch.full((2,), 4.0)}
    dec_path = tmp_path / "dec.pt"
    torch.save({"decoder_state_dict": new_dec}, dec_path)
    scope = _apply_bytelm_weight_overlay(model, dec_path)
    assert scope == "decoder"
    assert torch.equal(model.byte_decoder.weight, new_dec["weight"])
    assert not torch.equal(model.trunk.weight, torch.full((2, 2), 3.0))

    model2 = FakeBy()
    full = {k: torch.full_like(v, 5.0) for k, v in model2.state_dict().items()}
    full_path = tmp_path / "full.pt"
    torch.save({"model_state_dict": full}, full_path)
    scope2 = _apply_bytelm_weight_overlay(model2, full_path)
    assert scope2 == "full"
    assert all(torch.equal(v, torch.full_like(v, 5.0)) for v in model2.state_dict().values())


def test_make_unified_external_checkpoint_embeds_base_and_external(tmp_path):
    source = tmp_path / "source.pt"
    torch.save({"format": "sscf-unified-v1", "config": {"name": "src"},
                "weights": {"m3_warm_w": torch.zeros(182)}, "meta": {}}, source)
    base_ckpt = tmp_path / "base.pt"
    torch.save({"weights": {"layer.weight": torch.ones(2, 2)}}, base_ckpt)
    out = tmp_path / "single.pt"
    cfg = external_hybrid_config_from_report(_selected_report())
    ck = make_unified_external_checkpoint(
        source, out, cfg, base_checkpoint=base_ckpt,
        embedded_external_state_dicts={
            "notokenlm": {"emb_in.weight": torch.zeros(257, 256)},
            "bytelm": {"patch_encoder.embed.weight": torch.zeros(3, 3)}})
    assert torch.equal(ck["weights"]["base_state_dict"]["layer.weight"], torch.ones(2, 2))
    assert ck["weights"]["external_state_dicts"]["bytelm"]["patch_encoder.embed.weight"].shape == (3, 3)
    assert ck["weights"]["external_state_dicts"]["notokenlm"]["emb_in.weight"].shape == (257, 256)
    loaded = torch.load(out, map_location="cpu", weights_only=False)
    assert "base_state_dict" in loaded["weights"]
    assert set(loaded["weights"]["external_state_dicts"]) == {"notokenlm", "bytelm"}


def test_native_bytelm_local64_smoke():
    from binarylm.bytelm_local64_native import ContinuousPool4LM
    cfg = {"d_model": 32, "n_heads": 4, "n_layers": 1, "ffn_mult": 2,
           "dropout": 0.0, "pool_factor": 4, "vocab_size": 256, "max_len": 32,
           "pos_type": "rope", "local_window": 8}
    m = ContinuousPool4LM(cfg)
    x = torch.randint(0, 256, (2, 12))
    lg = m._byte_logits(x)
    assert lg.shape == (2, 12, 256)
    sd = m.state_dict()
    m2 = ContinuousPool4LM(cfg)
    m2.load_state_dict(sd, strict=True)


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
