"""Unit tests for the single-weight bit-first unified architecture.

Covers the canonical-free bit core, the fresh transformer-free NoTokenLM
feeder, strict bit/byte causality, and the one-checkpoint schema.
"""
from __future__ import annotations

import numpy as np
import torch

from binarylm.bitfirst_unified import (
    CHECKPOINT_FORMAT,
    BitFirstUnifiedLM,
    bytes_to_bits_np,
    bytes_to_bits_torch,
    evaluate_train_calib_bpb,
    load_unified_checkpoint,
    mirror_bits,
    new_bitfirst_model_from_noise,
    param_breakdown,
    param_count,
    save_unified_checkpoint,
)

TINY_CFG = dict(
    core_config=dict(d_model=32, n_layers=2, n_heads=2, head_dim=8,
                     mlp_hidden=64, conv_kernel=3, head_hid=32, chunk=8),
    notokenlm_config=dict(d_model=16, n_layers=1, n_heads=2, head_dim=8,
                          mlp_hidden=32, conv_kernel=3, patch_sizes=(2, 4),
                          head_hid=16, chunk=4),
    fusion_hid=16,
    gate_bias=-2.0,
)


def _tiny_model():
    return BitFirstUnifiedLM(**TINY_CFG)


def test_byte_to_bits_path():
    b = np.array([0, 1, 127, 128, 255], dtype=np.uint8)
    bits = bytes_to_bits_np(b)
    assert bits.shape == (5, 8)
    assert bits.dtype == np.float32
    assert bits[1].tolist() == [0, 0, 0, 0, 0, 0, 0, 1]
    assert bits[3].tolist() == [1, 0, 0, 0, 0, 0, 0, 0]
    t = bytes_to_bits_torch(torch.from_numpy(b.astype(np.int64)))
    assert torch.equal(torch.from_numpy(bits), t)
    assert torch.equal(mirror_bits(t), torch.from_numpy(bytes_to_bits_np(
        np.array([0, 128, 254, 1, 255], dtype=np.uint8))))


def test_fresh_notokenlm_component_present():
    m = _tiny_model()
    assert hasattr(m, "bit_core") and hasattr(m, "notokenlm") and hasattr(m, "fusion")
    bd = param_breakdown(m)
    assert bd["bit_core"] > 0 and bd["notokenlm"] > 0 and bd["fusion"] > 0
    assert bd["total"] == param_count(m)
    # Fresh implementation has no vendored/external classes or HF config.
    assert type(m.notokenlm).__name__ == "FreshNoTokenLM"
    assert not hasattr(m.notokenlm, "config.json")  # no external artifact hook
    assert m.config["architecture"].startswith("bitfirst_unified_gla_v2")


def test_strict_causal_bits_and_prefix():
    torch.manual_seed(0)
    m = _tiny_model().eval()
    seg = torch.randint(0, 256, (2, 12))
    bits = bytes_to_bits_torch(seg)
    inp = bits[:, :-1].clone()
    tgt = bits[:, 1:].clone()
    with torch.no_grad():
        base = m.forward_bits(inp, tgt)
    # Changing future observed bytes must not alter earlier output logits.
    inp2 = inp.clone()
    inp2[:, 7:] = 1.0 - inp2[:, 7:]
    with torch.no_grad():
        out2 = m.forward_bits(inp2, tgt)
    assert float((base[:, :7] - out2[:, :7]).abs().max()) == 0.0
    # Changing target bit k only affects output bits > k at that position.
    tgt3 = tgt.clone()
    tgt3[:, 5, 3] = 1.0 - tgt3[:, 5, 3]
    with torch.no_grad():
        out3 = m.forward_bits(inp, tgt3)
    assert float((base[:, 5, :4] - out3[:, 5, :4]).abs().max()) == 0.0
    assert float((base[:, 5, 4:] - out3[:, 5, 4:]).abs().max()) > 0.0
    assert float((base[:, :5] - out3[:, :5]).abs().max()) == 0.0
    assert float((base[:, 6:] - out3[:, 6:]).abs().max()) == 0.0


def test_single_checkpoint_schema_has_no_canonical_or_external(tmp_path):
    torch.manual_seed(1)
    m = new_bitfirst_model_from_noise(TINY_CFG)
    assert param_count(m) > 0
    path = tmp_path / "bitfirst.pt"
    save_unified_checkpoint(path, m, {"single_weight_set": True})
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["format"] == CHECKPOINT_FORMAT
    assert "base_state_dict" not in payload["weights"]
    assert "wiki_shared" not in payload["weights"]
    assert "external_state_dicts" not in payload["weights"]
    assert "canonical" not in payload["config"]
    assert "core_config" in payload["config"]
    assert "notokenlm_config" in payload["config"]
    assert any(k.startswith("notokenlm.") for k in payload["weights"])
    meta = payload["meta"]
    assert meta["single_weight_set"] is True
    m2, meta2 = load_unified_checkpoint(path, device="cpu")
    assert meta2["single_weight_set"] is True
    for k, v in m.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k])


def test_calib_eval_deterministic_and_bit_first():
    torch.manual_seed(2)
    m = _tiny_model().eval()
    rng = np.random.default_rng(3)
    calib = rng.integers(0, 256, size=(4, 16), dtype=np.uint8)
    bpb1, segs1 = evaluate_train_calib_bpb(m, calib, device="cpu")
    bpb2, segs2 = evaluate_train_calib_bpb(m, calib, device="cpu")
    assert abs(bpb1 - bpb2) < 1e-7
    assert len(segs1) == 4 and segs1 == segs2
    assert bpb1 > 0.0
