"""Unit tests for the single-weight bit-first unified symbiotic architecture.

Covers canonical-free bit core, fresh transformer-free NoTokenLM and ByTeLM
feeders, causal residual fusion with word/char retrieval features,
orthogonality regularization, strict causality, and one-checkpoint schema.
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
                     mlp_hidden=64, conv_kernel=3, head_hid=32, chunk=8,
                     hash_buckets=128, hash_dim=8, hash_offsets=(0, 1, 2)),
    notokenlm_config=dict(d_model=16, n_layers=1, n_heads=2, head_dim=8,
                          mlp_hidden=32, conv_kernel=3, patch_sizes=(2, 4),
                          chunk=4, hash_buckets=256, hash_dim=8,
                          hash_offsets=(0, 1, 2)),
    bytelm_config=dict(d_model=16, n_layers=1, n_heads=2, head_dim=8,
                       mlp_hidden=32, conv_kernel=3, dilations=(1, 2),
                       patch_size=2, chunk=4, hash_buckets=256, hash_dim=8,
                       hash_offsets=(0, 1, 2)),
    fusion_hid=16,
    n_retrieval_channels=3,
    fusion_hash_buckets=128,
    fusion_hash_dim=8,
    fusion_hash_offsets=(0, 1, 2),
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


def test_all_fresh_components_present():
    m = _tiny_model()
    for name in ("bit_core", "notokenlm", "bytelm", "fusion"):
        assert hasattr(m, name)
    bd = param_breakdown(m)
    for name in ("bit_core", "notokenlm", "bytelm", "fusion"):
        assert bd[name] > 0
    assert bd["total"] == param_count(m)
    assert type(m.notokenlm).__name__ == "FreshNoTokenLM"
    assert type(m.bytelm).__name__ == "FreshByTeLM"
    assert m.notokenlm.config["architecture"].startswith("fresh_notokenlm")
    assert m.bytelm.config["architecture"].startswith("fresh_bytelm")
    assert m.config["architecture"].startswith("bitfirst_unified_gla_v5")
    assert m.bit_core.hash_mem.table.weight.shape == (128, 8)
    assert m.notokenlm.hash_mem.table.weight.shape == (256, 8)
    assert m.bytelm.hash_mem.table.weight.shape == (256, 8)
    assert m.fusion.hash_mem.table.weight.shape == (128, 8)
    # Orthogonal projection init: rows/cols of core_proj should be orthogonal.
    W = m.fusion.core_proj.weight.detach().float()
    g = W @ W.T if W.shape[0] <= W.shape[1] else W.T @ W
    eye = torch.eye(g.shape[0])
    assert float((g - eye).abs().max()) < 1e-4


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
    # Retrieval mask=0 must make retrieval logits irrelevant.
    B, T = inp.shape[:2]
    r = torch.randn(B, T, 3, 8)
    mask = torch.zeros(B, T)
    with torch.no_grad():
        a = m.forward_bits(inp, tgt, retr_logits=r, retr_mask=mask)
        b = m.forward_bits(inp, tgt, retr_logits=-r, retr_mask=mask)
    assert float((a - b).abs().max()) == 0.0


def test_orthogonality_and_symbiotic_gradients():
    torch.manual_seed(9)
    m = _tiny_model().train()
    seg = torch.randint(0, 256, (2, 17))
    bits = bytes_to_bits_torch(seg)
    inp, tgt = bits[:, :-1], bits[:, 1:]
    r = torch.randn(2, inp.shape[1], 3, 8)
    mask = torch.ones(2, inp.shape[1])
    sparse_names = [n for n, _ in m.named_parameters() if "hash_mem.table.weight" in n]
    sparse_ps = [dict(m.named_parameters())[n] for n in sparse_names]
    dense_ps = [p for n, p in m.named_parameters() if n not in sparse_names]
    opt_d = torch.optim.SGD(dense_ps, lr=0.01)
    opt_s = torch.optim.SparseAdam(sparse_ps, lr=0.01)

    def grad_nz(p):
        g = p.grad
        if g is None:
            return 0.0
        if g.is_sparse:
            g = g.coalesce().values()
        return float(g.abs().sum())

    for step in range(2):
        opt_d.zero_grad(set_to_none=True)
        opt_s.zero_grad(set_to_none=True)
        logits, aux = m.forward_components(inp, tgt, retr_logits=r,
                                           retr_mask=mask, return_aux=True)
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits, tgt)
                + 0.02 * aux["ortho_loss"])
        assert torch.isfinite(aux["ortho_loss"]) and float(aux["ortho_loss"]) >= 0.0
        loss.backward()
        for name in ("bit_core", "notokenlm", "bytelm", "fusion"):
            mod = getattr(m, name)
            nz = sum(1 for p in mod.parameters() if grad_nz(p) > 0.0)
            if step == 0 and name in ("notokenlm", "bytelm"):
                # hash-table grads activate once the ReZero hash gate moves.
                continue
            assert nz > 0, f"no gradient reached {name} at step {step}"
        if step == 1:
            for sp in sparse_ps:
                assert grad_nz(sp) > 0.0, "no gradient reached a sparse hash table"
        opt_d.step()
        opt_s.step()


def test_single_checkpoint_schema_has_no_canonical_or_external(tmp_path):
    torch.manual_seed(1)
    m = new_bitfirst_model_from_noise(TINY_CFG)
    path = tmp_path / "bitfirst.pt"
    save_unified_checkpoint(path, m, {"single_weight_set": True})
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["format"] == CHECKPOINT_FORMAT
    assert "base_state_dict" not in payload["weights"]
    assert "wiki_shared" not in payload["weights"]
    assert "external_state_dicts" not in payload["weights"]
    assert "canonical" not in payload["config"]
    assert "notokenlm_config" in payload["config"]
    assert "bytelm_config" in payload["config"]
    for pref in ("bit_core.", "notokenlm.", "bytelm.", "fusion."):
        assert any(k.startswith(pref) for k in payload["weights"])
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
    # With matching retrieval tensor shape, deterministic eval still works.
    retr = torch.zeros(4, 16, 3, 8)
    bpb3, segs3 = evaluate_train_calib_bpb(m, calib, device="cpu", retr_logits=retr)
    bpb4, segs4 = evaluate_train_calib_bpb(m, calib, device="cpu", retr_logits=retr)
    assert abs(bpb3 - bpb4) < 1e-7 and segs3 == segs4
    mask0 = torch.zeros(1, 63)
    bpb5, segs5 = evaluate_train_calib_bpb(m, calib, device="cpu", retr_logits=retr,
                                           retr_mask=mask0)
    assert abs(bpb5 - bpb1) < 1e-6 and segs5 == segs1


def test_expanded_retrieval_migration_mask_and_causal_bayes(tmp_path):
    from binarylm.bitfirst_unified import causal_bayesian_probability_mix
    torch.manual_seed(5)
    m = _tiny_model().eval()
    p = tmp_path / "legacy.pt"
    save_unified_checkpoint(p, m, {"single_weight_set": True})
    # Expanding 3->5 channels pads fusion weights with zeros; zero extra
    # channel logits reproduce the legacy model exactly.
    m5, _ = load_unified_checkpoint(
        p, device="cpu", retrieval_channels_override=5)
    m5.eval()
    seg = torch.randint(0, 256, (1, 12))
    bits = bytes_to_bits_torch(seg)
    inp, tgt = bits[:, :-1], bits[:, 1:]
    r3 = torch.randn(1, inp.shape[1], 3, 8)
    with torch.no_grad():
        a = m.forward_bits(inp, tgt, retr_logits=r3,
                           retr_mask=torch.ones(1, inp.shape[1]))
        ext = torch.zeros(1, inp.shape[1], 2, 8)
        r5 = torch.cat([r3, ext], dim=2)
        b = m5.forward_bits(inp, tgt, retr_logits=r5,
                            retr_mask=torch.ones(1, inp.shape[1]))
    assert float((a - b).abs().max()) < 1e-5
    # Masked channel logits are ignored by the persistent in-model mask.
    with torch.no_grad():
        m5.fusion.retrieval_mask.copy_(torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0]))
        d = m5.forward_bits(inp, tgt, retr_logits=r5,
                            retr_mask=torch.ones(1, inp.shape[1]))
    r5b = r5.clone()
    r5b[:, :, 1, :] = 50.0
    r5b[:, :, 3:, :] = -50.0
    with torch.no_grad():
        c = m5.forward_bits(inp, tgt, retr_logits=r5b,
                            retr_mask=torch.ones(1, inp.shape[1]))
    assert float((d - c).abs().max()) == 0.0
    # Online Bayesian probability mixture is strictly causal.
    z = torch.randn(2, 4, 6, 8)
    y = torch.zeros(2, 6, 8)
    pr = torch.tensor([3.0, 0.0, 0.0, 0.0])
    o = causal_bayesian_probability_mix(z, y, pr, 0.25, 0.999, chunk=4)
    y2 = y.clone()
    y2[:, 4:, :] = 1.0
    o2 = causal_bayesian_probability_mix(z, y2, pr, 0.25, 0.999, chunk=4)
    assert float((o[:, :4] - o2[:, :4]).abs().max()) == 0.0
    assert torch.isfinite(o).all()


def test_online_context_mixing_frontend_is_causal(tmp_path):
    from binarylm.bitfirst_unified import (
        online_residual_mix,
        scan_corpus_local_mix,
        scan_online_mixer,
    )
    rng = np.random.default_rng(11)
    # Synthetic train-only corpus file for the count-level mixer.
    corpus = rng.integers(97, 106, size=2048, dtype=np.uint8)
    corp_path = tmp_path / "corpus.raw"
    corp_path.write_bytes(corpus.tobytes())
    rows = rng.integers(97, 106, size=(2, 48), dtype=np.uint8)
    base = rng.normal(0.0, 1.0, size=(2, 48, 4, 8)).astype(np.float32)
    configs = [
        dict(buckets=5, bucket_kind=1, lr=0.04),
        dict(raw_expert=4 + 10),
    ]
    mask = [1, 1, 0, 1]
    bits, meta = scan_online_mixer(
        rows, base, configs, base_mask=mask, uniform_base_init=True)
    assert bits.shape == (2, 2, 48, 8) and meta.shape == (2, 48)
    assert np.isfinite(bits).all()
    # Changing future bytes/base logits must not change earlier predictions.
    rows2 = rows.copy()
    rows2[:, 24:] = rng.integers(97, 106, size=(2, 24), dtype=np.uint8)
    base2 = base.copy()
    base2[:, 24:] = rng.normal(0.0, 1.0, size=(2, 24, 4, 8)).astype(np.float32)
    bits2, _ = scan_online_mixer(
        rows2, base2, configs, base_mask=mask, uniform_base_init=True)
    assert np.array_equal(bits[:, :, :24], bits2[:, :, :24])
    # Count-level corpus/local mixer is causal and finite.
    lm, lm_meta = scan_corpus_local_mix(
        str(corp_path), rows, orders=(1, 2, 4),
        alphas=(-4.0, -8.0), wlocals=(0.0, 2.0),
        exclude_span=(128, 160), holdout_bytes=64)
    assert lm.shape == (2, 2, 48, 8) and np.isfinite(lm).all()
    lm2, _ = scan_corpus_local_mix(
        str(corp_path), rows2, orders=(1, 2, 4),
        alphas=(-4.0, -8.0), wlocals=(0.0, 2.0),
        exclude_span=(128, 160), holdout_bytes=64)
    assert np.array_equal(lm[:, :, :24], lm2[:, :, :24])
    # Top-level prequential residual mixer: first prediction == base clamp,
    # and future target bits cannot change earlier outputs.
    t = 16
    bl = rng.normal(0.0, 2.0, size=(1, t, 8)).astype(np.float32)
    core = rng.normal(0.0, 2.0, size=(1, t, 8)).astype(np.float32)
    retr = rng.normal(0.0, 2.0, size=(1, t, 4, 8)).astype(np.float32)
    y = (rng.random((1, t, 8)) > 0.5).astype(np.float32)
    out = online_residual_mix(bl, core, retr, y, retr_mask=mask,
                              lr=0.02, buckets=5, initial_prev_byte=65)
    assert out.shape == (1, t, 8) and np.isfinite(out).all()
    assert float(np.abs(out[:, 0] - np.clip(bl[:, 0], -20, 20)).max()) < 1e-5
    y2 = y.copy()
    y2[:, 6:] = 1.0 - y2[:, 6:]
    out2 = online_residual_mix(bl, core, retr, y2, retr_mask=mask,
                               lr=0.02, buckets=5, initial_prev_byte=65)
    assert np.array_equal(out[:, :6], out2[:, :6])


def test_temporal_fusion_zero_init_and_causal():
    torch.manual_seed(7)
    base = BitFirstUnifiedLM(**TINY_CFG).eval()
    torch.manual_seed(7)
    cfg_t = dict(TINY_CFG)
    cfg_t.update(fusion_temporal_dim=16, fusion_temporal_layers=2,
                 fusion_temporal_dilations=(1, 2, 4))
    temp = BitFirstUnifiedLM(**cfg_t).eval()
    temp.load_state_dict(base.state_dict(), strict=False)
    B, T = 2, 16
    inp = torch.randn(B, T, 8)
    tgt = (torch.rand(B, T, 8) > 0.5).float()
    retr = torch.randn(B, T, TINY_CFG["n_retrieval_channels"], 8)
    mask = torch.ones(B, T)
    with torch.no_grad():
        ob = base.forward_bits(inp, tgt, retr_logits=retr, retr_mask=mask)
        ot = temp.forward_bits(inp, tgt, retr_logits=retr, retr_mask=mask)
    assert float((ob - ot).abs().max()) < 1e-5
    # Future target bits/retrieval logits cannot affect earlier byte outputs.
    tgt2 = tgt.clone()
    tgt2[:, 8:] = 1.0 - tgt2[:, 8:]
    retr2 = retr.clone()
    retr2[:, 8:] = retr2[:, 8:] + 1.0
    with torch.no_grad():
        ot2 = temp.forward_bits(inp, tgt2, retr_logits=retr2, retr_mask=mask)
    assert float((ot[:, :8] - ot2[:, :8]).abs().max()) == 0.0
    # Output at bit b is independent of target bit b and later bits.
    tgt3 = tgt.clone()
    tgt3[:, :, 3] = 1.0 - tgt3[:, :, 3]
    with torch.no_grad():
        ot3 = temp.forward_bits(inp, tgt3, retr_logits=retr, retr_mask=mask)
    assert float((ot[..., 3] - ot3[..., 3]).abs().max()) == 0.0
    # Long-range temporal stage is zero-impact at initialization.
    cfg_long = dict(cfg_t)
    cfg_long.update(fusion_temporal_long_dilations=(8, 16),
                    fusion_temporal_long_layers=1)
    longm = BitFirstUnifiedLM(**cfg_long).eval()
    longm.load_state_dict(temp.state_dict(), strict=False)
    with torch.no_grad():
        ol = longm.forward_bits(inp, tgt, retr_logits=retr, retr_mask=mask)
    assert float((ol - ot).abs().max()) == 0.0
    # Parallel wider temporal branch is also zero-impact at initialization.
    cfg_wide = dict(cfg_t)
    cfg_wide.update(fusion_temporal_wide_dim=24,
                    fusion_temporal_wide_layers=1,
                    fusion_temporal_wide_dilations=(1, 2),
                    fusion_temporal_wide_long_dilations=(4, 8),
                    fusion_temporal_wide_long_layers=1)
    widem = BitFirstUnifiedLM(**cfg_wide).eval()
    widem.load_state_dict(temp.state_dict(), strict=False)
    with torch.no_grad():
        ow = widem.forward_bits(inp, tgt, retr_logits=retr, retr_mask=mask)
    assert float((ow - ot).abs().max()) == 0.0
    # Long-context ultra temporal memory branch is zero-impact at initialization.
    cfg_ultra = dict(cfg_t)
    cfg_ultra.update(fusion_temporal_ultra_dim=24,
                     fusion_temporal_ultra_layers=1,
                     fusion_temporal_ultra_dilations=(1, 4, 8),
                     fusion_temporal_ultra_windows=(4, 8))
    ultram = BitFirstUnifiedLM(**cfg_ultra).eval()
    ultram.load_state_dict(temp.state_dict(), strict=False)
    with torch.no_grad():
        ou = ultram.forward_bits(inp, tgt, retr_logits=retr, retr_mask=mask)
    assert float((ou - ot).abs().max()) == 0.0
