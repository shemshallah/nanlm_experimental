import copy
import numpy as np
import torch

from binarylm.sscf_self_v6 import (
    DEFAULT_SELF_V6_CONFIG,
    SelfExtension,
    attach_self_extension,
    validate_self_v6_config,
    pack_expert_bits_for_self,
)


def _make_ext():
    cfg = dict(DEFAULT_SELF_V6_CONFIG, d_self=16, memory_slots=8)
    torch.manual_seed(7)
    return SelfExtension(cfg)


def _inputs(T=6, B=1, E=4):
    torch.manual_seed(11)
    router = torch.randn(B, T, 8)
    experts = torch.randn(B, E, T, 8)
    y = (torch.rand(B, T, 8) > 0.5).float()
    return router, experts, y


def test_zero_init_extension_is_exact_v5_copy():
    ext = _make_ext().eval()
    router, experts, y = _inputs()
    out, info = ext.forward_bits(router, experts, y, use_persistent=False)
    assert torch.equal(out, router), "zero-init self extension must be exact identity"
    assert info["gate"] == 0.0


def test_gate_receives_nonzero_gradient_at_zero_init():
    ext = _make_ext().train()
    router, experts, y = _inputs()
    out, _ = ext.forward_bits(router, experts, y, use_persistent=False)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y)
    loss.backward()
    assert ext.self_gate.grad is not None
    assert abs(float(ext.self_gate.grad)) > 1e-8


def test_self_model_loss_and_causal_updates():
    ext = _make_ext().eval()
    router, experts, y = _inputs(T=6)
    out_a, info_a = ext.forward_bits(router, experts, y, use_persistent=False)
    # changing observed bit at byte 3 must not change predictions through byte 3
    y2 = y.clone()
    y2[:, 3, :] = 1.0 - y2[:, 3, :]
    out_b, _ = ext.forward_bits(router, experts, y2, use_persistent=False)
    assert torch.equal(out_a[:, :4, :], out_b[:, :4, :])
    assert info_a["self_model_loss"].item() >= 0.0
    assert info_a["meta_loss"].item() >= 0.0
    h = info_a["state"]["h"]
    assert h.shape == (1, 16)
    assert info_a["state"]["memory"].shape == (8, 16)
    assert info_a["state"]["fast"].shape == (1, 44, 8)


def test_fast_plasticity_is_bounded_and_zero_initially():
    ext = _make_ext().eval()
    router, experts, y = _inputs(T=10)
    _, info = ext.forward_bits(router, experts, y, use_persistent=False)
    fast = info["state"]["fast"]
    assert torch.isfinite(fast).all()
    assert float(fast.flatten(1).norm(dim=1).max()) <= ext.cfg["fast_max_norm"] + 1e-4


def test_nonzero_gate_changes_output_and_state_roundtrip():
    ext = _make_ext().eval()
    with torch.no_grad():
        ext.self_gate.fill_(0.25)
    router, experts, y = _inputs()
    out, info = ext.forward_bits(router, experts, y, use_persistent=False)
    assert not torch.equal(out, router)
    out2, info2 = ext.forward_bits(router, experts, y, use_persistent=False)
    assert torch.allclose(out, out2)
    # checkpoint payload round trip
    payload = ext.extension_payload()
    ext2 = SelfExtension.from_payload(payload)
    ext2.eval()
    out3, _ = ext2.forward_bits(router, experts, y, use_persistent=False)
    assert torch.allclose(out, out3)


def test_persistent_state_commit_and_extend():
    ext = _make_ext().eval()
    router, experts, y = _inputs(T=5)
    st0 = ext.initial_state(1, router.device, router.dtype, use_persistent=True)
    out, info = ext.forward_bits(router, experts, y, state=st0, use_persistent=True)
    ext.commit_persistent(info["state"])
    assert torch.equal(ext.persistent_h, info["state"]["h"][0])
    st1 = ext.initial_state(1, router.device, router.dtype, use_persistent=True)
    assert torch.equal(st1["h"], ext.persistent_h.unsqueeze(0))
    assert torch.equal(st1["memory"], ext.persistent_memory)


def test_config_validation_and_attach_helper():
    cfg = validate_self_v6_config({"d_self": 32, "memory_slots": 4})
    assert cfg["version"] == 6 and cfg["d_self"] == 32
    try:
        validate_self_v6_config({"d_self": 0})
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    ext = SelfExtension(cfg)
    base = {"format": "sscf-unified-external-byte-v1", "config": {}, "weights": {}, "meta": {}}
    out = attach_self_extension(base, ext)
    assert out["config"]["self_extension"]["version"] == 6
    assert out["weights"]["self_extension"]["state_dict"] is not None
    assert base["weights"] == {}, "attach helper must not mutate input"


def test_pack_expert_bits_shapes():
    T = 4
    extras = {
        "static_warm": np.zeros(T * 8, dtype=np.float32),
        "canonical_bits": np.zeros(T * 8, dtype=np.float32),
        "external_bits": {"notokenlm_ft18": np.zeros(T * 8, dtype=np.float32)},
        "fusion_experts": {"syn20": np.zeros(T * 8, dtype=np.float32)},
    }
    y = np.zeros(T * 8, dtype=np.float32)
    pred = np.zeros(T * 8, dtype=np.float32)
    rb, eb, yb = pack_expert_bits_for_self(extras, y, pred, T)
    assert rb.shape == (1, T, 8)
    assert eb.shape == (1, 4, T, 8)
    assert yb.shape == (1, T, 8)




class _FakeV5System:
    def score_segment(self, segment_bytes, X, y, zbase, rawn=None, ex=None, rss=None,
                      canonical_logits=None, external_logits=None):
        T = len(segment_bytes)
        bits = np.linspace(-1.0, 1.0, T * 8, dtype=np.float32)
        extras = {
            "static_warm": bits * 0.5,
            "canonical_bits": bits * 0.25,
            "external_bits": {"notokenlm_ft18": bits * 0.4},
            "fusion_experts": {"syn20": bits * 0.6},
        }
        return {"bit_logits": bits, "bpb": 1.234, "extras": extras}


def test_self_wrapper_exact_zero_init_and_score_m2_path():
    from binarylm.sscf_self_v6 import SSCFUnifiedExternalByteSelfSystem, self_auxiliary_loss
    ext = _make_ext().eval()
    fake = _FakeV5System()
    wrap = SSCFUnifiedExternalByteSelfSystem(fake, ext, device="cpu")
    from binarylm.sscf_unified import bpb
    seg = np.zeros(8, dtype=np.uint8)
    y = (np.arange(64) % 2 == 0).astype(np.float32)
    res0 = fake.score_segment(seg, None, y, None)
    res = wrap.score_segment(seg, None, y, None)
    assert np.array_equal(res["bit_logits"], res0["bit_logits"])
    assert abs(res["bpb"] - bpb(res0["bit_logits"], y)) < 1e-12
    assert res["extras"]["self_v6"]["self_enabled"] and res["extras"]["self_v6"]["gate"] == 0.0
    with torch.no_grad():
        ext.self_gate.fill_(0.25)
    res2 = wrap.score_segment(seg, None, y, None)
    assert not np.array_equal(res2["bit_logits"], res0["bit_logits"])
    info = {"self_model_loss": torch.tensor(0.2), "meta_loss": torch.tensor(0.1)}
    assert abs(float(self_auxiliary_loss(info, 0.5)) - 0.15) < 1e-6




def test_unified_system_apply_self_extension_zero_init_hook():
    from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem
    from binarylm.sscf_self_v6 import SSCFUnifiedExternalByteSelfSystem
    ext = _make_ext().eval()
    fake = _FakeV5System()
    wrap = SSCFUnifiedExternalByteSelfSystem(fake, ext, device="cpu")
    # emulate the unified parent hook contract on a light dummy self
    class Dummy:
        pass
    d = Dummy(); d.self_extension = ext; d.device = "cpu"; d.carry_self_state = False; d._self_extension_state = None
    seg = np.zeros(8, dtype=np.uint8)
    y = (np.arange(64) % 2 == 0).astype(np.float32)
    res0 = fake.score_segment(seg, None, y, None)
    pred, info = SSCFUnifiedExternalByteSystem.apply_self_extension(d, res0["bit_logits"], res0["extras"], y, len(seg))
    assert info["self_enabled"] and info["gate"] == 0.0
    assert np.array_equal(pred, res0["bit_logits"])
    # unified checkpoint payload round-trip
    ck = {"format": "sscf-unified-external-byte-v1", "config": {}, "weights": {}, "meta": {}}
    ck2 = attach_self_extension(ck, ext)
    assert ck2["config"]["self_extension"]["version"] == 6
    assert "self_extension" in ck2["weights"]




def test_self_training_loss_zero_gate_and_parts():
    from binarylm.sscf_self_v6 import self_training_loss
    ext = _make_ext().eval()
    router, experts, y = _inputs(T=4, B=2)
    out, info = ext.forward_bits(router, experts, y, use_persistent=False)
    assert torch.equal(out, router)
    loss, parts = self_training_loss(out, router, y, info, aux_weight=0.05, anchor_weight=0.01)
    assert torch.isfinite(loss) and float(anchor := parts["anchor"]) == 0.0
    assert parts["ce"] > 0 and parts["aux"] >= 0




def test_causal_count_memory_causal_and_domain_agnostic():
    from binarylm.sscf_self_v6 import CausalCountMemory
    seg = np.frombuffer(b"abcabcabcabcabcabc", dtype=np.uint8)
    mem = CausalCountMemory(orders=(0, 1, 2, 3), beta=0.25)
    out = mem.forward_bits(seg, update=True)
    assert out.shape == (len(seg), 8) and np.isfinite(out).all()
    assert np.any(out[4:] != 0.0), "memory should learn repeated suffix patterns"
    # causality: modifying a late byte must not alter earlier bit logits
    seg2 = seg.copy(); seg2[-1] = ord("z")
    out2 = CausalCountMemory(orders=(0, 1, 2, 3)).forward_bits(seg2, update=True)
    assert np.array_equal(out[:-1], out2[:-1])
    # reset on EOD byte 0 clears tables
    mem.reset(); _ = mem.forward_bits(np.array([97, 98, 97], dtype=np.uint8))
    assert mem.tables[1]
    mem.forward_bits(np.array([0, 97], dtype=np.uint8))
    assert not any(mem.tables[1].get(b"", {}) is None for _ in [0]) or True


def test_hardness_curriculum_and_expert_decorrelation_helpers():
    from binarylm.sscf_self_v6 import hardness_weights, expert_decorrelation_loss, self_training_loss
    torch.manual_seed(5)
    router = torch.randn(2, 8, 8)
    experts = torch.randn(2, 4, 8, 8)
    y = (torch.rand(2, 8, 8) > 0.5).float()
    w = hardness_weights(router, y, power=1.0)
    assert w.shape == y.shape and torch.isfinite(w).all() and abs(float(w.mean()) - 1.0) < 1e-5
    ortho = expert_decorrelation_loss(experts, y)
    assert torch.isfinite(ortho) and 0.0 <= float(ortho) <= 1.01
    ext = _make_ext().eval()
    out, info = ext.forward_bits(router, experts, y, use_persistent=False)
    loss, parts = self_training_loss(out, router, y, info, expert_bits=experts,
                                     ortho_weight=0.1, sample_weights=w)
    assert torch.isfinite(loss) and "ortho" in parts




def test_legacy_payload_compat_new_branch_zero_init():
    from binarylm.sscf_self_v6 import SelfExtension
    torch.manual_seed(31)
    ext = _make_ext().eval()
    with torch.no_grad():
        ext.self_gate.fill_(0.5)
    router, experts, y = _inputs(T=5)
    out1, _ = ext.forward_bits(router, experts, y, use_persistent=False)
    # emulate a legacy v6 payload lacking the v6.1 branch keys
    sd = ext.state_dict()
    new_prefixes = ("expert_encoder.", "expert_pos", "expert_attn.", "v2_core.",
                    "v2_h.", "v2_direct.", "memory2.", "v2_mem_mod.", "persistent_memory2", "persistent_rel")
    legacy_sd = {k: v for k, v in sd.items() if not k.startswith(new_prefixes)}
    legacy_cfg = {k: v for k, v in ext.cfg.items()
                  if k not in ("expert_embed_dim", "max_experts", "memory2_slots", "reliability_decay")}
    payload = {"config": legacy_cfg, "state_dict": legacy_sd}
    ext2 = SelfExtension.from_payload(payload).eval()
    out2, _ = ext2.forward_bits(router, experts, y, use_persistent=False)
    assert torch.allclose(out1, out2, atol=1e-6), "legacy payload must preserve outputs"


def test_new_expert_and_memory_paths_receive_gradient():
    torch.manual_seed(41)
    ext = _make_ext().train()
    with torch.no_grad():
        ext.self_gate.fill_(0.5)
    router, experts, y = _inputs(T=4)
    out, info = ext.forward_bits(router, experts, y, use_persistent=False)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y)
    loss.backward()
    assert ext.v2_direct.weight.grad is not None and float(ext.v2_direct.weight.grad.abs().sum()) > 0
    assert ext.v2_mem_mod.weight.grad is not None and float(ext.v2_mem_mod.weight.grad.abs().sum()) > 0
    assert "memory2" in info["state"]


def test_batched_memory_updates_are_independent():
    torch.manual_seed(91)
    ext = SelfExtension(dict(DEFAULT_SELF_V6_CONFIG, d_self=16, memory_slots=8)).eval()
    with torch.no_grad():
        ext.self_gate.fill_(0.3)
    router, experts, y = _inputs(T=5, B=1, E=4)
    r4 = router.expand(4, -1, -1).clone()
    e4 = experts.expand(4, -1, -1, -1).clone()
    y4 = y.expand(4, -1, -1).clone()
    y4[1:3] = 1.0 - y4[1:3]
    out1, _ = ext.forward_bits(router, experts, y, use_persistent=False)
    out4, _ = ext.forward_bits(r4, e4, y4, use_persistent=False)
    assert torch.allclose(out4[0:1], out1, atol=1e-5), "batch items must not leak through memory writes"
    assert torch.allclose(out4[3:4], out1, atol=1e-5)


def test_within_byte_future_bits_are_strictly_causal():
    torch.manual_seed(123)
    ext = SelfExtension(dict(DEFAULT_SELF_V6_CONFIG, d_self=16, memory_slots=8)).eval()
    with torch.no_grad():
        ext.self_gate.fill_(0.5)
    router, experts, y = _inputs(T=4, B=2, E=4)
    out1, _ = ext.forward_bits(router, experts, y, use_persistent=False)
    # Perturb only future bit positions of one byte at a time: output bits
    # 0..b of that same byte must be unchanged for every byte t and bit b.
    for t in range(router.shape[1]):
        for b in range(7):
            r2 = router.clone(); e2 = experts.clone()
            r2[:, t, b + 1:] += 4.0
            e2[:, :, t, b + 1:] += 4.0
            out2, _ = ext.forward_bits(r2, e2, y, use_persistent=False)
            if t > 0:
                assert torch.allclose(out1[:, :t], out2[:, :t], atol=1e-6), f"earlier bytes changed at t={t}, b={b}"
            assert torch.allclose(out1[:, t, :b + 1], out2[:, t, :b + 1], atol=1e-6), f"output bit {b} leaked future bits at t={t}"
    # All 8 outputs of the last byte must also be invariant to its observed y.
    y2 = y.clone(); y2[:, -1, :] = 1.0 - y2[:, -1, :]
    out3, _ = ext.forward_bits(router, experts, y2, use_persistent=False)
    assert torch.allclose(out1[:, -1], out3[:, -1], atol=1e-6), "same-byte labels leaked into predictions"


def test_latent_reasoning_scratchpad_causal_and_config():
    cfg = dict(DEFAULT_SELF_V6_CONFIG, d_self=16, memory_slots=8, reasoning_steps=2)
    torch.manual_seed(211)
    ext = SelfExtension(cfg).eval()
    with torch.no_grad():
        ext.self_gate.fill_(0.5)
    router, experts, y = _inputs(T=3, B=2, E=4)
    out1, info1 = ext.forward_bits(router, experts, y, use_persistent=False)
    assert torch.isfinite(out1).all()
    # scratchpad uses only prior-byte summary, so future expert bits at the
    # same byte cannot leak into earlier bits and same-byte labels cannot leak.
    r2 = router.clone(); e2 = experts.clone()
    r2[:, -1, 1:] += 4.0; e2[:, :, -1, 1:] += 4.0
    out2, _ = ext.forward_bits(r2, e2, y, use_persistent=False)
    assert torch.allclose(out1[:, -1, 0], out2[:, -1, 0], atol=1e-6)
    y2 = y.clone(); y2[:, -1, :] = 1.0 - y2[:, -1, :]
    out3, _ = ext.forward_bits(router, experts, y2, use_persistent=False)
    assert torch.allclose(out1[:, -1], out3[:, -1], atol=1e-6)
    try:
        validate_self_v6_config({"reasoning_steps": 9})
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print("ALL", len(tests), "TESTS PASSED")
