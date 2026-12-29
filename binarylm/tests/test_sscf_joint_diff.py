import copy
import math
import numpy as np
import pytest
import torch

from binarylm.sscf_joint_diff import (
    JointBitHead,
    bayes_router_torch,
    bytes_to_bits,
    torch_logits_to_bit_logits,
)
from binarylm.sscf_retrieval_unified import probs_to_bit_logits
from binarylm.sscf_unified import bayes_tier_router
from binarylm.sscf_external_unified import DEFAULT_EXTERNAL_HYBRID_CONFIG


def test_torch_bit_conversion_matches_reference_and_gradients():
    rng = np.random.default_rng(3)
    B, L = 2, 9
    logits = torch.from_numpy(rng.normal(0, 2, (B, L, 256)).astype(np.float32)).requires_grad_(True)
    tgt_np = rng.integers(0, 256, (B, L), dtype=np.uint8)
    tgt = torch.from_numpy(tgt_np.astype(np.int64))
    temp = torch.tensor(0.9, requires_grad=True)
    out = torch_logits_to_bit_logits(logits, tgt, temp)
    assert out.dtype == torch.float32 and out.shape == (B, L, 8)
    ref = np.stack([
        probs_to_bit_logits(
            torch.softmax(0.9 * torch.from_numpy(logits.detach().numpy()[i]), -1),
            np.concatenate([[0], tgt_np[i]]).astype(np.uint8),
        ).reshape(T := L + 1, 8)[1:]
        for i in range(B)
    ])
    np.testing.assert_allclose(out.detach().numpy(), ref, atol=2e-5, rtol=0)
    out.sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    assert temp.grad is not None and torch.isfinite(temp.grad)


def test_bytes_to_bits_msb_order():
    bits = bytes_to_bits(torch.tensor([[0, 128, 255]], dtype=torch.long))
    assert bits.shape == (1, 3, 8)
    assert bits[0, 0].sum().item() == 0
    assert bits[0, 1].tolist() == [1.0, 0, 0, 0, 0, 0, 0, 0]
    assert bits[0, 2].tolist() == [1.0] * 8


@pytest.mark.parametrize("gamma", [0.75, 0.95, 1.0])
def test_differentiable_router_matches_reference(gamma):
    rng = np.random.default_rng(11)
    B, E, N = 2, 4, 277
    z_np = rng.normal(0, 2, (B, E, N)).astype(np.float32)
    y_np = rng.integers(0, 2, (B, N)).astype(np.float32)
    z = torch.from_numpy(z_np).requires_grad_(True)
    y = torch.from_numpy(y_np)
    alpha = torch.tensor(1.75, requires_grad=True)
    gam = torch.tensor(gamma, requires_grad=True)
    pri = torch.tensor([32.0, 0.0, 0.0, 0.0], requires_grad=True)
    out = bayes_router_torch(z, y, alpha, gam, pri, chunk=64)
    ref = np.stack([
        bayes_tier_router(z_np[i], y_np[i], alpha=1.75, gamma=gamma,
                          priors=np.array([32.0, 0, 0, 0], dtype=np.float32))
        for i in range(B)
    ])
    assert np.abs(out.detach().numpy() - ref).max() < 5e-3
    (out * (2 * y - 1)).mean().backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
    assert alpha.grad is not None and torch.isfinite(alpha.grad)
    assert gam.grad is not None and torch.isfinite(gam.grad)
    assert pri.grad is not None and torch.isfinite(pri.grad).all()


def test_joint_bit_head_config_roundtrip_and_export():
    cfg = copy.deepcopy(DEFAULT_EXTERNAL_HYBRID_CONFIG)
    portable = {"bit_temperature": 1.2}
    head = JointBitHead(cfg, portable)
    patch = head.export_config_patch()
    assert abs(patch["portable_static"]["bit_temperature"] - 1.2) < 1e-6
    ext = patch["external_hybrid"]
    assert abs(ext["canonical"]["bit_temperature"]
               - cfg["canonical"]["bit_temperature"]) < 1e-6
    assert abs(ext["router"]["alpha"] - cfg["router"]["alpha"]) < 1e-4
    assert abs(ext["router"]["gamma"] - cfg["router"]["gamma"]) < 1e-4
    # weights exported in the same order/values as initialized
    for fe0, fe1 in zip(cfg["fusion_experts"], ext["fusion_experts"]):
        assert abs(fe0["canonical_weight"] - fe1["canonical_weight"]) < 1e-6
        for eid in fe0["external_weights"]:
            assert abs(fe0["external_weights"][eid] - fe1["external_weights"][eid]) < 1e-6
    # mutating a temperature is reflected on export
    with torch.no_grad():
        head.temps["static"].fill_(math.log(1.5))
    assert abs(head.export_config_patch()["portable_static"]["bit_temperature"] - 1.5) < 1e-5
