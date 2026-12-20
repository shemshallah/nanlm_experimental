import pytest
import torch

from binarylm.sscf_field100m import (
    DenseFieldExpert,
    build_warm_experts,
    expert_total_param_count,
    load_expert_from_base,
)


def test_dense_field_expert_contract_and_param_count():
    exp = DenseFieldExpert(chunk=64)
    assert exp.param_count() == 5_459_074
    inp = torch.randn(2, 9, 374)
    logits, hf, state = exp(inp)
    assert logits.shape == (2, 9, 256)
    assert hf.shape == (2, 9, 608)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all() and torch.isfinite(hf).all()
    assert len(state) == 2


def test_dense_field_expert_chunked_state_parity():
    torch.manual_seed(7)
    exp = DenseFieldExpert(chunk=5).eval()
    inp = torch.randn(1, 23, 374)
    with torch.no_grad():
        full_logits, full_hf, _ = exp(inp)
        split = 11
        l1, h1, st = exp(inp[:, :split], chunk=5)
        l2, h2, _ = exp(inp[:, split:], state=st, chunk=5)
        cat_l = torch.cat([l1, l2], dim=1)
        cat_h = torch.cat([h1, h2], dim=1)
    assert torch.allclose(cat_l, full_logits, atol=1e-5, rtol=1e-4)
    assert torch.allclose(cat_h, full_hf, atol=1e-5, rtol=1e-4)


def test_build_warm_experts_copies_base_and_breaks_symmetry():
    base = DenseFieldExpert(chunk=64).eval()
    experts = build_warm_experts(base, experts=3, init_noise=0.0, seed=5)
    assert len(experts) == 3
    assert expert_total_param_count(experts) == 3 * 5_459_074
    sd_base = base.state_dict()
    for exp in experts:
        for k, v in exp.state_dict().items():
            assert torch.equal(v, sd_base[k]), k
    noisy = build_warm_experts(base, experts=2, init_noise=1e-4, seed=5)
    assert any(not torch.equal(noisy[0].state_dict()[k], noisy[1].state_dict()[k])
               for k in noisy[0].state_dict())
    assert any(not torch.equal(noisy[0].state_dict()[k], sd_base[k])
               for k in noisy[0].state_dict())


def test_load_expert_from_base_rejects_bad_state():
    exp = DenseFieldExpert()
    bad = exp.state_dict()
    bad = {k: (v.clone() if k != "head.bias" else torch.zeros(3)) for k, v in bad.items()}
    with pytest.raises(ValueError):
        load_expert_from_base(exp, bad)
    with pytest.raises(KeyError):
        load_expert_from_base(exp, {})
