import numpy as np
import pytest
import torch
import torch.nn.functional as F

from binarylm.sscf_hybrid100m import DenseMoEAdapter, DenseMoEConfig


def tiny_config(**overrides):
    values = dict(hidden_in=16, logits_dim=8, hidden=16, experts=4, top_k=2,
                  kernel=3, dilations=(1, 2))
    values.update(overrides)
    return DenseMoEConfig(**values)


def test_adapter_config_validation_and_zero_init_output():
    cfg = tiny_config()
    adapter = DenseMoEAdapter(cfg).eval()
    hf = torch.randn(2, 7, 16)
    bl = torch.randn(2, 7, 8)
    out, aux = adapter(hf, bl)
    assert out.shape == (2, 7, 8)
    assert torch.equal(out, torch.zeros_like(out))
    assert aux.ndim == 0 and torch.isfinite(aux)
    assert adapter.param_count() > 0
    with pytest.raises(ValueError):
        DenseMoEConfig(hidden=0).validate()
    with pytest.raises(ValueError):
        DenseMoEConfig(experts=2, top_k=3).validate()
    with pytest.raises(ValueError):
        adapter(hf[:, :, :8], bl)


def test_adapter_causal_conv_and_router_future_invariance():
    torch.manual_seed(3)
    adapter = DenseMoEAdapter(tiny_config()).eval()
    # Break the zero-init output symmetrically to exercise routing and conv.
    with torch.no_grad():
        for expert in adapter.experts:
            expert.net[-1].weight.normal_(0.0, 0.05)
    hf = torch.randn(1, 13, 16)
    bl = torch.randn(1, 13, 8)
    with torch.no_grad():
        out1, aux1 = adapter(hf, bl)
        hf2 = hf.clone(); hf2[:, 10:] += 2.0
        bl2 = bl.clone(); bl2[:, 10:] += 2.0
        out2, aux2 = adapter(hf2, bl2)
    assert out1.shape == (1, 13, 8) and torch.isfinite(out1).all()
    # Future changes cannot affect earlier outputs (causal conv + pointwise router).
    assert torch.allclose(out1[:, :10], out2[:, :10], atol=1e-6, rtol=1e-5)
    assert not torch.equal(out1[:, 10:], out2[:, 10:])
    assert torch.isfinite(aux1) and torch.isfinite(aux2)


def test_adapter_gradients_break_zero_init_then_train_router():
    torch.manual_seed(4)
    adapter = DenseMoEAdapter(tiny_config()).train()
    opt = torch.optim.SGD(adapter.parameters(), lr=0.1)
    hf = torch.randn(2, 9, 16)
    bl = torch.randn(2, 9, 8)
    target = torch.randint(0, 8, (2, 9))
    for step in range(2):
        opt.zero_grad()
        out, aux = adapter(hf, bl)
        loss = F.cross_entropy((bl + out).reshape(-1, 8), target.reshape(-1)) + 0.01 * aux
        loss.backward()
        assert torch.isfinite(loss)
        for name, p in adapter.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), name
        opt.step()
    # After the first step final projections are nonzero; by the second step
    # router and earlier expert weights must have non-zero gradients.
    opt.zero_grad()
    out, aux = adapter(hf, bl)
    loss = F.cross_entropy((bl + out).reshape(-1, 8), target.reshape(-1)) + 0.01 * aux
    loss.backward()
    router_grad = adapter.router.weight.grad
    assert router_grad is not None and float(router_grad.abs().sum()) > 0.0
    early_grad = adapter.experts[0].net[0].weight.grad
    assert early_grad is not None and float(early_grad.abs().sum()) > 0.0


def test_make_unified_hybrid100m_checkpoint_format(tmp_path):
    from pathlib import Path
    from binarylm.sscf_unified import (
        SSCFUnifiedHybrid100MSystem,
        make_unified_hybrid100m_checkpoint,
    )
    canonical = Path(__file__).resolve().parents[1] / "sscf_unified.pt"
    adapter = DenseMoEAdapter(tiny_config()).eval()
    out = tmp_path / "unified_hybrid100m.pt"
    ckpt = make_unified_hybrid100m_checkpoint(
        adapter.state_dict(), tiny_config(), canonical, out,
        metrics={"fixture": True}, meta={"note": "tiny"},
    )
    assert ckpt["format"] == SSCFUnifiedHybrid100MSystem.FORMAT
    assert ckpt["config"]["adapter"]["hidden"] == 16
    assert "m3_warm_w" in ckpt["weights"]
    assert "wiki_shared" in ckpt["weights"]
    assert "adapter" in ckpt["weights"]
    loaded = torch.load(out, map_location="cpu", weights_only=False)
    assert loaded["format"] == SSCFUnifiedHybrid100MSystem.FORMAT
    assert loaded["meta"]["adapter_parameters"] == adapter.param_count()
    assert loaded["config"]["adapter"]["dilations"] == [1, 2]


def test_hybrid_wiki_bit_logits_shapes_causal_prefix_len():
    from binarylm.sscf_unified import SSCFUnifiedHybrid100MSystem
    T = 9
    seen = {}

    class _Base:
        def forward_hidden(self, xin):
            seen["xin_len"] = int(xin.shape[1])
            assert int(xin.shape[1]) == T - 1
            B = xin.shape[0]
            return torch.zeros(B, T - 1, 256), torch.zeros(B, T - 1, 608), None

    class _ZeroShared:
        def __call__(self, hf):
            return torch.zeros(hf.shape[0], hf.shape[1], 256)

    class _ZeroAdapter:
        def __call__(self, hf, logits):
            return torch.zeros_like(logits), logits.new_zeros(())

    dummy = object.__new__(SSCFUnifiedHybrid100MSystem)
    dummy.device = torch.device("cpu")
    dummy.base = _Base()
    dummy.wiki_shared = _ZeroShared()
    dummy.wiki_delta = _ZeroShared()
    dummy.adapter = _ZeroAdapter()
    seg = np.arange(T, dtype=np.uint8)
    out = SSCFUnifiedHybrid100MSystem.wiki_bit_logits_from_segment(dummy, seg)
    assert seen["xin_len"] == T - 1
    assert out.shape == (T * 8,)
    assert np.isfinite(out).all()
