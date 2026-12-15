import torch
import torch.nn.functional as F

from symbiotic379 import (ShellSymbioticFusion, fit_shell_fusion,
                          collect_shell_calibration, SOURCES, PAIR_I)


def test_shell_symbiosis_identity_causality_and_chunking():
    torch.set_num_threads(1)
    torch.manual_seed(37911)
    b, t = 2, 193
    base = torch.randn(b, t, 2).log_softmax(-1)
    transport = torch.randn(b, t, 2).log_softmax(-1)
    legacy = torch.randn(b, t, 3, 3)
    repaired = torch.randn(b, t, 3, 3)
    targets = torch.randint(0, 2, (b, t))
    model = ShellSymbioticFusion()
    full, state, alpha, weights = model(
        base, transport, legacy, repaired, targets,
        return_diagnostics=True)
    assert torch.equal(alpha, torch.zeros_like(alpha))
    assert torch.allclose(full, base, atol=2e-6, rtol=0)
    assert torch.isfinite(weights).all()
    assert weights.shape[-1] == 7
    left, sl = model(base[:, :77], transport[:, :77], legacy[:, :77],
                     repaired[:, :77], targets[:, :77])
    right, sr = model(base[:, 77:], transport[:, 77:], legacy[:, 77:],
                      repaired[:, 77:], targets[:, 77:], sl)
    assert torch.equal(full, torch.cat((left, right), 1))
    assert all(torch.equal(state[k], sr[k]) for k in state)
    altered = targets.clone()
    altered[:, 100:] ^= 1
    future, _ = model(base, transport, legacy, repaired, altered)
    assert torch.equal(full[:, :100], future[:, :100])


def test_shell_symbiosis_uses_repaired_shells_and_trains():
    torch.set_num_threads(1)
    torch.manual_seed(37912)
    b, t = 1, 96
    base = torch.randn(b, t, 2).log_softmax(-1)
    transport = torch.randn(b, t, 2).log_softmax(-1)
    legacy = torch.randn(b, t, 3, 3)
    repaired = torch.randn(b, t, 3, 3)
    targets = torch.randint(0, 2, (b, t))
    model = ShellSymbioticFusion()
    with torch.no_grad():
        model.output.bias[-1] = 1.0
    a, _, _, wa = model(base, transport, legacy, repaired, targets,
                        return_diagnostics=True)
    changed = repaired.clone()
    changed[..., 0] = -changed[..., 0]
    z, _, _, wz = model(base, transport, legacy, changed, targets,
                        return_diagnostics=True)
    assert not torch.allclose(a, z) or not torch.allclose(wa, wz)
    # Each legacy retrieval lane is now a first-class predictive candidate,
    # not merely a descriptive input feature.
    changed_legacy = legacy.clone()
    changed_legacy[..., 0, 0] += 5.0
    legacy_pred, _, _, legacy_weights = model(
        base, transport, changed_legacy, repaired, targets,
        return_diagnostics=True)
    assert not torch.allclose(a, legacy_pred) or not torch.allclose(wa, legacy_weights)

    rows = (base, transport, legacy, repaired, targets)
    fitted = fit_shell_fusion(rows, steps=3, unroll=24, warmup=12, device="cpu")
    pred, _, alpha, weights = fitted(
        base, transport, legacy, repaired, targets,
        return_diagnostics=True)
    assert torch.isfinite(pred).all()
    assert torch.isfinite(alpha).all()
    assert torch.isfinite(weights).all()
    assert torch.allclose(pred.exp().sum(-1), torch.ones_like(pred[..., 0]), atol=2e-6)


def test_shell_symbiotic_wrapper_consumes_both_feature_families_and_freezes_generation():
    from torch import nn
    from symbiotic379 import ShellSymbioticPredictor

    class IncumbentStub(nn.Module):
        def __init__(self):
            super().__init__()
            self.names = ("symbiotic371", "transport365")
            self.temperature = 0.025
            self.mode = "symbiotic371"
            self.generated = False
            self.last_laws = {}
            self.last_transport_features = None
            self.last_legacy_transport_features = None
            self.last_transport_parallel_safe = True
            self.last_repaired_transport_features = None

        def forward(self, x, state=None):
            odds = x.float() * 0.4 - 0.2
            law = torch.stack((F.logsigmoid(-odds), F.logsigmoid(odds)), -1)
            self.last_laws = {"symbiotic371": law, "transport365": law * 1.0}
            self.last_transport_features = torch.zeros(*x.shape, 3, 3)
            self.last_legacy_transport_features = self.last_transport_features
            self.last_transport_parallel_safe = True
            self.last_repaired_transport_features = torch.ones(*x.shape, 3, 3)
            return law, ()

    torch.set_num_threads(1)
    base = IncumbentStub()
    model = ShellSymbioticPredictor(base)
    bits = torch.randint(0, 2, (1, 64))
    pred, state = model(bits)
    assert pred.shape == (1, 64, 2)
    assert torch.isfinite(pred).all()
    assert model.last_alpha is not None
    model.generated = True
    _, frozen = model(bits, state)
    assert torch.equal(state[1]["counts"], frozen[1]["counts"])
    assert torch.equal(state[1]["global"], frozen[1]["global"])


def test_shell_symbiosis_preserves_v378_incumbent_anchor():
    from torch import nn
    from symbiotic379 import ShellSymbioticPredictor

    class Incumbent378Stub(nn.Module):
        def __init__(self):
            super().__init__()
            self.names = ("symbiotic371", "transport365", "symbiotic378")
            self.temperature = 0.025
            self.mode = "symbiotic378"
            self.generated = False
            self.last_laws = {}
            self.last_transport_features = None
            self.last_repaired_transport_features = None

        def forward(self, x, state=None):
            odds = x.float() * 0.2 - 0.1
            parent = torch.stack((F.logsigmoid(-odds), F.logsigmoid(odds)), -1)
            anchor_odds = odds + 0.7
            anchor = torch.stack((F.logsigmoid(-anchor_odds),
                                  F.logsigmoid(anchor_odds)), -1)
            self.last_laws = {
                "symbiotic371": parent,
                "transport365": parent,
                "symbiotic378": anchor,
            }
            self.last_transport_features = torch.zeros(*x.shape, 3, 3)
            self.last_legacy_transport_features = self.last_transport_features
            self.last_transport_parallel_safe = True
            self.last_repaired_transport_features = torch.ones(*x.shape, 3, 3)
            return self.last_laws[self.mode], ()

    torch.set_num_threads(1)
    base = Incumbent378Stub()
    model = ShellSymbioticPredictor(base)
    assert model.anchor_mode == "symbiotic378"
    bits = torch.randint(0, 2, (1, 64))
    pred, _ = model(bits)
    assert base.mode == "symbiotic378"
    assert torch.allclose(pred, base.last_laws["symbiotic378"], atol=2e-6, rtol=0)


def test_shell_wrapper_prefers_raw_legacy_features_over_pooled_adapter():
    from torch import nn
    from symbiotic379 import ShellSymbioticPredictor

    class BaseStub(nn.Module):
        def __init__(self):
            super().__init__()
            self.names = ("symbiotic371", "transport365", "symbiotic378")
            self.mode = "symbiotic378"
            self.generated = False
            self.last_laws = {}
            self.raw_legacy = None
            self.last_legacy_transport_features = None
            self.last_transport_parallel_safe = True
            self.last_transport_features = None
            self.last_repaired_transport_features = None

        def forward(self, x, state=None):
            odds = torch.zeros_like(x, dtype=torch.float32)
            law = torch.stack((F.logsigmoid(-odds), F.logsigmoid(odds)), -1)
            self.raw_legacy = torch.full((*x.shape, 3, 3), 2.0)
            self.last_legacy_transport_features = self.raw_legacy
            self.last_transport_parallel_safe = True
            self.last_transport_features = torch.full((*x.shape, 3, 3), 99.0)
            self.last_repaired_transport_features = torch.full((*x.shape, 3, 3), 3.0)
            self.last_laws = {"symbiotic371": law, "transport365": law,
                              "symbiotic378": law}
            return law, ()

    class RecordingFusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_legacy = None

        def forward(self, base, transport, legacy, repaired, **kwargs):
            self.seen_legacy = legacy.detach().clone()
            alpha = torch.zeros(base.shape[:2], device=base.device)
            weights = torch.full((*base.shape[:2], 7), 1.0 / 7, device=base.device)
            return base, None, alpha, weights

    base, fusion = BaseStub(), RecordingFusion()
    model = ShellSymbioticPredictor(base, fusion=fusion)
    bits = torch.zeros((1, 32), dtype=torch.long)
    model(bits)
    assert torch.equal(fusion.seen_legacy, base.raw_legacy)
    assert not torch.equal(fusion.seen_legacy, base.last_transport_features)


def test_shell_wrapper_rejects_pooled_nonincumbent_transport_view():
    from torch import nn
    from symbiotic379 import ShellSymbioticPredictor

    class PooledStub(nn.Module):
        def __init__(self):
            super().__init__()
            self.names = ("symbiotic371", "transport365", "symbiotic378")
            self.mode = "symbiotic378"
            self.generated = False
            self.last_laws = {}

        def forward(self, x, state=None):
            odds = torch.zeros_like(x, dtype=torch.float32)
            law = torch.stack((F.logsigmoid(-odds), F.logsigmoid(odds)), -1)
            self.last_laws = {"symbiotic371": law, "transport365": law,
                              "symbiotic378": law}
            self.last_transport_parallel_safe = False
            self.last_legacy_transport_features = torch.zeros(*x.shape, 3, 3)
            self.last_repaired_transport_features = torch.ones(*x.shape, 3, 3)
            return law, ()

    model = ShellSymbioticPredictor(PooledStub())
    try:
        model(torch.zeros((1, 16), dtype=torch.long))
    except RuntimeError as exc:
        assert "HybridParallelDisjointTransportView" in str(exc)
    else:
        raise AssertionError("v3.79 accepted a pooled non-incumbent transport view")


def test_shell_calibration_requires_explicit_index_separation_or_offset():
    from types import SimpleNamespace

    model = SimpleNamespace(
        base=SimpleNamespace(
            transport=SimpleNamespace(preserves_incumbent=True, before_start=None, positions_are_source_offsets=False)
        ),
        generated=False,
        mode="symbiotic379",
    )
    bits = torch.zeros((1, 32), dtype=torch.long)
    try:
        collect_shell_calibration(model, bits, chunk=8)
    except ValueError as exc:
        assert "before_start" in str(exc) and "index_is_strict_prefix" in str(exc)
    else:
        raise AssertionError("calibration accepted an index with unspecified temporal ordering")


def test_shell_symbiosis_learns_second_order_source_interactions():
    torch.set_num_threads(1)
    base_odds = torch.zeros((1, 12))
    base = torch.stack((F.logsigmoid(-base_odds), F.logsigmoid(base_odds)), -1)
    transport = base.clone()
    legacy = torch.zeros((1, 12, 3, 3))
    repaired = torch.zeros((1, 12, 3, 3))
    legacy[..., 0] = torch.tensor([2.0, 3.0, 4.0])
    repaired[..., 0] = torch.tensor([5.0, 6.0, 7.0])
    legacy[..., 1] = repaired[..., 1] = 0.5
    model = ShellSymbioticFusion()
    with torch.no_grad():
        model.output.bias[SOURCES] = -20.0  # disable first-order residual gate
        model.output.bias[SOURCES + 1:SOURCES + 1 + len(PAIR_I)] = 0.75
        model.output.bias[-1] = 0.0
    first, _ = model(base, transport, legacy, repaired)
    changed = repaired.clone()
    changed[..., 0, 0] *= -1.0
    second, _ = model(base, transport, legacy, changed)
    assert model.last_interaction.abs().max() > 0
    assert not torch.allclose(first, second)
