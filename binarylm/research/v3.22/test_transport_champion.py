import numpy as np
import torch
from torch import nn

from transport365 import BASE, Transport, DisjointTransportView
from transport_champion import (
    ChampionAnchoredPredictor,
    ChampionAnchoredResidual,
    TransportJEPAFeatureTap,
    fit_residual,
    operator_check,
)


class MockBase:
    def __init__(self):
        self.last_laws = {}


class MockChampion(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion = nn.Linear(1, 1)
        self.transport = object()
        self.names = tuple(BASE) + ("transport365",)
        self.base = MockBase()
        self.last_transport_features = None
        self.last_laws = {}

    def forward(self, x, state=None):
        b, t = x.shape
        p = torch.full((b, t), 0.61, dtype=torch.float32, device=x.device)
        champion = torch.stack((torch.log1p(-p), torch.log(p)), -1)
        laws = {}
        for i, name in enumerate(BASE):
            q = torch.full_like(p, 0.35 + 0.04 * i)
            laws[name] = torch.stack((torch.log1p(-q), torch.log(q)), -1)
        self.base.last_laws = laws
        self.last_laws = dict(laws)
        self.last_transport_features = torch.zeros(b, t, 3, 3)
        self.last_transport_features[..., 0] = 0.2
        self.last_transport_features[..., 1] = 0.1
        self.last_transport_features[..., 2] = 0.3
        return champion, state


def test_zero_init_is_exact_and_gradients_are_isolated():
    assert operator_check()
    widened = ChampionAnchoredResidual(base_experts=len(BASE), jepa_dim=8)
    assert widened.native_head[0].out_features == 128
    assert widened.native_head[2].out_features == 128
    assert widened.gate_net[0].out_features == 128


def test_wrapper_preserves_champion_and_routes_residual_gradients():
    torch.set_num_threads(1)
    raw = np.tile(np.frombuffer(b"causal transport memory ", dtype=np.uint8), 32)
    transport = Transport(raw)
    repaired = DisjointTransportView(transport)
    champion = MockChampion()
    residual = ChampionAnchoredResidual(base_experts=len(BASE), jepa_dim=16)
    model = ChampionAnchoredPredictor(champion, repaired, residual)
    bits = torch.from_numpy(np.unpackbits(raw[:16])[None, :].copy()).long()

    expected, _ = champion(bits, None)
    actual, state = model(bits, None)
    assert torch.equal(expected, actual), "initial sidecar must be an exact champion no-op"
    assert state[1] is not None

    loss = -actual[..., 1].mean()
    loss.backward()
    grads = [p.grad for p in residual.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.norm() > 0 for g in grads)
    assert all(p.grad is None for p in champion.parameters())


def test_fixed_compressed_cutoff_survives_chunking():
    torch.set_num_threads(1)
    raw = np.tile(np.frombuffer(b"repeated causal suffix ", dtype=np.uint8), 32)
    transport = Transport(raw)
    repaired = DisjointTransportView(transport)
    champion = MockChampion()
    residual = ChampionAnchoredResidual(base_experts=len(BASE), jepa_dim=16)
    model = ChampionAnchoredPredictor(champion, repaired, residual)
    bits = torch.from_numpy(np.unpackbits(raw[32:48][None, :].copy(), axis=1).reshape(1, -1)).long()
    model.begin_training_chunk([32], advance_cutoff=False)
    _, state = model(bits[:, :64], None)
    first = model.last_repaired_features.clone()
    _, state = model(bits[:, 64:], state)
    second = model.last_repaired_features.clone()
    direct_first, direct_state = transport.read_disjoint(bits[:, :64], before=[32])
    direct_second, _ = transport.read_disjoint(bits[:, 64:], direct_state, before=[24])
    assert torch.equal(first, direct_first)
    assert torch.equal(second, direct_second), "fixed cutoff admitted post-gap future occurrences"


def test_jepa_feature_tap_reuses_provider_trajectory():
    from transport_champion import TransportJEPAFeatureTap

    class Memory:
        future_offsets = (1, 2, 4, 8)
        latent_dim = 3

    class Provider:
        memory = Memory()
        last_transition_sequence = np.ones((2, 3, 4, 3), dtype=np.float32)
        last_confidence_sequence = np.full((2, 3), 0.75, dtype=np.float32)
        last_support_sequence = np.full((2, 3), 4.0, dtype=np.float32)
        last_ess_sequence = np.full((2, 3), 3.0, dtype=np.float32)
        last_horizon_counts_sequence = np.ones((2, 3, 3), dtype=np.float32)
        def state_dict(self):
            return {"cursor": 3}
        def load_state_dict(self, state):
            assert state == {"cursor": 3}

    tap = TransportJEPAFeatureTap(Provider())
    x = torch.zeros(2, 24, dtype=torch.long)
    features, confidence, state = tap(x, None, {"cursor": 3})
    assert features.shape == (2, 24, 18)
    assert confidence.shape == (2, 24)
    assert torch.all(features[..., :12] == 1.0) and torch.all(confidence == 0.75)
    assert state == {"cursor": 3}


def test_residual_fitting_changes_only_controller():
    torch.manual_seed(36593)
    b, t, e = 1, 128, len(BASE)
    p = torch.rand(b, t, e, 2).clamp_min(0.1)
    p = p / p.sum(-1, keepdim=True)
    base = p.log()
    champion = torch.logsumexp(base - torch.log(torch.tensor(float(e))), -2)
    legacy = torch.randn(b, t, 3, 3)
    repaired = torch.randn(b, t, 3, 3)
    target = torch.randint(0, 2, (b, t))
    residual = ChampionAnchoredResidual(base_experts=e, jepa_dim=0)
    report = fit_residual(
        residual, champion, base, legacy, repaired, target,
        steps=2, batch_size=64, learning_rate=1e-2,
    )
    assert report["positions"] == b * t
    assert torch.isfinite(torch.tensor(report["calibration_after_bpb"]))
    assert any(p.grad is not None for p in residual.parameters())

def test_jepa_enabled_fit_requires_and_uses_real_transition_features():
    torch.manual_seed(36594)
    b, t, e, j = 1, 96, len(BASE), 12
    p = torch.rand(b, t, e, 2).clamp_min(0.1)
    p = p / p.sum(-1, keepdim=True)
    base = p.log()
    champion = torch.logsumexp(base - torch.log(torch.tensor(float(e))), -2)
    legacy = torch.randn(b, t, 3, 3)
    repaired = torch.randn(b, t, 3, 3)
    targets = torch.randint(0, 2, (b, t))
    jepa = torch.randn(b, t, j)
    confidence = torch.rand(b, t)
    residual = ChampionAnchoredResidual(base_experts=e, jepa_dim=j)
    try:
        fit_residual(residual, champion, base, legacy, repaired, targets,
                     steps=1, batch_size=48)
    except ValueError as exc:
        assert "requires the collected transition features" in str(exc)
    else:
        raise AssertionError("JEPA-enabled fit silently accepted missing JEPA features")
    report = fit_residual(
        residual, champion, base, legacy, repaired, targets, jepa, confidence,
        steps=3, batch_size=48, learning_rate=1e-2,
    )
    assert report["jepa_feature_rms"] > 0
    assert report["jepa_confidence_mean"] > 0
    assert np.isfinite(report["residual_delta_rms"])

def test_advancing_transport_cutoff_is_chunk_invariant():
    torch.set_num_threads(1)
    raw = np.tile(np.frombuffer(b"repeated causal suffix ", dtype=np.uint8), 64)
    transport = Transport(raw)
    repaired = DisjointTransportView(transport)
    champion = MockChampion()
    residual = ChampionAnchoredResidual(base_experts=len(BASE), jepa_dim=0)
    model = ChampionAnchoredPredictor(champion, repaired, residual)
    bits = torch.from_numpy(np.unpackbits(raw[32:56][None, :].copy(), axis=1).reshape(1, -1)).long()
    model.begin_training_chunk([32], advance_cutoff=True)
    _, state = model(bits[:, :64], None)
    first = model.last_repaired_features.clone()
    _, state = model(bits[:, 64:128], state)
    second = model.last_repaired_features.clone()
    direct_first, direct_state = transport.read_disjoint(bits[:, :64], before=[32])
    direct_second, _ = transport.read_disjoint(bits[:, 64:128], direct_state, before=[32])
    assert torch.equal(first, direct_first)
    assert torch.equal(second, direct_second), "advancing cutoff double-counted the chunk clock"
