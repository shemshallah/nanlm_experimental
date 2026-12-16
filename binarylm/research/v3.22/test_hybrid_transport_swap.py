import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from transport365 import (BASE, Fusion, Integrated, Transport,
                           HybridDisjointTransportView, HybridParallelDisjointTransportView)
from hybrid_transport_swap import (install_disjoint_transport, compare_transport_views,
                                    install_parallel_disjoint_transport)


class StubBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.names = BASE
        self.mode = "contextual3"
        self.generated = False
        self.last_laws = {}

    def forward(self, x, state=None):
        # Deterministic normalized laws standing in for the already-frozen
        # native/dictionary/contextual expert outputs.
        odds = torch.full(x.shape, 0.35, dtype=torch.float32, device=x.device)
        lp = torch.stack((F.logsigmoid(-odds), F.logsigmoid(odds)), -1)
        self.last_laws = {name: lp for name in self.names}
        return lp, (None,)


def test_repaired_swap_preserves_incumbent_fusion_contract_and_restore():
    torch.set_num_threads(1)
    raw = np.tile(np.frombuffer(b"transport hybrid parity fixture ", dtype=np.uint8), 256)
    transport = Transport(raw)
    base = StubBase()
    fusion = Fusion().eval()
    integrated = Integrated(base, transport, fusion).eval()

    x = torch.tensor(np.unpackbits(raw[:96]), dtype=torch.long)[None]
    original_transport = integrated.transport
    legacy_features, _ = transport.read(x)
    legacy_lp, _ = integrated(x, None)
    legacy_fusion = integrated.fusion

    swap = install_disjoint_transport(integrated)
    assert swap.legacy_transport is original_transport
    assert isinstance(integrated.transport, HybridDisjointTransportView)
    assert integrated.fusion is legacy_fusion

    repaired_features, _ = integrated.transport.read(x)
    repaired_lp, _ = integrated(x, None)
    assert repaired_features.shape == legacy_features.shape == (1, 768, 3, 3)
    # The old short/mid feature lanes retain exact incumbent semantics.
    assert torch.equal(repaired_features[..., :2, :], legacy_features[..., :2, :])
    assert torch.isfinite(repaired_features).all()
    assert torch.isfinite(repaired_lp).all()
    assert torch.allclose(repaired_lp.exp().sum(-1), torch.ones_like(repaired_lp[..., 0]), atol=1e-6)

    # Repaired retrieval must not mutate the preserved legacy index/read path.
    legacy_after, _ = transport.read(x)
    assert torch.equal(legacy_features, legacy_after)

    swap.restore_legacy()
    assert integrated.transport is original_transport
    restored_lp, _ = integrated(x, None)
    assert torch.equal(legacy_lp, restored_lp)



def test_paired_evaluator_runs_both_views_and_restores_legacy():
    torch.set_num_threads(1)
    raw = np.tile(np.frombuffer(b"paired transport views ", dtype=np.uint8), 128)
    integrated = Integrated(StubBase(), Transport(raw), Fusion().eval()).eval()
    legacy = integrated.transport
    calls = []

    def evaluate():
        calls.append(type(integrated.transport).__name__)
        return len(calls)

    result = compare_transport_views(integrated, evaluate)
    assert result == {"legacy": 1, "repaired": 2}
    assert calls == ["Transport", "HybridDisjointTransportView"]
    assert integrated.transport is legacy


def test_paired_evaluator_restores_legacy_after_failure():
    raw = np.tile(np.frombuffer(b"paired transport views ", dtype=np.uint8), 128)
    integrated = Integrated(StubBase(), Transport(raw), Fusion().eval()).eval()
    legacy = integrated.transport

    def fail():
        if isinstance(integrated.transport, HybridDisjointTransportView):
            raise RuntimeError("candidate evaluation failed")
        return "legacy"

    try:
        compare_transport_views(integrated, fail)
    except RuntimeError as exc:
        assert str(exc) == "candidate evaluation failed"
    else:
        raise AssertionError("expected candidate evaluation failure")
    assert integrated.transport is legacy


def test_parallel_repaired_sidecar_preserves_incumbent_prediction_exactly():
    torch.set_num_threads(1)
    raw = np.tile(np.frombuffer(b"parallel transport identity fixture ", dtype=np.uint8), 256)
    transport = Transport(raw)
    integrated = Integrated(StubBase(), transport, Fusion().eval()).eval()
    x = torch.tensor(np.unpackbits(raw[128:224]), dtype=torch.long)[None]

    incumbent_lp, _ = integrated(x, None)
    original_fusion = integrated.fusion
    install = install_parallel_disjoint_transport(
        integrated, before_start=16, seed_history=True,
        positions_are_source_offsets=True
    )
    assert isinstance(integrated.transport, HybridParallelDisjointTransportView)
    candidate_lp, _ = integrated(x, None)

    assert integrated.fusion is original_fusion
    assert torch.equal(candidate_lp, incumbent_lp)
    assert integrated.last_transport_parallel_safe is True
    assert torch.equal(integrated.last_legacy_transport_features,
                       integrated.last_transport_features)
    assert integrated.last_repaired_transport_features is not None
    assert install.parallel_view.before_start == 16
    assert install.parallel_view.seed_history is True

    install.restore_legacy()
    assert integrated.transport is transport
    restored_lp, _ = integrated(x, None)
    assert torch.equal(restored_lp, incumbent_lp)



def test_parallel_sidecar_rejects_unmapped_source_offsets():
    raw = np.tile(np.frombuffer(b"coordinate safety fixture ", dtype=np.uint8), 64)
    integrated = Integrated(StubBase(), Transport(raw), Fusion().eval()).eval()
    try:
        install_parallel_disjoint_transport(integrated, before_start=16)
    except ValueError as exc:
        assert "positions_are_source_offsets=True" in str(exc)
    else:
        raise AssertionError("accepted source offsets for an unmapped index")


def test_prefix_only_parallel_index_seeds_from_its_historical_tail():
    torch.set_num_threads(1)
    prefix = np.tile(np.frombuffer(b"historical prefix only ", dtype=np.uint8), 64)
    future = np.tile(np.frombuffer(b"calibration stream ", dtype=np.uint8), 8)
    transport = Transport(prefix)
    integrated = Integrated(StubBase(), transport, Fusion().eval()).eval()
    install = install_parallel_disjoint_transport(
        integrated, before_start=None, seed_history=True
    )
    x = torch.tensor(np.unpackbits(future), dtype=torch.long)[None]
    integrated(x, None)
    expected, _ = transport.read_disjoint(
        x, before=[len(prefix)], seed_history=True
    )
    assert torch.equal(integrated.last_repaired_transport_features, expected)
    assert install.parallel_view.before_start is None
