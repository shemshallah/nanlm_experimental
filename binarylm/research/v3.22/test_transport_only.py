"""Regression gates for the transport-only branch."""
from transport365 import self_test as transport_self_test
from transport_fusion import self_test as fusion_self_test


def test_repaired_transport_index_and_causality():
    transport_self_test()


def test_zero_init_transport_fusion_and_gradient():
    fusion_self_test()

def test_repaired_sampling_filters_future_occurrences_before_budget():
    import numpy as np
    from transport365 import Transport, retrieve_disjoint

    # One rare 16-byte match occurs in the historical prefix. The same
    # 8-byte key is extremely frequent in the future, so sampling the full
    # posting list before applying the causal cutoff would skip that match.
    raw = np.zeros(2 * 1024 * 1024, dtype=np.uint8)
    boundary = 16 * 1024
    hist = np.zeros(64, dtype=np.uint8)
    hist[-16:-8] = np.arange(1, 9, dtype=np.uint8)
    raw[4080:4088] = hist[-16:-8]

    full = Transport(raw)
    prefix = Transport(raw[:boundary].copy())
    full_law, full_support = retrieve_disjoint(
        full.raw, full.keys, full.pos, hist, 64, boundary
    )
    prefix_law, prefix_support = retrieve_disjoint(
        prefix.raw, prefix.keys, prefix.pos, hist, 64, boundary
    )
    assert np.array_equal(full_support, prefix_support)
    assert np.allclose(full_law, prefix_law, atol=1e-12)
    assert full_support[2] > 0, "historical 16-byte match was lost to future-key sampling"


def test_parallel_repaired_view_preserves_legacy_fusion_inputs():
    import torch
    from transport365 import HybridParallelDisjointTransportView

    class StubTransport:
        def __init__(self):
            self.seen_before = None
            self.seen_seed_history = None

        def read(self, x, state=None):
            legacy = torch.arange(x.numel() * 9, dtype=torch.float32).reshape(*x.shape, 3, 3)
            return legacy, ("legacy-next",)

        def read_disjoint(self, x, state=None, before=None, seed_history=False):
            self.seen_before = before
            self.seen_seed_history = seed_history
            repaired = torch.full((*x.shape, 3, 3), 7.0)
            return repaired, ("repaired-next",)

    x = torch.zeros((1, 19), dtype=torch.long)
    transport = StubTransport()
    view = HybridParallelDisjointTransportView(
        transport, before_start=12345, seed_history=True,
        positions_are_source_offsets=True
    )
    features, state = view.read(x)
    expected = torch.arange(x.numel() * 9, dtype=torch.float32).reshape(*x.shape, 3, 3)
    assert torch.equal(features, expected)
    assert torch.equal(view.last_legacy_features, expected)
    assert torch.equal(view.last_repaired_features, torch.full((*x.shape, 3, 3), 7.0))
    assert state == (("legacy-next",), ("repaired-next",))
    assert transport.seen_before.tolist() == [12345]
    assert transport.seen_seed_history is True
