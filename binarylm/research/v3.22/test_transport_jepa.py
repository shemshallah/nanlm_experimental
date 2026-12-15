"""Tests for shared transport/latent-transition retrieval."""
from transport_jepa import operator_check


def test_transport_jepa_operator():
    operator_check()


def test_vectorized_neighborhood_sampling_matches_reference():
    import numpy as np
    from transport365 import Transport
    from transport_jepa import SuffixVerification, TransportJEPAIndex

    rng = np.random.default_rng(36594)
    raw = np.tile(np.frombuffer(b"0123456789abcdef", dtype=np.uint8), 256)
    latent = np.zeros((len(raw) + 1, 4), dtype=np.float32)
    index = TransportJEPAIndex(
        Transport(raw), latent, max_candidates=31, independence_gap=37
    )
    positions = np.sort(rng.choice(len(raw) - 16, size=3000, replace=False))
    extra = rng.integers(0, 9, size=len(positions), dtype=np.int16)
    verification = SuffixVerification(positions, extra, np.zeros(3, dtype=np.int64))

    order = np.argsort(positions, kind="stable")
    sorted_positions = positions[order]
    sorted_extra = extra[order]
    buckets = sorted_positions // index.independence_gap
    starts = np.r_[0, np.flatnonzero(buckets[1:] != buckets[:-1]) + 1]
    ends = np.r_[starts[1:], len(order)]
    reference = []
    for left, right in zip(starts, ends):
        local = np.arange(left, right)
        deepest = sorted_extra[left:right].max()
        candidates = local[sorted_extra[left:right] == deepest]
        reference.append(int(order[candidates[len(candidates) // 2]]))
    selected = np.asarray(reference, dtype=np.int64)
    if len(selected) > index.max_candidates:
        chosen = []
        remaining = index.max_candidates
        for mask in (
            extra[selected] >= 8,
            (extra[selected] >= 4) & (extra[selected] < 8),
            extra[selected] < 4,
        ):
            ids = np.flatnonzero(mask)
            if not len(ids) or remaining <= 0:
                continue
            take = min(len(ids), remaining)
            keep = ids if take == len(ids) else ids[
                np.linspace(0, len(ids) - 1, take, dtype=np.int64)
            ]
            chosen.extend(keep.tolist())
            remaining -= len(keep)
        selected = selected[np.asarray(chosen, dtype=np.int64)]

    actual_positions, actual_extra = index._sample(verification)
    assert np.array_equal(actual_positions, positions[selected])
    assert np.array_equal(actual_extra, extra[selected])


def test_provider_keeps_fixed_cutoff_across_calibration_chunks():
    import numpy as np
    import torch
    from transport365 import Transport
    from transport_jepa import (
        TransportJEPAAdapter, TransportJEPAEvidenceProvider,
        TransportJEPAIndex,
    )

    torch.set_num_threads(1)
    raw = np.tile(np.frombuffer(b"0123456789abcdef", dtype=np.uint8), 256)
    latent = np.random.default_rng(36595).normal(
        size=(len(raw) + 1, 8)
    ).astype(np.float32)
    latent /= np.maximum(np.linalg.norm(latent, axis=1, keepdims=True), 1e-8)
    memory = TransportJEPAIndex(Transport(raw), latent, max_candidates=64,
                                independence_gap=32)
    adapter = TransportJEPAAdapter(8, bank_dim=8, signature_seed=36595)
    provider = TransportJEPAEvidenceProvider(memory, adapter)
    cutoff = 1024
    provider.begin_training_chunk([cutoff], advance_offsets=False)
    bank_input = torch.randn(8, 1, 8)
    groups = torch.zeros(8, 1, dtype=torch.long)
    provider(1, bank_input, groups)
    assert np.array_equal(provider.next_offsets, np.asarray([cutoff]))
    assert provider.last_transition_sequence.shape == (1, 1, 4, 8)
    assert provider.last_confidence_sequence.shape == (1, 1)
    provider(1, bank_input, groups)
    assert np.array_equal(provider.next_offsets, np.asarray([cutoff]))
    assert provider.advance_offsets is False
