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
    assert provider.last_support_sequence.shape == (1, 1)
    assert provider.last_ess_sequence.shape == (1, 1)
    assert provider.last_horizon_counts_sequence.shape == (1, 1, 3)
    provider(1, bank_input, groups)
    assert np.array_equal(provider.next_offsets, np.asarray([cutoff]))
    assert provider.advance_offsets is False


def test_frozen_zero_gain_observer_is_exact_bank_identity():
    import torch
    from torch import nn
    from transport_jepa import TransportJEPAAdapter, install_bank_transition_hooks

    class Core(nn.Module):
        def __init__(self):
            super().__init__()
            self.banks = nn.ModuleList([nn.Identity()])
        def forward(self, groups, bank_input):
            return self.banks[0](bank_input)

    calls = []
    def provider(index, bank_input, groups):
        calls.append(index)
        b, t, _ = bank_input.shape
        return torch.ones(b, t, 4, 2), torch.ones(b, t)

    core = Core()
    adapter = TransportJEPAAdapter(2, bank_dim=4)
    adapter.requires_grad_(False)
    handles = install_bank_transition_hooks(core, adapter, provider, bank_indices=(0,))
    groups = torch.randint(0, 256, (2, 8))
    bank_input = torch.randn(2, 8, 4)
    output = core(groups, bank_input)
    assert torch.equal(output, bank_input)
    assert calls == [0]
    for handle in handles:
        handle.remove()

def test_provider_advancing_absolute_origin_survives_chunks_and_resume():
    import numpy as np
    import torch
    from transport365 import Transport
    from transport_jepa import (
        TransportJEPAAdapter, TransportJEPAEvidenceProvider,
        TransportJEPAIndex,
    )

    torch.set_num_threads(1)
    raw = np.tile(np.frombuffer(b"0123456789abcdef", dtype=np.uint8), 256)
    latent = np.random.default_rng(36596).normal(
        size=(len(raw) + 1, 8)
    ).astype(np.float32)
    latent /= np.maximum(np.linalg.norm(latent, axis=1, keepdims=True), 1e-8)
    memory = TransportJEPAIndex(Transport(raw), latent, max_candidates=64,
                                independence_gap=32)
    adapter = TransportJEPAAdapter(8, bank_dim=8, signature_seed=36596)
    provider = TransportJEPAEvidenceProvider(memory, adapter)
    origin = 1024
    provider.begin_training_chunk([origin], advance_offsets=True)
    bank_input = torch.randn(8, 1, 8)
    groups = torch.zeros(8, 1, dtype=torch.long)

    provider(1, bank_input, groups)
    assert np.array_equal(provider.offsets, np.asarray([origin + 1]))
    assert np.array_equal(provider.next_offsets, np.asarray([origin + 1]))

    state = provider.state_dict()
    resumed = TransportJEPAEvidenceProvider(memory, adapter)
    resumed.load_state_dict(state)
    resumed(1, bank_input, groups)
    assert np.array_equal(resumed.offsets, np.asarray([origin + 2]))
    assert np.array_equal(resumed.next_offsets, np.asarray([origin + 2]))
    assert resumed.last_transition_sequence.shape == (1, 1, 4, 8)

def test_vectorized_relative1_decode_matches_scalar_reference():
    import numpy as np
    from transport_jepa import relative1_bits_to_bytes

    rng = np.random.default_rng(36597)
    innovations = rng.integers(0, 2, size=(7, 4096), dtype=np.uint8)
    previous = rng.integers(0, 2, size=7, dtype=np.uint8)
    expected = np.empty_like(innovations)
    final = previous.copy()
    for b in range(len(previous)):
        value = int(previous[b])
        for t in range(innovations.shape[1]):
            value ^= int(innovations[b, t])
            expected[b, t] = value
        final[b] = value
    weights = np.asarray((128, 64, 32, 16, 8, 4, 2, 1), dtype=np.uint16)
    expected_bytes = np.tensordot(
        expected.reshape(7, -1, 8), weights, axes=([-1], [0])
    ).astype(np.uint8)
    actual_bytes, actual_final = relative1_bits_to_bytes(innovations, previous)
    assert np.array_equal(actual_bytes, expected_bytes)
    assert np.array_equal(actual_final, final)

def test_repaired_transport_stress_scan_is_finite_and_bounded_by_independence():
    import numpy as np
    from transport365 import (
        DISJOINT_CANDIDATE_BUDGET, Transport, retrieve_disjoint,
    )

    raw = np.tile(np.frombuffer(b"abcdefgh", dtype=np.uint8), 20000)
    transport = Transport(raw)
    history = np.tile(np.frombuffer(b"abcdefgh", dtype=np.uint8), 8)
    laws, support = retrieve_disjoint(
        transport.raw, transport.keys, transport.pos,
        history, len(history), len(raw),
    )
    assert np.isfinite(laws).all()
    assert np.allclose(laws.sum(-1), 1.0, atol=1e-10)
    assert support.sum() <= DISJOINT_CANDIDATE_BUDGET
    assert support.sum() <= len(raw) // 4096 + 1


def test_jepa_verification_work_is_hard_bounded_and_exact_on_sample():
    import numpy as np
    from transport365 import Transport
    from transport_jepa import TransportJEPAIndex

    # Highly repetitive keys create a huge posting list. Retrieval must verify
    # only the configured deterministic sample, not scan the whole bucket.
    raw = np.tile(np.frombuffer(b"abcdefgh", dtype=np.uint8), 20000)
    transport = Transport(raw)
    latent = np.ones((len(raw) + 1, 4), dtype=np.float32)
    index = TransportJEPAIndex(
        transport, latent, max_candidates=64, max_verify_candidates=256,
        independence_gap=4096,
    )
    context = raw[0:16].copy()
    result = index.verify_suffixes(context, before=len(raw))
    assert len(result.positions) <= 256
    assert np.all(np.diff(result.positions) > 0)
    assert np.all((result.extra_bytes >= 0) & (result.extra_bytes <= 8))
    # All sampled suffix labels must agree with a scalar exact reference.
    for end, extra in zip(result.positions[:32], result.extra_bytes[:32]):
        start = int(end) - 8
        expected = 0
        for k in range(8):
            if start <= k or raw[start - 1 - k] != context[-9 - k]:
                break
            expected += 1
        assert int(extra) == expected


def test_jepa_suffix_cache_is_exact_across_causal_cutoffs():
    import numpy as np
    from transport365 import Transport
    from transport_jepa import TransportJEPAIndex

    raw = np.tile(np.arange(256, dtype=np.uint8), 4096)
    transport = Transport(raw)
    latent = np.zeros((len(raw) + 1, 4), dtype=np.float32)
    cached = TransportJEPAIndex(
        transport, latent, max_candidates=256, max_verify_candidates=512,
    )
    uncached = TransportJEPAIndex(
        transport, latent, max_candidates=256, max_verify_candidates=512,
    )
    uncached._verification_cache_limit_bytes = 0
    context = raw[65520:65536].copy()

    # First call populates exact suffix labels for this bounded key bucket;
    # later cutoffs must still filter strictly-past candidates before sampling.
    for before in (65536, 65792, 70001, 81920):
        got = cached.verify_suffixes(context, before=before)
        expected = uncached.verify_suffixes(context, before=before)
        assert np.array_equal(got.positions, expected.positions)
        assert np.array_equal(got.extra_bytes, expected.extra_bytes)
        assert np.array_equal(got.horizon_counts, expected.horizon_counts)
    assert len(cached._verification_cache) == 1
    assert cached._verification_cache_bytes <= cached._verification_cache_limit_bytes

