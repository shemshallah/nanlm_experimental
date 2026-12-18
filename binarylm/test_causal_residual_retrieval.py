from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

# Load this standalone NumPy-only module by path. Importing it through the
# binarylm package executes binarylm/__init__.py, which intentionally imports
# the optional PyTorch model and is not a dependency of this retrieval module.
_MODULE_PATH = Path(__file__).with_name("causal_residual_retrieval.py")
_SPEC = importlib.util.spec_from_file_location("causal_residual_retrieval_tested", _MODULE_PATH)
retrieval = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(retrieval)

build_index = retrieval.build_index
mix_with_incumbent = retrieval.mix_with_incumbent
query_counts = retrieval.query_counts
retrieval_distribution = retrieval.retrieval_distribution


def test_exact_context_continuation_counts():
    # 10 20 -> 30 occurs twice; 10 20 -> 31 occurs once.
    train = np.array([0x10, 0x20, 0x30, 0x10, 0x20, 0x30,
                      0x10, 0x20, 0x31], dtype=np.uint8)
    keys, counts = build_index(train, context_bytes=2, stride=1)
    index = {"context_bytes": 2, "keys": keys, "counts": counts}
    got, totals = query_counts(index, np.array([[0x10, 0x20], [0x20, 0x30]], dtype=np.uint8))
    assert got[0, 0x30] == 2
    assert got[0, 0x31] == 1
    assert totals.tolist() == [3, 2]


def test_unknown_context_returns_zero_evidence():
    train = np.array([1, 2, 3, 4, 5, 6], dtype=np.uint8)
    keys, counts = build_index(train, context_bytes=2, stride=1)
    index = {"context_bytes": 2, "keys": keys, "counts": counts}
    got, totals = query_counts(index, np.array([[200, 201]], dtype=np.uint8))
    assert not got.any()
    assert totals.tolist() == [0]


def test_no_evidence_is_exact_incumbent_fallback():
    base = np.full((2, 256), 1 / 256, dtype=np.float32)
    retrieved = np.zeros_like(base)
    out = mix_with_incumbent(base, retrieved, np.zeros(2, dtype=np.uint32))
    np.testing.assert_array_equal(out, base)


def test_retrieval_mixture_is_normalized_and_conservative():
    base = np.full((1, 256), 1 / 256, dtype=np.float32)
    counts = np.zeros((1, 256), dtype=np.float32)
    counts[0, 7] = 10
    q = retrieval_distribution(counts)
    out = mix_with_incumbent(base, q, np.array([10]), strength=0.5, count_scale=10)
    assert np.isclose(out.sum(), 1.0)
    assert out[0, 7] > base[0, 7]
    assert out[0, 7] < q[0, 7]


def test_rejects_invalid_context_width():
    train = np.arange(20, dtype=np.uint8)
    keys, counts = build_index(train, context_bytes=3, stride=1)
    index = {"context_bytes": 3, "keys": keys, "counts": counts}
    with pytest.raises(ValueError):
        query_counts(index, np.zeros((2, 2), dtype=np.uint8))


def test_excluded_holdout_interval_cannot_retrieve_itself():
    train = np.array([10, 20, 30, 10, 20, 30, 10, 20, 31], dtype=np.uint8)
    # Exclude the first occurrence, including its continuation byte. The second
    # and third records remain, so 10,20 -> 30 is counted only once.
    keys, counts = build_index(train, context_bytes=2, stride=1, exclude_ranges=((0, 3),))
    index = {"context_bytes": 2, "keys": keys, "counts": counts}
    got, totals = query_counts(index, np.array([[10, 20]], dtype=np.uint8))
    assert got[0, 30] == 1
    assert got[0, 31] == 1
    assert totals.tolist() == [2]


def test_segment_evaluator_reports_fixed_controls():
    evaluate_segment = retrieval.evaluate_segment

    train = np.array([10, 20, 30, 10, 20, 30, 10, 20, 30], dtype=np.uint8)
    keys, counts = build_index(train, context_bytes=2, stride=1)
    index = {"context_bytes": 2, "keys": keys, "counts": counts}
    segment = np.array([10, 20, 30, 10, 20, 30], dtype=np.uint8)
    base = np.full((len(segment), 256), 1 / 256, dtype=np.float32)
    result = evaluate_segment(index, segment, base, strength=0.5, count_scale=1.0)
    assert result["n_bytes"] == len(segment) - 2
    assert result["retrieval_coverage"] == 1.0
    assert result["retrieval_only_bpb"] < result["incumbent_bpb"]
    assert set(("mixed_bpb", "randomized_retrieval_mixed_bpb",
                "mismatched_context_mixed_bpb")).issubset(result)


def test_exclusion_metadata_round_trips(tmp_path):
    load_index, save_index = retrieval.load_index, retrieval.save_index

    train = np.array([10, 20, 30, 10, 20, 31, 10, 20, 32], dtype=np.uint8)
    exclusions = ((0, 3), (6, 9))
    keys, counts = build_index(train, context_bytes=2, stride=1,
                               exclude_ranges=exclusions)
    path = tmp_path / "index.npz"
    save_index(path, keys, counts, context_bytes=2, stride=1,
               source_sha256="test-sha", exclude_ranges=exclusions)
    loaded = load_index(path)
    assert loaded["source_sha256"] == "test-sha"
    assert loaded["exclude_ranges"].tolist() == [[0, 3], [6, 9]]
    np.testing.assert_array_equal(loaded["keys"], keys)
    np.testing.assert_array_equal(loaded["counts"], counts)


def test_exclusion_drops_every_intersecting_record_span():
    _pack_contexts = retrieval._pack_contexts

    train = np.arange(12, dtype=np.uint8)
    # c=3 gives record spans [0,4), [1,5), ... . Excluding [4,6)
    # must drop starts 1 through 5, not just starts whose target is inside.
    packed = _pack_contexts(train, context_bytes=3, stride=1,
                            exclude_ranges=((4, 6),))
    # Kept starts are 0 and 6..8; verify count and first/last packed values.
    assert len(packed) == 4
    assert packed[0] == 0x00010203
    assert packed[-1] == 0x08090A0B


def test_evaluator_does_not_mutate_input_probability_array():
    evaluate_segment = retrieval.evaluate_segment

    train = np.array([10, 20, 30, 10, 20, 30], dtype=np.uint8)
    keys, counts = build_index(train, context_bytes=2, stride=1)
    index = {"context_bytes": 2, "keys": keys, "counts": counts}
    segment = np.array([10, 20, 30, 10], dtype=np.uint8)
    base = np.full((len(segment), 256), 1 / 256, dtype=np.float64)
    before = base.copy()
    evaluate_segment(index, segment, base)
    np.testing.assert_array_equal(base, before)


def test_bit_level_evaluator_matches_causal_bit_interface():
    train = np.array([10, 20, 30, 10, 20, 30, 10, 20, 30], dtype=np.uint8)
    keys, counts = build_index(train, context_bytes=2, stride=1)
    index = {"context_bytes": 2, "keys": keys, "counts": counts}
    segment = np.array([10, 20, 30, 10, 20, 30], dtype=np.uint8)
    # Uniform incumbent conditional-bit probabilities.
    base_logits = np.zeros((len(segment), 8), dtype=np.float32)
    result = retrieval.evaluate_segment_bits(index, segment, base_logits,
                                             strength=0.5, count_scale=1.0)
    assert result["n_bytes"] == len(segment) - 2
    assert result["scoring"] == "causal_conditional_bits"
    assert result["retrieval_coverage"] == 1.0
    assert result["retrieval_only_bpb"] < result["incumbent_bpb"]
    assert set(("mixed_bpb", "randomized_retrieval_mixed_bpb",
                "mismatched_context_mixed_bpb")).issubset(result)


def test_bit_level_zero_strength_is_exact_incumbent_fallback():
    train = np.array([10, 20, 30, 10, 20, 30, 10, 20, 30], dtype=np.uint8)
    keys, counts = build_index(train, context_bytes=2, stride=1)
    index = {"context_bytes": 2, "keys": keys, "counts": counts}
    segment = np.array([10, 20, 30, 10, 20, 30], dtype=np.uint8)
    logits = np.linspace(-2.0, 2.0, len(segment) * 8, dtype=np.float32).reshape(-1, 8)
    result = retrieval.evaluate_segment_bits(index, segment, logits, strength=0.0)
    targets = np.unpackbits(segment[2:, None], axis=1).astype(np.float64)
    probs = 1.0 / (1.0 + np.exp(-logits[2:].astype(np.float64)))
    expected = float((-(targets * np.log2(probs) +
                        (1.0 - targets) * np.log2(1.0 - probs))).mean() * 8.0)
    assert result["mixed_bpb"] == pytest.approx(expected, abs=1e-10)



def test_chunked_index_exactly_matches_in_memory_with_stride_and_exclusions():
    train = np.random.default_rng(19).integers(0, 256, size=4097, dtype=np.uint8)
    exclusions = ((101, 177), (1000, 1133), (3000, 3011))
    for stride in (1, 3, 8):
        expected_keys, expected_counts = build_index(
            train, context_bytes=4, stride=stride, exclude_ranges=exclusions
        )
        got_keys, got_counts = retrieval.build_index_chunked(
            train, context_bytes=4, stride=stride, exclude_ranges=exclusions,
            chunk_records=127,
        )
        np.testing.assert_array_equal(got_keys, expected_keys)
        np.testing.assert_array_equal(got_counts, expected_counts)


def test_chunked_index_handles_empty_partitions_and_short_final_chunk():
    train = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.uint8)
    expected = build_index(train, context_bytes=2, stride=2)
    got = retrieval.build_index_chunked(
        train, context_bytes=2, stride=2, chunk_records=3
    )
    np.testing.assert_array_equal(got[0], expected[0])
    np.testing.assert_array_equal(got[1], expected[1])
