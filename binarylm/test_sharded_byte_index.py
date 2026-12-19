from __future__ import annotations

import test_adapter_bootstrap
test_adapter_bootstrap.bootstrap()

import hashlib

import numpy as np
import pytest

from binarylm.adapters.causal_index import make_byte_retrieval_adapter
from binarylm.adapters.contracts import AdapterManifest, SourceManifest
from binarylm.adapters.sharded_byte_index import (
    ShardedCausalByteIndex, build_sharded_index,
)
from binarylm.causal_residual_retrieval import build_index, query_counts


def test_sharded_index_exact_parity_and_lazy_loading(tmp_path):
    data = np.tile(np.arange(128, dtype=np.uint8), 12)
    source = tmp_path / "train.raw"
    source.write_bytes(data.tobytes())
    exclusions = ((300, 333),)
    output = tmp_path / "adapter"
    manifest = build_sharded_index(
        source, output, context_bytes=3, stride=2,
        exclude_ranges=exclusions, chunk_records=97,
    )
    assert manifest["source_sha256"] == hashlib.sha256(data.tobytes()).hexdigest()
    assert manifest["exclude_ranges"] == [[300, 333]]
    index = ShardedCausalByteIndex(output)
    assert index._cache == {}
    contexts = np.asarray([[1, 2, 3], [7, 8, 9], [127, 0, 1], [250, 251, 252]],
                          dtype=np.uint8)
    expected_keys, expected_counts = build_index(
        data, context_bytes=3, stride=2, exclude_ranges=exclusions)
    reference = dict(context_bytes=3, keys=expected_keys, counts=expected_counts)
    expected, totals = query_counts(reference, contexts)
    actual, actual_totals = index.query(contexts)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_totals, totals)
    assert len(index._cache) <= len(np.unique(contexts[:, 0]))


def test_sharded_index_detects_corrupt_shard(tmp_path):
    data = np.arange(256, dtype=np.uint8)
    source = tmp_path / "train.raw"
    source.write_bytes(data.tobytes())
    output = tmp_path / "adapter"
    build_sharded_index(source, output, context_bytes=2, stride=1, chunk_records=31)
    shard_file = output / "shard-000" / "keys.npy"
    shard_file.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        ShardedCausalByteIndex(output, verify_hashes=True)


def test_sharded_index_overwrite_replaces_complete_generation(tmp_path):
    source = tmp_path / "train.raw"
    source.write_bytes(bytes(range(256)) * 2)
    output = tmp_path / "adapter"
    first = build_sharded_index(source, output, context_bytes=2, stride=1,
                                chunk_records=41)
    second = build_sharded_index(source, output, context_bytes=2, stride=2,
                                 chunk_records=41, overwrite=True)
    assert first["stride"] == 1
    assert second["stride"] == 2
    assert ShardedCausalByteIndex(output).manifest["stride"] == 2

def test_sharded_index_can_be_used_through_universal_adapter(tmp_path):
    data = np.tile(np.arange(64, dtype=np.uint8), 8)
    source = tmp_path / "train.raw"
    source.write_bytes(data.tobytes())
    exclusions = ((80, 96),)
    output = tmp_path / "adapter"
    build_sharded_index(source, output, context_bytes=3, stride=1,
                        exclude_ranges=exclusions, chunk_records=53)
    index = ShardedCausalByteIndex(output)
    manifest = AdapterManifest(
        adapter_id="byte-exact", adapter_version="0.1.0", schema_version=1,
        modality="byte", encoding="raw-uint8",
        source=SourceManifest(
            source_id="fixture", source_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
            split_id="train", split_start=0, split_end=len(data),
            license="test-only", acquisition="synthetic fixture",
        ),
        memory_format="nan-causal-byte-shards-v1", preprocessing="identity",
        code_revision="test", excluded_ranges=exclusions,
    )
    adapter = make_byte_retrieval_adapter(manifest, index, "sharded-fixture")
    evidence = adapter.retrieve(((1, 2, 3), (9, 10, 11)))
    assert len(evidence) == 2
    assert evidence[0].source_id == "fixture"
    assert evidence[0].memory_fingerprint == "sharded-fixture"
    assert evidence[0].total == sum(evidence[0].counts)

def test_bit_evaluator_accepts_sharded_index_and_matches_reference(tmp_path):
    from binarylm.causal_residual_retrieval import evaluate_segment_bits

    data = np.tile(np.arange(64, dtype=np.uint8), 10)
    source = tmp_path / "train.raw"
    source.write_bytes(data.tobytes())
    exclusions = ((100, 120),)
    output = tmp_path / "adapter"
    build_sharded_index(source, output, context_bytes=3, stride=1,
                        exclude_ranges=exclusions, chunk_records=67)
    sharded = ShardedCausalByteIndex(output)
    keys, counts = build_index(data, context_bytes=3, stride=1,
                               exclude_ranges=exclusions)
    reference = {"context_bytes": 3, "keys": keys, "counts": counts}
    segment = np.tile(np.arange(64, dtype=np.uint8), 2)
    logits = np.zeros((len(segment), 8), dtype=np.float32)
    a = evaluate_segment_bits(reference, segment, logits, strength=0.3, count_scale=4)
    b = evaluate_segment_bits(sharded, segment, logits, strength=0.3, count_scale=4)
    assert a == b
