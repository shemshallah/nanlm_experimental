import test_adapter_bootstrap
test_adapter_bootstrap.bootstrap()

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from binarylm.adapters.contracts import AdapterManifest, SourceManifest
from binarylm.adapters.causal_index import make_byte_retrieval_adapter

MODULE = Path(__file__).parent / "causal_residual_retrieval.py"
spec = importlib.util.spec_from_file_location("causal_residual_retrieval", MODULE)
causal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(causal)


def make_manifest(data, exclusions):
    return AdapterManifest(
        adapter_id="byte-exact", adapter_version="0.1.0", schema_version=1,
        modality="byte", encoding="raw-uint8",
        source=SourceManifest(
            source_id="fixture", source_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
            split_id="train", split_start=0, split_end=len(data),
            license="test-only", acquisition="synthetic fixture",
        ),
        memory_format="nan-causal-byte-retrieval-v1", preprocessing="identity",
        code_revision="test", excluded_ranges=tuple(exclusions),
    )


def test_contract_adapter_matches_reference_query_exactly():
    data = np.tile(np.arange(64, dtype=np.uint8), 8)
    exclusions = ((80, 96),)
    keys, counts = causal.build_index(data, context_bytes=3, stride=1,
                                      exclude_ranges=exclusions)
    index = dict(context_bytes=3, stride=1,
                 source_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
                 exclude_ranges=np.asarray(exclusions, dtype=np.int64),
                 keys=keys, counts=counts)
    manifest = make_manifest(data, exclusions)
    adapter = make_byte_retrieval_adapter(manifest, index, "index-fixture-fingerprint")
    contexts = np.asarray([[1, 2, 3], [7, 8, 9], [200, 201, 202]], dtype=np.uint8)
    expected, totals = causal.query_counts(index, contexts)
    actual = adapter.retrieve(contexts.tolist())
    np.testing.assert_array_equal(np.asarray([e.counts for e in actual]), expected)
    np.testing.assert_array_equal(np.asarray([e.total for e in actual]), totals)


def test_adapter_fails_closed_on_source_or_exclusion_mismatch():
    data = np.arange(128, dtype=np.uint8)
    exclusions = ((20, 30),)
    keys, counts = causal.build_index(data, 2, 1, exclusions)
    index = dict(context_bytes=2, stride=1,
                 source_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
                 exclude_ranges=np.asarray(exclusions, dtype=np.int64),
                 keys=keys, counts=counts)
    bad_source = make_manifest(data, exclusions)
    object.__setattr__(bad_source, "source", SourceManifest(
        "other", hashlib.sha256(b"other").hexdigest(), "train", 0, len(data),
        "test-only", "synthetic fixture"))
    with pytest.raises(ValueError, match="source hash"):
        make_byte_retrieval_adapter(bad_source, index, "fp")
    with pytest.raises(ValueError, match="exclusions"):
        make_byte_retrieval_adapter(make_manifest(data, ()), index, "fp")
