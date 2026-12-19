import test_adapter_bootstrap
test_adapter_bootstrap.bootstrap()

from __future__ import annotations

import hashlib
import json

import pytest

from binarylm.adapters.contracts import (
    AdapterManifest, EvidenceBatch, SourceManifest, canonical_manifest_hash,
)
from binarylm.adapters.byte_retrieval import ByteRetrievalAdapter


def source():
    return SourceManifest(
        source_id="fixture-A", source_sha256=hashlib.sha256(b"fixture").hexdigest(),
        split_id="train", split_start=0, split_end=100,
        license="test-only", acquisition="synthetic fixture",
    )


def manifest(**changes):
    fields = dict(
        adapter_id="byte-exact", adapter_version="0.1.0", schema_version=1,
        modality="byte", encoding="raw-uint8", source=source(),
        memory_format="fixture-v1", preprocessing="identity",
        code_revision="test-revision", excluded_ranges=((40, 50),),
    )
    fields.update(changes)
    return AdapterManifest(**fields)


def test_manifest_round_trip_is_canonical():
    m = manifest()
    restored = AdapterManifest.from_json(m.to_json())
    assert restored == m
    assert canonical_manifest_hash(restored) == canonical_manifest_hash(m)


def test_manifest_rejects_bad_hash_and_out_of_split_exclusion():
    with pytest.raises(ValueError):
        SourceManifest("x", "not-a-hash", "train", 0, 10, "test", "fixture")
    with pytest.raises(ValueError):
        manifest(excluded_ranges=((99, 101),))


def test_manifest_rejects_overlapping_exclusions():
    with pytest.raises(ValueError):
        manifest(excluded_ranges=((10, 30), (20, 40)))


def test_manifest_rejects_unknown_or_missing_fields():
    raw = json.loads(manifest().to_json())
    raw["surprise"] = True
    with pytest.raises(ValueError):
        AdapterManifest.from_json(json.dumps(raw))


class FakeIndex:
    context_bytes = 2

    def query(self, contexts):
        rows = []
        totals = []
        for context in contexts:
            row = [0] * 256
            row[(context[0] + context[1]) % 256] = 3
            rows.append(row)
            totals.append(3)
        return rows, totals


def test_byte_adapter_preserves_source_and_evidence_provenance():
    adapter = ByteRetrievalAdapter(manifest(), FakeIndex(), "fixture-index-sha")
    evidence = adapter.retrieve(((1, 2), (10, 20)))
    assert len(evidence) == 2
    assert evidence[0].source_id == "fixture-A"
    assert evidence[0].split_id == "train"
    assert evidence[0].counts[3] == 3
    assert evidence[0].total == 3
    assert evidence[0].evidence_origin == "causal_exact_context"
    assert evidence[0].memory_fingerprint == "fixture-index-sha"


def test_byte_adapter_rejects_invalid_contexts():
    adapter = ByteRetrievalAdapter(manifest(), FakeIndex(), "fixture-index-sha")
    with pytest.raises(ValueError):
        adapter.retrieve(((1,),))
    with pytest.raises(ValueError):
        adapter.retrieve(((1, 256),))


def test_evidence_batch_rejects_inconsistent_totals():
    with pytest.raises(ValueError):
        EvidenceBatch("x", "train", (1, 2), (1,) + (0,) * 255, 2,
                      "causal_exact_context", "fingerprint")
