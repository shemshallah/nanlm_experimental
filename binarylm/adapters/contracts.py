"""Versioned, dependency-light contracts for universal corpus adapters."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import re
from typing import Any, Mapping, Protocol, Sequence

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class SourceManifest:
    source_id: str
    source_sha256: str
    split_id: str
    split_start: int
    split_end: int
    license: str
    acquisition: str

    def __post_init__(self) -> None:
        if not self.source_id.strip() or not self.split_id.strip():
            raise ValueError("source_id and split_id must be non-empty")
        if not _SHA256.fullmatch(self.source_sha256):
            raise ValueError("source_sha256 must be a lowercase SHA-256 hex digest")
        if self.split_start < 0 or self.split_end <= self.split_start:
            raise ValueError("split interval must satisfy 0 <= start < end")
        if not self.license.strip() or not self.acquisition.strip():
            raise ValueError("license and acquisition provenance are required")


@dataclass(frozen=True)
class AdapterManifest:
    adapter_id: str
    adapter_version: str
    schema_version: int
    modality: str
    encoding: str
    source: SourceManifest
    memory_format: str
    preprocessing: str
    code_revision: str
    excluded_ranges: tuple[tuple[int, int], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.adapter_id.strip() or not self.adapter_version.strip():
            raise ValueError("adapter identity and version are required")
        if self.schema_version < 1:
            raise ValueError("schema_version must be positive")
        if not self.modality.strip() or not self.encoding.strip():
            raise ValueError("modality and encoding are required")
        if not self.memory_format.strip() or not self.preprocessing.strip():
            raise ValueError("memory format and preprocessing are required")
        if not self.code_revision.strip():
            raise ValueError("code_revision is required")
        previous_end = -1
        for start, end in sorted(self.excluded_ranges):
            if start < 0 or end <= start or start < previous_end:
                raise ValueError("excluded ranges must be valid, sorted, and non-overlapping")
            if start < self.source.split_start or end > self.source.split_end:
                raise ValueError("excluded range lies outside the declared source split")
            previous_end = end

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, payload: str) -> "AdapterManifest":
        raw = json.loads(payload)
        if not isinstance(raw, dict) or set(raw) != {
            "adapter_id", "adapter_version", "schema_version", "modality",
            "encoding", "source", "memory_format", "preprocessing",
            "code_revision", "excluded_ranges",
        }:
            raise ValueError("manifest fields do not match schema")
        source = SourceManifest(**raw["source"])
        raw["source"] = source
        raw["excluded_ranges"] = tuple(tuple(pair) for pair in raw["excluded_ranges"])
        return cls(**raw)


@dataclass(frozen=True)
class EventBatch:
    source_id: str
    source_sha256: str
    split_id: str
    record_id: str
    start_offset: int
    end_offset: int
    values: tuple[int, ...]
    encoding: str
    adapter_version: str

    def __post_init__(self) -> None:
        if not self.source_id or not self.split_id or not self.record_id:
            raise ValueError("event identity fields must be non-empty")
        if not _SHA256.fullmatch(self.source_sha256):
            raise ValueError("event source hash must be SHA-256")
        if self.start_offset < 0 or self.end_offset < self.start_offset:
            raise ValueError("invalid event offsets")
        if not self.encoding or not self.adapter_version:
            raise ValueError("encoding and adapter version are required")
        if any(not isinstance(v, int) or v < 0 for v in self.values):
            raise ValueError("event values must be nonnegative integers")


@dataclass(frozen=True)
class EvidenceBatch:
    source_id: str
    split_id: str
    context_key: tuple[int, ...]
    counts: tuple[int, ...]
    total: int
    evidence_origin: str
    memory_fingerprint: str

    def __post_init__(self) -> None:
        if not self.source_id or not self.split_id or not self.evidence_origin:
            raise ValueError("evidence provenance is required")
        if len(self.counts) != 256 or any(c < 0 for c in self.counts):
            raise ValueError("byte continuation counts must contain 256 nonnegative values")
        if self.total != sum(self.counts):
            raise ValueError("evidence total does not match continuation counts")
        if not self.memory_fingerprint:
            raise ValueError("memory fingerprint is required")


class RetrievalIndex(Protocol):
    """Minimal structural interface; implementations may be in-memory or sharded."""
    context_bytes: int

    def query(self, contexts: Sequence[Sequence[int]]) -> tuple[Any, Any]: ...


def canonical_manifest_hash(manifest: AdapterManifest) -> str:
    return hashlib.sha256(manifest.to_json().encode("utf-8")).hexdigest()
