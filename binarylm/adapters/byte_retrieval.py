"""Byte continuation adapter over a supplied causal retrieval index."""
from __future__ import annotations

from typing import Sequence

from .contracts import AdapterManifest, EvidenceBatch, RetrievalIndex


class ByteRetrievalAdapter:
    """A thin, provenance-preserving adapter; it does not own a learner.

    The index is injected so this adapter can wrap the reference in-memory
    implementation or a future lazy/sharded implementation without coupling
    the contract package to NumPy, PyTorch, or a storage backend.
    """

    def __init__(self, manifest: AdapterManifest, index: RetrievalIndex,
                 memory_fingerprint: str):
        if manifest.modality != "byte":
            raise ValueError("ByteRetrievalAdapter requires modality='byte'")
        if not memory_fingerprint:
            raise ValueError("memory_fingerprint is required")
        if not 1 <= int(index.context_bytes) <= 6:
            raise ValueError("index context_bytes must be in [1, 6]")
        self.manifest = manifest
        self.index = index
        self.memory_fingerprint = memory_fingerprint

    def retrieve(self, contexts: Sequence[Sequence[int]]) -> tuple[EvidenceBatch, ...]:
        rows = tuple(tuple(int(v) for v in row) for row in contexts)
        width = int(self.index.context_bytes)
        if any(len(row) != width or any(v < 0 or v > 255 for v in row) for row in rows):
            raise ValueError("each context must contain context_bytes values in [0,255]")
        counts, totals = self.index.query(rows)
        if len(counts) != len(rows) or len(totals) != len(rows):
            raise ValueError("retrieval index returned a mismatched batch length")
        result = []
        for context, row, total in zip(rows, counts, totals):
            if len(row) != 256:
                raise ValueError("retrieval index rows must contain 256 byte counts")
            values = tuple(int(v) for v in row)
            if any(v < 0 for v in values) or int(total) != sum(values):
                raise ValueError("retrieval index returned invalid counts or totals")
            result.append(EvidenceBatch(
                source_id=self.manifest.source.source_id,
                split_id=self.manifest.source.split_id,
                context_key=context,
                counts=values,
                total=int(total),
                evidence_origin="causal_exact_context",
                memory_fingerprint=self.memory_fingerprint,
            ))
        return tuple(result)
