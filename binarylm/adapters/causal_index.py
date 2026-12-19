"""Bridge reference and sharded causal byte indexes into adapter contracts."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..causal_residual_retrieval import query_counts
from .contracts import AdapterManifest
from .byte_retrieval import ByteRetrievalAdapter


class CausalByteIndex:
    """Structural RetrievalIndex wrapper around the reference in-memory index."""
    def __init__(self, index: dict):
        self.index = index
        self.context_bytes = int(index["context_bytes"])

    def query(self, contexts: Sequence[Sequence[int]]):
        matrix = np.asarray(contexts, dtype=np.uint8)
        if matrix.size == 0:
            matrix = np.empty((0, self.context_bytes), dtype=np.uint8)
        if matrix.ndim != 2 or matrix.shape[1] != self.context_bytes:
            raise ValueError("contexts have the wrong shape")
        return query_counts(self.index, matrix)


def make_byte_retrieval_adapter(manifest: AdapterManifest, index,
                                memory_fingerprint: str) -> ByteRetrievalAdapter:
    """Bind a manifest to either the reference dict or a sharded query object."""
    if isinstance(index, dict):
        source_hash = index["source_sha256"]
        exclusions = tuple(
            tuple(map(int, pair))
            for pair in np.asarray(index["exclude_ranges"]).reshape(-1, 2)
        )
        query_index = CausalByteIndex(index)
    else:
        metadata = getattr(index, "manifest", None)
        if metadata is None or not callable(getattr(index, "query", None)):
            raise TypeError("index must be a reference index dict or sharded query object")
        source_hash = metadata["source_sha256"]
        exclusions = tuple(tuple(map(int, pair)) for pair in metadata["exclude_ranges"])
        query_index = index
    if manifest.source.source_sha256 != source_hash:
        raise ValueError("adapter source hash does not match retrieval index")
    if manifest.excluded_ranges != exclusions:
        raise ValueError("adapter exclusions do not match retrieval index exclusions")
    return ByteRetrievalAdapter(manifest, query_index, memory_fingerprint)
