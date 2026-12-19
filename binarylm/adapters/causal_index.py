"""Bridge the causal retrieval reference index into the universal adapter contract."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..causal_residual_retrieval import query_counts
from .contracts import AdapterManifest
from .byte_retrieval import ByteRetrievalAdapter


class CausalByteIndex:
    """Structural RetrievalIndex wrapper around PR #15's validated index dict."""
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


def make_byte_retrieval_adapter(manifest: AdapterManifest, index: dict,
                                memory_fingerprint: str) -> ByteRetrievalAdapter:
    if manifest.source.source_sha256 != index["source_sha256"]:
        raise ValueError("adapter source hash does not match retrieval index")
    if manifest.excluded_ranges != tuple(
        tuple(map(int, pair)) for pair in np.asarray(index["exclude_ranges"]).reshape(-1, 2)
    ):
        raise ValueError("adapter exclusions do not match retrieval index exclusions")
    return ByteRetrievalAdapter(manifest, CausalByteIndex(index), memory_fingerprint)
