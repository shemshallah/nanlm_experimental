"""Disk-sharded exact causal byte index with lazy mmap queries.

Shard routing uses the first byte of the context. Build writes one temporary
record stream per shard, aggregates one shard at a time, and publishes an
immutable directory only after all shard files and checksums are complete.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

from ..causal_residual_retrieval import _normalize_exclusions, sha256_file

FORMAT = "nan-causal-byte-shards-v1"


def _file_hash(path: Path) -> str:
    return sha256_file(path)


def build_sharded_index(data_path: str | Path, output_dir: str | Path, *,
                        context_bytes: int = 4, stride: int = 4,
                        exclude_ranges=(), chunk_records: int = 1_000_000,
                        overwrite: bool = False) -> dict:
    """Build an exact 256-way disk index without concatenating global arrays."""
    source = Path(data_path)
    destination = Path(output_dir)
    if not source.is_file():
        raise FileNotFoundError(source)
    if not 1 <= context_bytes <= 6 or stride < 1 or chunk_records < 1:
        raise ValueError("invalid context_bytes, stride, or chunk_records")
    exclusions = _normalize_exclusions(exclude_ranges)
    size = source.stat().st_size
    for lo, hi in exclusions:
        if hi > size:
            raise ValueError("exclusion extends beyond source")
    if destination.exists() and not overwrite:
        raise FileExistsError(destination)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nan-shards-", dir=destination.parent) as tmp:
        work = Path(tmp)
        raw_dir = work / "raw"
        shard_dir = work / "shards"
        raw_dir.mkdir()
        shard_dir.mkdir()
        raw_paths = [raw_dir / f"{i:03d}.bin" for i in range(256)]
        x = np.memmap(source, mode="r", dtype=np.uint8)
        n = size - context_bytes
        if n <= 0:
            raise ValueError("source is too short for the context width")
        for first in range(0, n, chunk_records):
            last = min(n, first + chunk_records)
            starts = np.arange(first, last, dtype=np.int64)
            if stride != 1:
                starts = starts[(starts % stride) == 0]
            if exclusions:
                keep = np.ones(starts.size, dtype=bool)
                record_end = starts + context_bytes + 1
                for lo, hi in exclusions:
                    keep &= (starts >= hi) | (record_end <= lo)
                starts = starts[keep]
            if not starts.size:
                continue
            packed = np.zeros(starts.size, dtype=np.uint64)
            for j in range(context_bytes):
                packed = (packed << np.uint64(8)) | x[starts + j].astype(np.uint64)
            packed = (packed << np.uint64(8)) | x[starts + context_bytes].astype(np.uint64)
            shard_ids = (packed >> np.uint64(8 * context_bytes)).astype(np.uint8)
            for shard_id in np.unique(shard_ids):
                selected = packed[shard_ids == shard_id]
                with raw_paths[int(shard_id)].open("ab") as stream:
                    selected.tofile(stream)
        del x

        shard_meta = []
        total_records = 0
        total_unique = 0
        for shard_id, raw_path in enumerate(raw_paths):
            out = shard_dir / f"shard-{shard_id:03d}"
            out.mkdir()
            if raw_path.exists():
                records = np.fromfile(raw_path, dtype=np.uint64)
                keys, counts = np.unique(records, return_counts=True)
                if counts.size and int(counts.max()) > np.iinfo(np.uint32).max:
                    raise OverflowError("a continuation count exceeds uint32")
            else:
                keys = np.empty(0, dtype=np.uint64)
                counts = np.empty(0, dtype=np.uint32)
            key_path, count_path = out / "keys.npy", out / "counts.npy"
            np.save(key_path, keys.astype(np.uint64, copy=False), allow_pickle=False)
            np.save(count_path, counts.astype(np.uint32, copy=False), allow_pickle=False)
            total_records += int(counts.sum(dtype=np.uint64))
            total_unique += int(keys.size)
            shard_meta.append({
                "shard_id": shard_id, "unique_pairs": int(keys.size),
                "records": int(counts.sum(dtype=np.uint64)),
                "keys_sha256": _file_hash(key_path),
                "counts_sha256": _file_hash(count_path),
            })
        manifest = {
            "format": FORMAT, "source_sha256": sha256_file(source),
            "source_bytes": size, "context_bytes": context_bytes, "stride": stride,
            "exclude_ranges": [list(x) for x in exclusions],
            "total_records": total_records, "total_unique_pairs": total_unique,
            "shards": shard_meta,
        }
        manifest_path = shard_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        # Publish a complete generation atomically and restore the previous one on failure.
        backup = work / "previous-generation"
        had_previous = destination.exists()
        if had_previous:
            os.replace(destination, backup)
        try:
            os.replace(shard_dir, destination)
        except Exception:
            if had_previous and backup.exists():
                os.replace(backup, destination)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    return manifest


class ShardedCausalByteIndex:
    """Lazy per-shard mmap lookup implementing the adapter RetrievalIndex API."""
    def __init__(self, directory: str | Path, *, verify_hashes: bool = True):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest.get("format") != FORMAT:
            raise ValueError("unsupported sharded index format")
        self.context_bytes = int(self.manifest["context_bytes"])
        if not 1 <= self.context_bytes <= 6 or len(self.manifest["shards"]) != 256:
            raise ValueError("invalid sharded index manifest")
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if verify_hashes:
            for item in self.manifest["shards"]:
                sid = int(item["shard_id"])
                root = self.directory / f"shard-{sid:03d}"
                if _file_hash(root / "keys.npy") != item["keys_sha256"]:
                    raise ValueError(f"key shard {sid} checksum mismatch")
                if _file_hash(root / "counts.npy") != item["counts_sha256"]:
                    raise ValueError(f"count shard {sid} checksum mismatch")

    def _load(self, shard_id: int):
        if shard_id not in self._cache:
            root = self.directory / f"shard-{shard_id:03d}"
            keys = np.load(root / "keys.npy", mmap_mode="r", allow_pickle=False)
            counts = np.load(root / "counts.npy", mmap_mode="r", allow_pickle=False)
            if keys.ndim != 1 or counts.shape != keys.shape:
                raise ValueError(f"corrupt shard {shard_id}")
            if keys.size > 1 and np.any(keys[1:] <= keys[:-1]):
                raise ValueError(f"unsorted shard {shard_id}")
            self._cache[shard_id] = (keys, counts)
        return self._cache[shard_id]

    def query(self, contexts: Sequence[Sequence[int]]):
        ctx = np.asarray(contexts, dtype=np.uint8)
        if ctx.size == 0:
            ctx = np.empty((0, self.context_bytes), dtype=np.uint8)
        if ctx.ndim != 2 or ctx.shape[1] != self.context_bytes:
            raise ValueError("contexts have wrong shape")
        out = np.zeros((len(ctx), 256), dtype=np.float32)
        totals = np.zeros(len(ctx), dtype=np.uint64)
        packed = np.zeros(len(ctx), dtype=np.uint64)
        for j in range(self.context_bytes):
            packed = (packed << np.uint64(8)) | ctx[:, j].astype(np.uint64)
        shard_ids = ctx[:, 0]
        for sid in np.unique(shard_ids):
            rows = np.flatnonzero(shard_ids == sid)
            keys, counts = self._load(int(sid))
            lo = packed[rows] << np.uint64(8)
            left = np.searchsorted(keys, lo, side="left")
            right = np.searchsorted(keys, lo + np.uint64(255), side="right")
            for row, a, b in zip(rows, left, right):
                if a == b:
                    continue
                suffix = (keys[a:b] & np.uint64(255)).astype(np.int64)
                out[row, suffix] = counts[a:b].astype(np.float32)
                totals[row] = np.sum(counts[a:b], dtype=np.uint64)
        return out, totals
