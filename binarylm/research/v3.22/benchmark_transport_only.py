"""Matched CPU retrieval benchmark for standard and repaired transport."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from transport365 import Transport


def run_once(transport, bits, start_byte: int, chunk_bytes: int, repaired: bool):
    state = None
    outputs = []
    for offset in range(0, bits.shape[1], chunk_bytes * 8):
        block = bits[:, offset:offset + chunk_bytes * 8]
        if repaired:
            features, state = transport.read_disjoint(
                block, state, before=np.asarray([start_byte], dtype=np.int64),
                seed_history=(state is None),
            )
        else:
            features, state = transport.read(block, state)
        outputs.append(features)
    return torch.cat(outputs, dim=1)


def measure(transport, bits, start_byte, chunk_bytes, warmups, repeats, repaired):
    for _ in range(warmups):
        run_once(transport, bits, start_byte, chunk_bytes, repaired)
    samples = []
    checksum = 0.0
    for _ in range(repeats):
        begin = time.perf_counter()
        result = run_once(transport, bits, start_byte, chunk_bytes, repaired)
        samples.append(time.perf_counter() - begin)
        checksum += float(result[..., 0].mean())
    median = float(np.median(samples))
    byte_count = bits.shape[1] // 8
    return {
        "seconds_samples": samples,
        "seconds_median": median,
        "query_bytes": byte_count,
        "bytes_per_second": byte_count / max(median, 1e-12),
        "queries_per_second": byte_count / max(median, 1e-12),
        "checksum": checksum / repeats,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", required=True)
    p.add_argument("--start-byte", type=int, default=65536)
    p.add_argument("--bytes", type=int, default=16384)
    p.add_argument("--chunk-bytes", type=int, default=4096)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--cache")
    a = p.parse_args()
    raw = np.memmap(a.raw, dtype=np.uint8, mode="r")
    assert 8 < len(raw) and a.start_byte >= 64
    assert a.start_byte + a.bytes <= len(raw)
    query = np.asarray(raw[a.start_byte:a.start_byte + a.bytes], dtype=np.uint8)
    bits = torch.from_numpy(np.unpackbits(query)[None, :].copy()).long()
    digest = hashlib.sha256()
    with Path(a.raw).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    begin = time.perf_counter()
    transport = Transport(raw, cache_dir=a.cache, cache_key=digest.hexdigest())
    build_seconds = time.perf_counter() - begin
    # Compile both Numba paths outside the timed region.
    legacy = measure(transport, bits[:, :min(bits.shape[1], 1024)],
                     a.start_byte, min(a.chunk_bytes, 128), 1, 1, False)
    repaired = measure(transport, bits[:, :min(bits.shape[1], 1024)],
                       a.start_byte, min(a.chunk_bytes, 128), 1, 1, True)
    legacy = measure(transport, bits, a.start_byte, a.chunk_bytes,
                     a.warmups, a.repeats, False)
    repaired = measure(transport, bits, a.start_byte, a.chunk_bytes,
                       a.warmups, a.repeats, True)
    print(json.dumps({
        "raw_bytes": len(raw),
        "start_byte": a.start_byte,
        "query_bytes": a.bytes,
        "chunk_bytes": a.chunk_bytes,
        "index_build_seconds": build_seconds,
        "cache_hit": transport.cache_hit,
        "legacy_standard": legacy,
        "repaired_past_only": repaired,
        "repaired_speedup_over_legacy": (
            legacy["seconds_median"] / max(repaired["seconds_median"], 1e-12)
        ),
        "note": "Retrieval-only CPU benchmark; not BPB or end-to-end trainer throughput.",
    }, indent=2))


if __name__ == "__main__":
    main()
