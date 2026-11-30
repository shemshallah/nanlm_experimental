#!/usr/bin/env python3
"""Build an A -> B association stream.

Each episode is

    [A (12 bits)] [B (1 bit)] [gap noise] [A] [B]

so the first A->B association can be used to predict the second B.  The
episodes are concatenated with random gaps.  This is the native analogue of the
standalone persistent-memory task.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def build(bits: int, a_bits: int, gap_max: int, seed: int) -> tuple[bytes, dict]:
    rng = np.random.default_rng(seed)
    pieces = []
    total = 0
    episodes = 0
    payload = 0
    gap_sum = 0
    gap_n = 0
    batch = max(1, min(100_000, bits // ((gap_max + 1) * 40) + 1))
    while total < bits:
        for g in rng.permutation(gap_max + 1):
            g = int(g)
            a = rng.integers(0, 2, (batch, a_bits), dtype=np.uint8)
            b = rng.integers(0, 2, (batch, 1), dtype=np.uint8)
            noise = rng.integers(0, 2, (batch, g), dtype=np.uint8)
            ep = np.concatenate([a, b, noise, a, b], axis=1).reshape(-1)
            pieces.append(ep)
            total += ep.size
            episodes += batch
            payload += ep.size
            gap_sum += g * batch
            gap_n += batch
            if total >= bits:
                break
    out = np.concatenate(pieces)[:bits]
    return np.packbits(out).tobytes(), {
        "bits": bits,
        "episodes": episodes,
        "payload_bits": min(payload, bits),
        "payload_fraction": min(payload, bits) / bits,
        "mean_gap": gap_sum / max(1, gap_n),
        "gap_max": gap_max,
        "a_bits": a_bits,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=256_000_000)
    ap.add_argument("--val-bits", type=int, default=4_194_304)
    ap.add_argument("--a-bits", type=int, default=12)
    ap.add_argument("--gap-max", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/corpora"))
    ap.add_argument("--name", default="retrieval_global64")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, nbits, seed in (
        ("train", args.bits, args.seed),
        ("val", args.val_bits, args.seed + 900_001),
    ):
        packed, stats = build(nbits, args.a_bits, args.gap_max, seed)
        path = args.out_dir / f"{args.name}_{split}.bin"
        path.write_bytes(packed)
        stats.update(
            {
                "name": args.name,
                "split": split,
                "seed": seed,
                "sha256": hashlib.sha256(packed).hexdigest(),
                "bytes": len(packed),
                "task": "assoc_ab",
            }
        )
        (args.out_dir / f"{args.name}_{split}.json").write_text(
            json.dumps(stats, indent=2) + "\n"
        )
        print(json.dumps(stats), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
