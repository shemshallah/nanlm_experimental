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
    out = rng.integers(0, 2, bits, dtype=np.uint8)
    pos = 0
    episodes = 0
    payload = 0
    gaps = []
    while True:
        gap = int(rng.integers(0, gap_max + 1))
        piece_len = a_bits + 1 + gap + a_bits + 1
        if pos + piece_len > bits:
            break
        a = rng.integers(0, 2, a_bits, dtype=np.uint8)
        b = rng.integers(0, 2, 1, dtype=np.uint8)
        noise = rng.integers(0, 2, gap, dtype=np.uint8)
        piece = np.concatenate([a, b, noise, a, b])
        out[pos : pos + piece.size] = piece
        pos += piece.size
        episodes += 1
        payload += piece.size
        gaps.append(gap)
    return np.packbits(out).tobytes(), {
        "bits": bits,
        "episodes": episodes,
        "payload_bits": payload,
        "payload_fraction": payload / bits,
        "mean_gap": float(np.mean(gaps)) if gaps else 0.0,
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
