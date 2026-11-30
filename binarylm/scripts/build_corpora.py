#!/usr/bin/env python3
"""Fetch pools and build all phase corpora.

Typical molab run:
    python scripts/build_corpora.py --workers 20

Smoke test:
    python scripts/build_corpora.py --workers 2 --scale 0.002 --val-bits 1048576
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from binarylm.corpus.build import PHASES, build_phase, phases_by_name
from binarylm.corpus.text import build_pools


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("artifacts/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/corpora"))
    ap.add_argument("--pools", type=Path, default=Path("artifacts/corpora/pools.pkl"))
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--phases", default="all")
    ap.add_argument("--scale", type=float, default=1.0, help="scale phase training bits")
    ap.add_argument("--val-bits", type=int, default=16_777_216)
    ap.add_argument("--chunk-bits", type=int, default=8_388_608)
    ap.add_argument("--rebuild-pools", action="store_true")
    ap.add_argument("--pools-max-chars", type=int, default=250_000_000)
    ap.add_argument("--pools-bpe-vocab", type=int, default=1024)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.rebuild_pools or not args.pools.exists():
        print("[pools] building word/subword/sentence pools ...", flush=True)
        pools = build_pools(
            args.raw_dir,
            args.pools,
            max_chars=args.pools_max_chars,
            bpe_vocab=args.pools_bpe_vocab,
        )
        print("[pools]", json.dumps(pools["stats"], indent=2), flush=True)
    else:
        print(f"[pools] using {args.pools}", flush=True)

    names = [p.name for p in PHASES] if args.phases == "all" else [n.strip() for n in args.phases.split(",")]
    table = phases_by_name()
    summary = {"phases": {}, "seconds": 0.0}
    for name in names:
        phase = table[name]
        bits = int(phase.bits * args.scale)
        bits = max(phase.block_bits, (bits // phase.block_bits) * phase.block_bits)
        print(f"[build] {name}: {bits / 1e9:.4f}B bits", flush=True)
        tr = build_phase(
            phase,
            args.pools,
            args.out_dir,
            split="train",
            bits=bits,
            workers=args.workers,
            chunk_bits=args.chunk_bits,
            verbose=True,
        )
        val_bits = max(phase.block_bits, (args.val_bits // phase.block_bits) * phase.block_bits)
        va = build_phase(
            phase,
            args.pools,
            args.out_dir,
            split="val",
            bits=val_bits,
            workers=max(1, min(args.workers, 8)),
            chunk_bits=min(args.chunk_bits, val_bits),
            seed=phase.seed + 900_001,
            verbose=True,
        )
        summary["phases"][name] = {"train": tr, "val": va}

    summary["seconds"] = time.time() - t0
    (args.out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[build] done in {summary['seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
