#!/usr/bin/env python3
"""Build the v1.1 cumulative layered environment and its validation stream."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from dataclasses import asdict

from binarylm.corpus.cumulative import CUMULATIVE_V2, CumulativeConfig, build_cumulative
from binarylm.corpus.text import build_pools


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("artifacts/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/corpora"))
    ap.add_argument("--pools", type=Path, default=Path("artifacts/corpora/pools.pkl"))
    ap.add_argument("--pools-val", type=Path, default=Path("artifacts/corpora/pools_val.pkl"))
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--bits", type=int, default=10_000_000_000)
    ap.add_argument("--val-bits", type=int, default=67_108_864)
    ap.add_argument("--chunk-bits", type=int, default=16_777_216)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--rebuild-pools", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--v2", action="store_true", help="relational v1.2 mixture (45%% noise, 10%% relational)")
    ap.add_argument("--relational-weight", type=float, default=None,
                    help="override relational block share; noise stays 50%% and other layers scale")
    ap.add_argument("--noise-weight", type=float, default=None,
                    help="override noise block share and rescale the other layers")
    ap.add_argument("--shuffled", action="store_true", help="destroy relationships while preserving type/length statistics")
    ap.add_argument("--name", type=str, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.rebuild_pools or not args.pools.exists():
        print("[pools] building train pools ...", flush=True)
        p = build_pools(args.raw_dir, args.pools, max_chars=250_000_000, bpe_vocab=1024, split="train")
        print("[pools]", json.dumps(p["stats"], indent=2), flush=True)
    if args.rebuild_pools or not args.pools_val.exists():
        print("[pools] building validation pools ...", flush=True)
        p = build_pools(
            args.raw_dir,
            args.pools_val,
            max_chars=80_000_000,
            bpe_vocab=1024,
            split="val",
            seed=29,
        )
        print("[pools-val]", json.dumps(p["stats"], indent=2), flush=True)

    bits = int(args.bits * args.scale)
    block = 131072
    bits = max(block, (bits // block) * block)
    base = CUMULATIVE_V2 if args.v2 else CumulativeConfig()
    cfg = CumulativeConfig(**asdict(base))
    if args.seed is not None:
        cfg.seed = int(args.seed)
    cfg.bits = bits
    if args.noise_weight is not None:
        n = float(args.noise_weight)
        w = dict(cfg.layer_weights)
        old = w.get("noise", 0.0)
        if old >= 1.0:
            raise SystemExit("noise weight cannot be replaced in a pure-noise corpus")
        scale = (1.0 - n) / (1.0 - old)
        for k in w:
            if k != "noise":
                w[k] *= scale
        w["noise"] = n
        cfg.layer_weights = w
    if args.relational_weight is not None:
        r = float(args.relational_weight)
        w = dict(cfg.layer_weights)
        w["noise"] = 0.50
        w["relational"] = r
        others = [k for k in w if k not in ("noise", "relational")]
        other_sum = max(0.0, 0.50 - r)
        base_other = sum(w[k] for k in others)
        for k in others:
            w[k] = w[k] / base_other * other_sum if base_other > 0 else 0.0
        cfg.layer_weights = w
    if args.shuffled:
        cfg.relational_shuffle = True
    if args.name:
        cfg.name = args.name
    cfg.validate()
    print(f"[cum] train {bits / 1e9:.4f}B bits", flush=True)
    train = build_cumulative(
        cfg,
        args.pools,
        args.out_dir,
        split="train",
        bits=bits,
        workers=args.workers,
        chunk_bits=args.chunk_bits,
        verbose=True,
    )
    val_bits = max(cfg.block_bits, (args.val_bits // cfg.block_bits) * cfg.block_bits)
    val_cfg = CumulativeConfig(**asdict(base))
    val_cfg.bits = val_bits
    val_cfg.seed = cfg.seed + 1
    val_cfg.validate()
    print(f"[cum] val {val_bits / 1e6:.1f}M bits", flush=True)
    val = build_cumulative(
        val_cfg,
        args.pools_val,
        args.out_dir,
        split="val",
        bits=val_bits,
        workers=max(1, min(args.workers, 8)),
        chunk_bits=min(args.chunk_bits, val_bits),
        seed=val_cfg.seed,
        verbose=True,
    )
    summary = {
        "train": train,
        "val": val,
        "seconds": time.time() - t0,
    }
    (args.out_dir / f"{cfg.name}_summary.json").write_text(json.dumps(summary, indent=2))
    print("[cum] layer payload fractions:")
    for k, v in train["layer_payload_fraction"].items():
        print(f"  {k:10s} {100 * v:6.2f}% of total bits")
    print(f"[cum] done in {summary['seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
