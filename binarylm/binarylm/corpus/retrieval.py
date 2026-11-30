"""Synthetic retrieval curriculum.

The v1.3 probe showed no retrieval of a 64-bit motif across 32k noise bits.
This builder starts much smaller: 8-bit and 16-bit motifs, short gaps, many
repetitions, and a large fraction of pure noise.  The learner still sees raw
bits and the objective is still next-bit prediction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .build import PhaseConfig


@dataclass
class RetrievalConfig:
    name: str = "retrieval_v1"
    bits: int = 1_000_000_000
    block_bits: int = 8192
    seed: int = 4242
    motif_bits: tuple[int, ...] = (8, 16)
    motif_set_size: int = 256
    gap_max: int = 64
    short_gap_share: float = 0.60
    medium_gap_share: float = 0.30
    repetitions: tuple[int, int] = (2, 4)
    noise_block_share: float = 0.50
    motif_seed: int = 12_345

    def validate(self) -> None:
        if self.bits % 8:
            raise ValueError("bits must be divisible by 8")
        if self.block_bits % 8:
            raise ValueError("block_bits must be divisible by 8")
        if not self.motif_bits:
            raise ValueError("motif_bits must be non-empty")
        total = self.short_gap_share + self.medium_gap_share
        if total > 1.0:
            raise ValueError("gap shares must sum to <= 1")


RETRIEVAL_PHASE = PhaseConfig(
    name="retrieval_v1",
    bits=1_000_000_000,
    block_bits=8192,
    batch_lanes=4096,
    window_bits=64,
    seed=4242,
    unit_weights={"noise": 1.0},
)

RETRIEVAL_EASY_PHASE = PhaseConfig(
    name="retrieval_easy",
    bits=1_000_000_000,
    block_bits=128,
    batch_lanes=4096,
    window_bits=64,
    seed=4343,
    unit_weights={"noise": 1.0},
)

RETRIEVAL_EASY64_PHASE = PhaseConfig(
    name="retrieval_easy64",
    bits=1_000_000_000,
    block_bits=128,
    batch_lanes=4096,
    window_bits=64,
    seed=4444,
    unit_weights={"noise": 1.0},
)

RETRIEVAL_GLOBAL64_PHASE = PhaseConfig(
    name="retrieval_global64",
    bits=1_000_000_000,
    block_bits=128,
    batch_lanes=4096,
    window_bits=64,
    seed=4545,
    unit_weights={"noise": 1.0},
)


def _motif_set(rng: np.random.Generator, cfg: RetrievalConfig) -> dict[int, np.ndarray]:
    out = {}
    for m in cfg.motif_bits:
        count = min(cfg.motif_set_size, 1 << m)
        if m <= 8:
            vals = rng.choice(1 << m, size=count, replace=False)
            out[m] = np.stack([
                np.unpackbits(np.array([v], dtype=np.uint8))[8 - m:] for v in vals
            ]).astype(np.uint8)
        else:
            out[m] = rng.integers(0, 2, (count, m), dtype=np.uint8)
    return out


def _gap(rng: np.random.Generator, cfg: RetrievalConfig) -> int:
    r = rng.random()
    if r < cfg.short_gap_share:
        g = int(rng.integers(0, 9))
    elif r < cfg.short_gap_share + cfg.medium_gap_share:
        g = int(rng.integers(8, 33))
    else:
        lo = min(32, cfg.gap_max)
        g = int(rng.integers(lo, cfg.gap_max + 1)) if cfg.gap_max >= lo else 0
    return min(g, cfg.gap_max)


def build_retrieval_chunk(
    nbits: int,
    cfg: RetrievalConfig,
    motifs: dict[int, np.ndarray],
    seed: int,
) -> tuple[bytes, dict]:
    rng = np.random.default_rng(seed)
    if nbits % cfg.block_bits:
        raise ValueError("chunk must be a multiple of block_bits")
    out = rng.integers(0, 2, nbits, dtype=np.uint8)
    nblocks = nbits // cfg.block_bits
    episodes = 0
    payload = 0
    gap_sum = 0
    gap_n = 0
    motif_counts = {m: 0 for m in cfg.motif_bits}
    for b in range(nblocks):
        if rng.random() < cfg.noise_block_share:
            continue
        block = out[b * cfg.block_bits : (b + 1) * cfg.block_bits]
        m = int(rng.choice(cfg.motif_bits))
        motif = motifs[m][int(rng.integers(len(motifs[m])))]
        reps = int(rng.integers(cfg.repetitions[0], cfg.repetitions[1] + 1))
        parts = [motif]
        for _ in range(reps - 1):
            g = _gap(rng, cfg)
            parts.append(rng.integers(0, 2, g, dtype=np.uint8))
            parts.append(motif)
            gap_sum += g
            gap_n += 1
        piece = np.concatenate(parts)
        if piece.size >= cfg.block_bits:
            piece = piece[: cfg.block_bits]
        start = int(rng.integers(0, cfg.block_bits - piece.size + 1))
        block[start : start + piece.size] = piece
        episodes += 1
        payload += motif.size * reps
        motif_counts[m] += 1
    packed = np.packbits(out).tobytes()
    stats = {
        "bits": nbits,
        "blocks": nblocks,
        "episodes": episodes,
        "payload_bits": payload,
        "payload_fraction": payload / max(1, nbits),
        "gap_sum": gap_sum,
        "gap_n": gap_n,
        "mean_gap": gap_sum / max(1, gap_n),
        "motif_counts": motif_counts,
    }
    return packed, stats


_CWORKER: dict = {}


def _init_worker(cfg: dict, motifs: dict[int, np.ndarray]) -> None:
    _CWORKER["cfg"] = RetrievalConfig(**cfg)
    _CWORKER["motifs"] = motifs


def _worker(args):
    idx, nbits, seed = args
    packed, stats = build_retrieval_chunk(
        nbits, _CWORKER["cfg"], _CWORKER["motifs"], seed
    )
    stats["chunk_index"] = idx
    return idx, packed, stats


def build_retrieval(
    cfg: RetrievalConfig,
    out_dir: Path,
    *,
    split: str = "train",
    bits: int | None = None,
    workers: int = 1,
    chunk_bits: int = 16_777_216,
    seed: int | None = None,
    verbose: bool = True,
) -> dict:
    cfg = RetrievalConfig(**asdict(cfg))
    cfg.bits = bits if bits is not None else cfg.bits
    cfg.bits = (cfg.bits // cfg.block_bits) * cfg.block_bits
    if cfg.bits == 0:
        raise ValueError("bits must be at least one block")
    cfg.validate()
    seed = cfg.seed if seed is None else seed
    chunk_bits = min(chunk_bits, cfg.bits)
    chunk_bits = (chunk_bits // cfg.block_bits) * cfg.block_bits
    if chunk_bits == 0:
        chunk_bits = cfg.block_bits
    tasks = []
    for i in range(math.ceil(cfg.bits / chunk_bits)):
        size = min(chunk_bits, cfg.bits - i * chunk_bits)
        if size > 0:
            tasks.append((i, size, seed + i * 1_000_003))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{cfg.name}_{split}.bin"
    tmp = out_path.with_suffix(".bin.tmp")
    stats_path = out_dir / f"{cfg.name}_{split}.json"
    t0 = time.time()
    motif_rng = np.random.default_rng(cfg.motif_seed)
    motifs = _motif_set(motif_rng, cfg)
    _init_worker(asdict(cfg), motifs)
    agg = {
        "name": cfg.name,
        "split": split,
        "bits": cfg.bits,
        "seed": seed,
        "config": asdict(cfg),
        "episodes": 0,
        "payload_bits": 0,
        "gap_sum": 0.0,
        "gap_n": 0,
        "motif_counts": {str(m): 0 for m in cfg.motif_bits},
        "motif_seed": cfg.motif_seed,
        "motif_set": {
            str(m): (
                [int(v) for v in motifs[m].dot(1 << np.arange(m - 1, -1, -1))]
                if m <= 8
                else motifs[m].astype(int).tolist()
            )
            for m in cfg.motif_bits
        },
    }
    sha = hashlib.sha256()
    with tmp.open("wb") as f:
        if workers <= 1:
            for args in tasks:
                _, packed, stats = _worker(args)
                f.write(packed)
                sha.update(packed)
                for k in ("episodes", "payload_bits", "gap_sum", "gap_n"):
                    agg[k] += stats[k]
                for k, v in stats["motif_counts"].items():
                    agg["motif_counts"][str(k)] = agg["motif_counts"].get(str(k), 0) + v
        else:
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=workers) as pool:
                for _, packed, stats in pool.imap(_worker, tasks, chunksize=1):
                    f.write(packed)
                    sha.update(packed)
                    for k in ("episodes", "payload_bits", "gap_sum", "gap_n"):
                        agg[k] += stats[k]
                    for k, v in stats["motif_counts"].items():
                        agg["motif_counts"][str(k)] = agg["motif_counts"].get(str(k), 0) + v
    tmp.replace(out_path)
    elapsed = time.time() - t0
    agg.update(
        {
            "sha256": sha.hexdigest(),
            "bytes": out_path.stat().st_size,
            "seconds": round(elapsed, 2),
            "bits_per_second": cfg.bits / max(elapsed, 1e-9),
            "payload_fraction": agg["payload_bits"] / max(1, cfg.bits),
            "mean_gap": agg["gap_sum"] / max(1, agg["gap_n"]),
        }
    )
    stats_path.write_text(json.dumps(agg, indent=2))
    if verbose:
        print(
            f"[retrieval] {cfg.name}/{split}: {cfg.bits / 1e9:.3f}B bits, "
            f"{agg['episodes']} episodes, payload={100 * agg['payload_fraction']:.2f}%, "
            f"{elapsed:.1f}s",
            flush=True,
        )
    return agg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/corpora"))
    ap.add_argument("--name", default="retrieval_v1")
    ap.add_argument("--bits", type=int, default=1_000_000_000)
    ap.add_argument("--val-bits", type=int, default=4_194_304)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--gap-max", type=int, default=64)
    ap.add_argument("--motif-bits", default="8,16")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--block-bits", type=int, default=8192)
    ap.add_argument("--noise-block-share", type=float, default=0.50)
    ap.add_argument("--short-gap-share", type=float, default=0.60)
    ap.add_argument("--medium-gap-share", type=float, default=0.30)
    ap.add_argument("--motif-set-size", type=int, default=256)
    ap.add_argument("--motif-seed", type=int, default=12345)
    args = ap.parse_args(argv)
    motif_bits = tuple(int(x) for x in args.motif_bits.split(",") if x)
    cfg = RetrievalConfig(
        name=args.name, bits=args.bits, motif_bits=motif_bits,
        gap_max=args.gap_max, seed=args.seed,
        block_bits=args.block_bits, noise_block_share=args.noise_block_share,
        short_gap_share=args.short_gap_share,
        medium_gap_share=args.medium_gap_share,
        motif_set_size=args.motif_set_size,
        motif_seed=args.motif_seed,
    )
    cfg.validate()
    train = build_retrieval(cfg, args.out_dir, split="train", workers=args.workers)
    val = build_retrieval(
        cfg, args.out_dir, split="val", bits=args.val_bits,
        workers=max(1, min(args.workers, 8)), chunk_bits=min(16_777_216, args.val_bits),
        seed=args.seed + 900_001,
    )
    (args.out_dir / f"{args.name}_summary.json").write_text(
        json.dumps({"train": train, "val": val}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
