"""Cumulative, layered binary environment.

This is the v1.1 environment requested by the developmental assessment.  It
does not replace one phase with another.  Every block is assigned to one of
eight layers, and all layers are present throughout the run:

    noise 50%, abstract binary patterns 5%, recurring compositions 5%,
    subwords 5%, wordlists 5%, phrases 5%, sentences 10%, paragraphs 15%.

The recurring layer plants a motif, a random gap drawn from one of five
progressively longer bands, and the motif again (optionally with a few flipped
bits).  That is the long-duration memory pressure: the observations on either
side of the gap are statistically dependent, unlike pure noise.

No labels, delimiters, token IDs, or bank assignments reach the learner.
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
from typing import Iterable

import numpy as np

from .build import (
    PhaseConfig,
    _gap,
    _init_worker,
    _part_bits,
    _pick_sentence,
    _pick_paragraph,
    _sample_unit,
    _split_sentences,
    _word_bits,
    _WORKER,
)
from .text import encode_bits, load_pools, pack_bits

LAYER_NAMES = (
    "noise",
    "abstract",
    "recurring",
    "relational",
    "subword",
    "word",
    "phrase",
    "sentence",
    "paragraph",
)

DEFAULT_LAYER_WEIGHTS = {
    "noise": 0.50,
    "abstract": 0.05,
    "recurring": 0.05,
    "subword": 0.05,
    "word": 0.05,
    "phrase": 0.05,
    "sentence": 0.10,
    "paragraph": 0.15,
}

# v1.2: spend more of the sensorium on relationships that span noise, and
# keep every other layer present.  The relational layer is 10% of blocks.
DEFAULT_LAYER_WEIGHTS_V2 = {
    "noise": 0.45,
    "abstract": 0.05,
    "relational": 0.10,
    "subword": 0.05,
    "word": 0.05,
    "phrase": 0.05,
    "sentence": 0.10,
    "paragraph": 0.15,
}

DEFAULT_BANDS = (
    (32, 128),
    (128, 512),
    (512, 2048),
    (2048, 8192),
    (8192, 32768),
)


@dataclass
class CumulativeConfig:
    name: str = "cumulative_v1"
    bits: int = 10_000_000_000
    block_bits: int = 131072  # 16 KiB; fits paragraphs and 32k gaps
    seed: int = 777
    layer_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_LAYER_WEIGHTS))
    gap_mean: float = 32.0
    gap_min: int = 1
    gap_max: int = 4096
    long_gap_prob: float = 0.04
    long_gap_max: int = 16384
    recurring_motif_min: int = 32
    recurring_motif_max: int = 256
    recurring_min_reps: int = 2
    recurring_max_reps: int = 4
    recurring_mutation_prob: float = 0.20
    recurring_band_weights: tuple[float, ...] = (0.30, 0.25, 0.20, 0.15, 0.10)
    long_range_bands: tuple[tuple[int, int], ...] = DEFAULT_BANDS
    relational_shuffle: bool = False

    def validate(self) -> None:
        if self.bits % 8:
            raise ValueError("bits must be divisible by 8")
        if self.block_bits % 8:
            raise ValueError("block_bits must be divisible by 8")
        total = sum(self.layer_weights.values())
        if total <= 0:
            raise ValueError("layer_weights must be positive")
        self.layer_weights = {k: v / total for k, v in self.layer_weights.items()}
        required = {
            "noise", "abstract", "subword", "word",
            "phrase", "sentence", "paragraph",
        }
        missing = required - set(self.layer_weights)
        if not ({"recurring", "relational"} & set(self.layer_weights)):
            missing.add("recurring_or_relational")
        if missing:
            raise ValueError(f"missing layer weights: {sorted(missing)}")
        if len(self.recurring_band_weights) != len(self.long_range_bands):
            raise ValueError("band weights and bands must have the same length")


# A PhaseConfig for the trainer / scheduler.  The corpus builder uses the
# CumulativeConfig above; this object only tells the trainer the total bits and
# the default geometry.
CUMULATIVE_PHASE = PhaseConfig(
    name="cumulative_v1",
    bits=10_000_000_000,
    block_bits=131072,
    batch_lanes=6144,
    window_bits=2048,
    seed=777,
    unit_weights={"noise": 1.0},
)

CUMULATIVE_V2 = CumulativeConfig(
    name="cumulative_v2",
    bits=10_000_000_000,
    block_bits=131072,
    seed=888,
    layer_weights=dict(DEFAULT_LAYER_WEIGHTS_V2),
    recurring_motif_min=64,
    recurring_motif_max=512,
    recurring_min_reps=2,
    recurring_max_reps=3,
)

CUMULATIVE_V2_PHASE = PhaseConfig(
    name="cumulative_v2",
    bits=10_000_000_000,
    block_bits=131072,
    batch_lanes=6144,
    window_bits=2048,
    seed=888,
    unit_weights={"noise": 1.0},
)

CUMULATIVE_VARIANTS = {
    name: PhaseConfig(
        name=name,
        bits=1_000_000_000,
        block_bits=131072,
        batch_lanes=4096,
        window_bits=128,
        seed=900 + i,
        unit_weights={"noise": 1.0},
    )
    for i, name in enumerate(("cum_a", "cum_b", "cum_c", "cum_b_shuf"))
}


# ----------------------------------------------------------------------
# per-layer unit configurations
# ----------------------------------------------------------------------
def _layer_phases() -> dict[str, PhaseConfig]:
    return {
        "abstract": PhaseConfig(
            name="layer_abstract",
            bits=1,
            block_bits=131072,
            gap_mean=8,
            gap_min=1,
            gap_max=128,
            long_gap_prob=0.01,
            long_gap_max=512,
            inner_gap_mean=4,
            inner_gap_max=16,
            unit_weights={
                "letter_space": 0.25,
                "letter": 0.15,
                "space": 0.05,
                "byte_pattern": 0.35,
                "short_letters": 0.20,
            },
        ),
        "subword": PhaseConfig(
            name="layer_subword",
            bits=1,
            block_bits=131072,
            gap_mean=10,
            gap_min=1,
            gap_max=256,
            long_gap_prob=0.02,
            long_gap_max=1024,
            inner_gap_mean=5,
            inner_gap_max=32,
            unit_weights={"subword": 0.50, "components_word": 0.50},
        ),
        "word": PhaseConfig(
            name="layer_word",
            bits=1,
            block_bits=131072,
            gap_mean=12,
            gap_min=1,
            gap_max=256,
            long_gap_prob=0.02,
            long_gap_max=1024,
            inner_gap_mean=6,
            inner_gap_max=48,
            unit_weights={"word": 0.70, "word_prefix": 0.15, "space": 0.15},
        ),
        "phrase": PhaseConfig(
            name="layer_phrase",
            bits=1,
            block_bits=131072,
            gap_mean=16,
            gap_min=1,
            gap_max=512,
            long_gap_prob=0.03,
            long_gap_max=2048,
            inner_gap_mean=8,
            inner_gap_max=64,
            unit_weights={"phrase": 0.65, "word": 0.35},
        ),
        "sentence": PhaseConfig(
            name="layer_sentence",
            bits=1,
            block_bits=131072,
            gap_mean=32,
            gap_min=1,
            gap_max=1024,
            long_gap_prob=0.03,
            long_gap_max=4096,
            inner_gap_mean=12,
            inner_gap_max=128,
            unit_weights={"sentence": 0.50, "sentence_components": 0.50},
        ),
        "paragraph": PhaseConfig(
            name="layer_paragraph",
            bits=1,
            block_bits=131072,
            gap_mean=64,
            gap_min=1,
            gap_max=2048,
            long_gap_prob=0.05,
            long_gap_max=8192,
            inner_gap_mean=24,
            inner_gap_max=256,
            unit_weights={"paragraph": 0.50, "paragraph_sentences": 0.50},
        ),
    }


_CWORKER: dict = {}


def _init_cumulative_worker(pools_path: str, cfg: dict) -> None:
    c = CumulativeConfig(**cfg)
    c.validate()
    _CWORKER["cfg"] = c
    _init_worker(pools_path, asdict(CUMULATIVE_PHASE))
    _CWORKER["layers"] = _layer_phases()
    _CWORKER["band_cum"] = np.cumsum(np.array(c.recurring_band_weights, dtype=np.float64))
    _CWORKER["band_cum"][-1] = 1.0


def _pick_band(rng: np.random.Generator) -> int:
    return int(np.searchsorted(_CWORKER["band_cum"], rng.random()))


def _motif_bits(rng: np.random.Generator, cfg: CumulativeConfig, pools: dict) -> np.ndarray:
    n = int(rng.integers(cfg.recurring_motif_min, cfg.recurring_motif_max + 1))
    if rng.random() < 0.45:
        return rng.integers(0, 2, n, dtype=np.uint8)
    # Half of the recurring motifs are linguistic, so the same word or subword
    # must survive the gap; the other half are abstract bit patterns.
    if rng.random() < 0.60:
        word = pools["words"][int(rng.integers(len(pools["words"])))]
        bits = _word_bits(word, pools, _WORKER["cache"])
    elif pools.get("subwords"):
        sub = pools["subwords"][int(rng.integers(len(pools["subwords"])))]
        bits = _part_bits(sub, _WORKER["part_cache"])
    else:
        bits = encode_bits(_pick_sentence(rng, pools))
    if bits.size < n:
        bits = np.tile(bits, (n + bits.size - 1) // bits.size)
    off = int(rng.integers(0, max(1, bits.size - n + 1)))
    return bits[off : off + n].copy()


def _recurring_unit(
    rng: np.random.Generator,
    cfg: CumulativeConfig,
    pools: dict,
) -> tuple[np.ndarray, int, str, int]:
    band_idx = _pick_band(rng)
    lo, hi = cfg.long_range_bands[band_idx]
    motif = _motif_bits(rng, cfg, pools)
    reps = int(rng.integers(cfg.recurring_min_reps, cfg.recurring_max_reps + 1))
    parts: list[np.ndarray] = []
    payload = 0
    for r in range(reps):
        m = motif.copy()
        if r > 0 and rng.random() < cfg.recurring_mutation_prob:
            k = int(rng.integers(1, 4))
            pos = rng.integers(0, m.size, size=k)
            m[pos] ^= 1
        parts.append(m)
        payload += int(m.size)
        if r < reps - 1:
            gap = int(rng.integers(lo, hi + 1))
            parts.append(rng.integers(0, 2, gap, dtype=np.uint8))
    return np.concatenate(parts), payload, "recurring", band_idx


def _resize_bits(bits: np.ndarray, n: int) -> np.ndarray:
    if bits.size >= n:
        return bits[:n].copy()
    return np.tile(bits, (n + bits.size - 1) // bits.size)[:n].copy()


def _relational_unit(
    rng: np.random.Generator,
    cfg: CumulativeConfig,
    pools: dict,
) -> tuple[np.ndarray, int, str, int]:
    """A relationship between two bit configurations across a long gap."""
    band_idx = _pick_band(rng)
    lo, hi = cfg.long_range_bands[band_idx]
    kinds = ("recurrence", "inversion", "reversal", "composition", "passage", "surface")
    probs = np.array([0.24, 0.12, 0.10, 0.18, 0.20, 0.16])
    probs = probs / probs.sum()
    kind = kinds[int(rng.choice(len(kinds), p=probs))]

    def gap() -> np.ndarray:
        return rng.integers(0, 2, int(rng.integers(lo, hi + 1)), dtype=np.uint8)

    if kind in ("recurrence", "inversion", "reversal"):
        motif = _motif_bits(rng, cfg, pools)
        if kind == "inversion":
            second = 1 - motif
        elif kind == "reversal":
            second = motif[::-1].copy()
        else:
            second = motif.copy()
            if rng.random() < 0.30:
                k = int(rng.integers(1, 5))
                pos = rng.integers(0, second.size, size=k)
                second[pos] ^= 1
        if cfg.relational_shuffle:
            # Same length and same marginal motif distribution, but not the
            # transformation of this prefix.
            second = _resize_bits(_motif_bits(rng, cfg, pools), second.size)
        parts = [motif, gap(), second]
        return np.concatenate(parts), int(motif.size + second.size), kind, band_idx
    if kind == "composition":
        a = _motif_bits(rng, cfg, pools)
        b = _motif_bits(rng, cfg, pools)
        combo = np.concatenate([a, b])
        if cfg.relational_shuffle:
            combo = np.concatenate([
                _resize_bits(_motif_bits(rng, cfg, pools), a.size),
                _resize_bits(_motif_bits(rng, cfg, pools), b.size),
            ])
        parts = [a, gap(), b, gap(), combo]
        return np.concatenate(parts), int(a.size + b.size + combo.size), kind, band_idx
    if kind == "passage":
        para = _pick_paragraph(rng, pools)
        sents = _split_sentences(para)
        if len(sents) < 2:
            a = para[: max(32, len(para) // 2)]
            b = para[max(0, len(para) // 2) :]
        else:
            i, j = rng.choice(len(sents), size=2, replace=False)
            a, b = sents[int(i)], sents[int(j)]
        if cfg.relational_shuffle and pools.get("sentences"):
            b = pools["sentences"][int(rng.integers(len(pools["sentences"])))]
        ab = encode_bits(a)
        bb = encode_bits(b)
        parts = [ab, gap(), bb]
        return np.concatenate(parts), int(ab.size + bb.size), kind, band_idx
    # surface pair: a word and its subword decomposition
    word = pools["words"][int(rng.integers(len(pools["words"])))]
    wb = _word_bits(word, pools, _WORKER["cache"])
    parts_bits = [_part_bits(p, _WORKER["part_cache"]) for p in _word_parts(word, pools)]
    sb = np.concatenate(parts_bits) if parts_bits else wb
    if cfg.relational_shuffle:
        other = pools["words"][int(rng.integers(len(pools["words"])))]
        ob = [_part_bits(p, _WORKER["part_cache"]) for p in _word_parts(other, pools)]
        sb = _resize_bits(np.concatenate(ob) if ob else _word_bits(other, pools, _WORKER["cache"]), sb.size)
    parts = [wb, gap(), sb]
    return np.concatenate(parts), int(wb.size + sb.size), kind, band_idx


def _word_parts(word: str, pools: dict) -> list[bytes]:
    parts = pools.get("word_parts", {}).get(word)
    if parts:
        return parts
    if len(word) >= 4:
        k = max(1, len(word) // 2)
        return [word[:k].encode(), word[k:].encode()]
    return [word.encode()]


def _fill_layer_block(
    out: np.ndarray,
    lo: int,
    hi: int,
    layer: str,
    rng: np.random.Generator,
    cfg: CumulativeConfig,
    pools: dict,
) -> dict:
    stats = {
        "payload_bits": 0,
        "placed_bits": 0,
        "kinds": {},
        "gap_sum": 0.0,
        "gap_n": 0,
    }
    if layer == "noise":
        return stats
    if layer in ("recurring", "relational"):
        cursor = lo + int(rng.integers(0, max(1, int(cfg.gap_mean))))
        while cursor < hi:
            if layer == "relational":
                unit, payload, kind, band = _relational_unit(rng, cfg, pools)
            else:
                unit, payload, kind, band = _recurring_unit(rng, cfg, pools)
            take = min(unit.size, hi - cursor)
            out[cursor : cursor + take] = unit[:take]
            stats["payload_bits"] += int(round(payload * take / unit.size))
            stats["placed_bits"] += take
            stats["kinds"][f"{kind}_band{band + 1}"] = stats["kinds"].get(f"{kind}_band{band + 1}", 0) + 1
            cursor += take
            g = int(rng.integers(cfg.gap_min, cfg.gap_max + 1))
            stats["gap_sum"] += g
            stats["gap_n"] += 1
            cursor += g
        return stats

    phase = _CWORKER["layers"][layer]
    word_cum = _WORKER["word_cum"]
    cursor = lo + int(rng.integers(0, max(1, int(phase.gap_mean))))
    while cursor < hi:
        unit, payload, kind = _sample_unit(rng, phase, pools, word_cum)
        if unit.size == 0:
            cursor += 1
            continue
        take = min(unit.size, hi - cursor)
        out[cursor : cursor + take] = unit[:take]
        stats["payload_bits"] += int(round(payload * take / unit.size))
        stats["placed_bits"] += take
        stats["kinds"][kind] = stats["kinds"].get(kind, 0) + 1
        cursor += take
        g = _gap(rng, phase)
        stats["gap_sum"] += g
        stats["gap_n"] += 1
        cursor += g
    return stats


def build_cumulative_chunk(
    nbits: int,
    cfg: CumulativeConfig,
    pools: dict,
    seed: int,
) -> tuple[bytes, dict]:
    rng = np.random.default_rng(seed)
    if nbits % cfg.block_bits:
        raise ValueError("chunk size must be a multiple of block_bits")
    nblocks = nbits // cfg.block_bits
    out = rng.integers(0, 2, nbits, dtype=np.uint8)

    # Exact block counts per layer, shuffled so the mixture is everywhere.
    names = list(cfg.layer_weights.keys())
    weights = np.array([cfg.layer_weights[n] for n in names], dtype=np.float64)
    raw = weights * nblocks
    counts = np.floor(raw).astype(int)
    remainder = nblocks - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(raw - counts))
        counts[order[:remainder]] += 1
    layers = np.repeat(np.arange(len(names)), counts)
    rng.shuffle(layers)

    agg = {
        "payload_bits": 0,
        "placed_bits": 0,
        "kinds": {},
        "gap_sum": 0.0,
        "gap_n": 0,
        "layer_blocks": {n: 0 for n in names},
        "layer_payload_bits": {n: 0 for n in names},
        "layer_placed_bits": {n: 0 for n in names},
    }
    for b in range(nblocks):
        layer = names[int(layers[b])]
        lo = b * cfg.block_bits
        hi = lo + cfg.block_bits
        stats = _fill_layer_block(out, lo, hi, layer, rng, cfg, pools)
        agg["payload_bits"] += stats["payload_bits"]
        agg["placed_bits"] += stats["placed_bits"]
        agg["gap_sum"] += stats["gap_sum"]
        agg["gap_n"] += stats["gap_n"]
        agg["layer_blocks"][layer] += 1
        agg["layer_payload_bits"][layer] += stats["payload_bits"]
        agg["layer_placed_bits"][layer] += stats["placed_bits"]
        for k, v in stats["kinds"].items():
            agg["kinds"][k] = agg["kinds"].get(k, 0) + v

    packed = np.packbits(out).tobytes()
    agg.update(
        {
            "bits": nbits,
            "blocks": nblocks,
            "payload_fraction": agg["payload_bits"] / max(1, nbits),
            "placed_fraction": agg["placed_bits"] / max(1, nbits),
            "mean_gap": agg["gap_sum"] / max(1, agg["gap_n"]),
        }
    )
    return packed, agg


def _cumulative_worker(args):
    idx, nbits, seed = args
    packed, stats = build_cumulative_chunk(nbits, _CWORKER["cfg"], _WORKER["pools"], seed)
    stats["chunk_index"] = idx
    return idx, packed, stats


def _accumulate(agg: dict, stats: dict) -> None:
    for k in ("payload_bits", "placed_bits", "gap_sum", "gap_n"):
        agg[k] += stats[k]
    for k in ("layer_blocks", "layer_payload_bits", "layer_placed_bits"):
        for name, v in stats[k].items():
            agg[k][name] = agg[k].get(name, 0) + v
    for k, v in stats["kinds"].items():
        agg["kinds"][k] = agg["kinds"].get(k, 0) + v


def build_cumulative(
    cfg: CumulativeConfig,
    pools_path: Path,
    out_dir: Path,
    *,
    split: str = "train",
    bits: int | None = None,
    workers: int = 1,
    chunk_bits: int = 16_777_216,
    seed: int | None = None,
    verbose: bool = True,
) -> dict:
    cfg = CumulativeConfig(**asdict(cfg))
    cfg.bits = bits if bits is not None else cfg.bits
    cfg.validate()
    if cfg.bits % cfg.block_bits:
        raise ValueError("bits must be a multiple of block_bits")
    seed = cfg.seed if seed is None else seed

    chunk_bits = min(chunk_bits, cfg.bits)
    chunk_bits = (chunk_bits // cfg.block_bits) * cfg.block_bits
    if chunk_bits == 0:
        chunk_bits = cfg.block_bits
    tasks = []
    for i in range(math.ceil(cfg.bits / chunk_bits)):
        size = min(chunk_bits, cfg.bits - i * chunk_bits)
        if size <= 0:
            break
        tasks.append((i, size, seed + i * 1_000_003))
    nchunks = len(tasks)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{cfg.name}_{split}.bin"
    tmp_path = out_path.with_suffix(".bin.tmp")
    stats_path = out_dir / f"{cfg.name}_{split}.json"

    t0 = time.time()
    agg = {
        "name": cfg.name,
        "split": split,
        "bits": cfg.bits,
        "seed": seed,
        "config": asdict(cfg),
        "workers": workers,
        "chunks": nchunks,
        "payload_bits": 0,
        "placed_bits": 0,
        "gap_sum": 0.0,
        "gap_n": 0,
        "kinds": {},
        "layer_blocks": {n: 0 for n in cfg.layer_weights},
        "layer_payload_bits": {n: 0 for n in cfg.layer_weights},
        "layer_placed_bits": {n: 0 for n in cfg.layer_weights},
    }
    sha = hashlib.sha256()
    if tmp_path.exists():
        tmp_path.unlink()
    _init_cumulative_worker(str(pools_path), asdict(cfg))
    with tmp_path.open("wb") as f:
        if workers <= 1:
            for args in tasks:
                idx, packed, stats = _cumulative_worker(args)
                f.write(packed)
                sha.update(packed)
                _accumulate(agg, stats)
                if verbose and (idx + 1) % max(1, nchunks // 8) == 0:
                    print(f"[cum] {idx + 1}/{nchunks} chunks", flush=True)
        else:
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=workers) as pool:
                for idx, packed, stats in pool.imap(_cumulative_worker, tasks, chunksize=1):
                    f.write(packed)
                    sha.update(packed)
                    _accumulate(agg, stats)
                    if verbose and (idx + 1) % max(1, nchunks // 8) == 0:
                        print(f"[cum] {idx + 1}/{nchunks} chunks", flush=True)
    tmp_path.replace(out_path)
    elapsed = time.time() - t0
    agg.update(
        {
            "sha256": sha.hexdigest(),
            "bytes": out_path.stat().st_size,
            "seconds": round(elapsed, 2),
            "bits_per_second": cfg.bits / max(elapsed, 1e-9),
            "payload_fraction": agg["payload_bits"] / max(1, cfg.bits),
            "placed_fraction": agg["placed_bits"] / max(1, cfg.bits),
            "mean_gap": agg["gap_sum"] / max(1, agg["gap_n"]),
        }
    )
    agg["layer_payload_fraction"] = {
        k: agg["layer_payload_bits"][k] / max(1, cfg.bits) for k in cfg.layer_weights
    }
    agg["layer_block_fraction"] = {
        k: agg["layer_blocks"][k] / max(1, sum(agg["layer_blocks"].values()))
        for k in cfg.layer_weights
    }
    stats_path.write_text(json.dumps(agg, indent=2))
    if verbose:
        print(
            f"[cum] {cfg.name}/{split}: {cfg.bits / 1e9:.3f}B bits, "
            f"payload={100 * agg['payload_fraction']:.2f}%, "
            f"{elapsed:.1f}s, {cfg.bits / elapsed / 1e6:.1f}Mbit/s",
            flush=True,
        )
    return agg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the cumulative layered environment.")
    ap.add_argument("--pools", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bits", type=int, default=10_000_000_000)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=max(1, min(20, os.cpu_count() or 1)))
    ap.add_argument("--chunk-bits", type=int, default=16_777_216)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args(argv)
    cfg = CumulativeConfig(bits=args.bits)
    if args.probe:
        cfg.bits = max(cfg.block_bits, 33_554_432)
    build_cumulative(
        cfg,
        args.pools,
        args.out_dir,
        split=args.split,
        bits=cfg.bits,
        workers=args.workers,
        chunk_bits=args.chunk_bits,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
