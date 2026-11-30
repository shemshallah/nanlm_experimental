"""Phase-oriented corpus builder.

The learner only ever sees a packed binary stream.  This module designs the
*environment*: which byte fragments appear, how long the random gaps are, and
how the focus shifts from letters to bytes, subwords, words, sentences, and
paragraphs.

Key design rules
----------------
* Every phase is built from untouched random bits plus payload fragments.
* Gap lengths are random (geometric with a phase-specific mean, plus rare
  long gaps), so the model cannot memorise a fixed noise cadence.
* Some blocks are almost pure noise and some are almost pure signal.  The
  local signal-to-noise ratio is therefore a variable, not a constant.
* No markers, labels, offsets, or source identifiers reach the learner.
* The same builder is used for train and validation streams, with disjoint
  document splits and different seeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import string
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Iterable

import numpy as np

from .text import encode_bits, load_pools, pack_bits

ASCII_LETTERS = (string.ascii_lowercase + string.ascii_uppercase).encode()
STRUCTURED_BYTES = (
    b"\x00",
    b"\xff",
    b"\x55",
    b"\xaa",
    b"\x0f",
    b"\xf0",
    b"\x33",
    b"\xcc",
    b"\x01",
    b"\x80",
    b"\x7f",
    b"\xfe",
)


@dataclass
class PhaseConfig:
    name: str
    bits: int
    block_bits: int = 8192
    gap_mean: float = 24.0
    gap_min: int = 1
    gap_max: int = 256
    long_gap_prob: float = 0.03
    long_gap_max: int = 1024
    pure_noise_prob: float = 0.04
    pure_signal_prob: float = 0.03
    inner_gap_mean: float = 8.0
    inner_gap_max: int = 64
    unit_weights: dict[str, float] = field(default_factory=dict)
    seed: int = 0
    # Optional per-phase training geometry (ignored by the corpus builder).
    batch_lanes: int | None = None
    window_bits: int | None = None
    # Curriculum: the payload gets a little sparser as the phase progresses.
    gap_growth: float = 0.20

    def validate(self) -> None:
        if self.bits % 8:
            raise ValueError("bits must be divisible by 8")
        if self.block_bits % 8:
            raise ValueError("block_bits must be divisible by 8")
        if self.block_bits <= 0:
            raise ValueError("block_bits must be positive")
        total = sum(self.unit_weights.values())
        if total <= 0:
            raise ValueError("unit_weights must be positive")
        self.unit_weights = {k: v / total for k, v in self.unit_weights.items()}
        if self.pure_noise_prob + self.pure_signal_prob > 1:
            raise ValueError("pure block probabilities must sum to <= 1")


# ----------------------------------------------------------------------
# default phase schedule: 10B bits total
# ----------------------------------------------------------------------
PHASES: list[PhaseConfig] = [
    PhaseConfig(
        name="phase1_letters",
        bits=500_000_000,
        block_bits=8192,
        gap_mean=24,
        gap_min=1,
        gap_max=256,
        long_gap_prob=0.03,
        long_gap_max=1024,
        pure_noise_prob=0.05,
        pure_signal_prob=0.03,
        inner_gap_mean=6,
        inner_gap_max=32,
        unit_weights={
            "letter_space": 0.30,
            "letter": 0.20,
            "space": 0.10,
            "byte_pattern": 0.20,
            "short_letters": 0.20,
        },
        seed=101,
        batch_lanes=6144,
        window_bits=128,
    ),
    PhaseConfig(
        name="phase2_bytes",
        bits=1_000_000_000,
        block_bits=8192,
        gap_mean=24,
        gap_min=1,
        gap_max=512,
        long_gap_prob=0.04,
        long_gap_max=2048,
        pure_noise_prob=0.05,
        pure_signal_prob=0.03,
        inner_gap_mean=6,
        inner_gap_max=48,
        unit_weights={
            "word": 0.50,
            "letter_space": 0.15,
            "byte_pattern": 0.10,
            "word_prefix": 0.15,
            "space": 0.10,
        },
        seed=202,
        batch_lanes=6144,
        window_bits=128,
    ),
    PhaseConfig(
        name="phase3_subwords",
        bits=1_500_000_000,
        block_bits=16384,
        gap_mean=32,
        gap_min=1,
        gap_max=1024,
        long_gap_prob=0.05,
        long_gap_max=4096,
        pure_noise_prob=0.05,
        pure_signal_prob=0.03,
        inner_gap_mean=8,
        inner_gap_max=64,
        unit_weights={
            "components_word": 0.40,
            "word": 0.20,
            "subword": 0.15,
            "phrase": 0.25,
        },
        seed=303,
        batch_lanes=6144,
        window_bits=256,
    ),
    PhaseConfig(
        name="phase4_interleaved",
        bits=2_000_000_000,
        block_bits=16384,
        gap_mean=32,
        gap_min=1,
        gap_max=2048,
        long_gap_prob=0.04,
        long_gap_max=4096,
        pure_noise_prob=0.06,
        pure_signal_prob=0.03,
        inner_gap_mean=10,
        inner_gap_max=128,
        unit_weights={
            "interleaved_word": 0.50,
            "components_word": 0.25,
            "word": 0.15,
            "subword": 0.10,
        },
        seed=404,
        batch_lanes=6144,
        window_bits=256,
    ),
    PhaseConfig(
        name="phase5_sentences",
        bits=2_500_000_000,
        block_bits=32768,
        gap_mean=80,
        gap_min=1,
        gap_max=4096,
        long_gap_prob=0.08,
        long_gap_max=12288,
        pure_noise_prob=0.06,
        pure_signal_prob=0.03,
        inner_gap_mean=24,
        inner_gap_max=256,
        unit_weights={
            "sentence": 0.35,
            "sentence_components": 0.35,
            "synthetic_sentence": 0.15,
            "word_chain": 0.15,
        },
        seed=505,
        batch_lanes=6144,
        window_bits=512,
    ),
    PhaseConfig(
        name="phase6_paragraphs",
        bits=2_500_000_000,
        block_bits=65536,
        gap_mean=1024,
        gap_min=1,
        gap_max=32768,
        long_gap_prob=0.15,
        long_gap_max=65536,
        pure_noise_prob=0.15,
        pure_signal_prob=0.02,
        inner_gap_mean=64,
        inner_gap_max=2048,
        unit_weights={
            "paragraph": 0.30,
            "paragraph_sentences": 0.40,
            "sentence": 0.30,
        },
        seed=606,
        batch_lanes=6144,
        window_bits=512,
    ),
]


def phases_by_name() -> dict[str, PhaseConfig]:
    table = {p.name: p for p in PHASES}
    # Lazy import to avoid a build <-> cumulative import cycle.
    try:
        from .cumulative import (
            CUMULATIVE_PHASE,
            CUMULATIVE_V2_PHASE,
            CUMULATIVE_VARIANTS,
        )
        from .retrieval import (
            RETRIEVAL_EASY64_PHASE,
            RETRIEVAL_EASY_PHASE,
            RETRIEVAL_GLOBAL64_PHASE,
            RETRIEVAL_PHASE,
        )

        table[CUMULATIVE_PHASE.name] = CUMULATIVE_PHASE
        table[CUMULATIVE_V2_PHASE.name] = CUMULATIVE_V2_PHASE
        table.update(CUMULATIVE_VARIANTS)
        table[RETRIEVAL_PHASE.name] = RETRIEVAL_PHASE
        table[RETRIEVAL_EASY_PHASE.name] = RETRIEVAL_EASY_PHASE
        table[RETRIEVAL_EASY64_PHASE.name] = RETRIEVAL_EASY64_PHASE
        table[RETRIEVAL_GLOBAL64_PHASE.name] = RETRIEVAL_GLOBAL64_PHASE
    except Exception:
        pass
    return table


# ----------------------------------------------------------------------
# worker-side state (inherited by fork, so pools are not pickled per task)
# ----------------------------------------------------------------------
_WORKER: dict = {}


def _init_worker(pools_path: str, phase: dict) -> None:
    _WORKER["pools"] = load_pools(Path(pools_path))
    _WORKER["phase"] = PhaseConfig(**phase)
    _WORKER["phase"].validate()
    _WORKER["word_cum"] = np.cumsum(_WORKER["pools"]["word_probs"])
    _WORKER["word_cum"][-1] = 1.0
    _WORKER["cache"] = {}
    _WORKER["part_cache"] = {}


def _sample_word(rng: np.random.Generator, pools: dict, word_cum: np.ndarray) -> str:
    i = int(np.searchsorted(word_cum, rng.random()))
    words = pools["words"]
    return words[min(i, len(words) - 1)]


def _word_bits(word: str, pools: dict, cache: dict) -> np.ndarray:
    b = cache.get(word)
    if b is None:
        b = encode_bits(word)
        cache[word] = b
    return b


def _part_bits(part: bytes, cache: dict) -> np.ndarray:
    b = cache.get(part)
    if b is None:
        b = encode_bits(part)
        cache[part] = b
    return b


def _repeat(bits: np.ndarray, rng: np.random.Generator, lo: int = 1, hi: int = 3) -> np.ndarray:
    n = int(rng.integers(lo, hi + 1))
    if n == 1:
        return bits
    return np.tile(bits, n)


def _noise_bits(rng: np.random.Generator, n: int) -> np.ndarray:
    if n <= 0:
        return np.empty(0, dtype=np.uint8)
    return rng.integers(0, 2, int(n), dtype=np.uint8)


def _gap(rng: np.random.Generator, phase: PhaseConfig, scale: float = 1.0) -> int:
    # Rare long gaps create delayed dependencies; the geometric body keeps
    # most boundaries short enough for the model to see many examples.
    if rng.random() < phase.long_gap_prob:
        hi = max(phase.gap_max + 1, phase.long_gap_max)
        return int(rng.integers(phase.gap_max, hi + 1))
    mean = max(1.0, phase.gap_mean * scale)
    g = int(rng.geometric(1.0 / (mean + 1.0)))
    return int(min(max(g, phase.gap_min), phase.gap_max))


def _inner_gap(rng: np.random.Generator, phase: PhaseConfig, scale: float = 1.0) -> int:
    mean = max(1.0, phase.inner_gap_mean * scale)
    g = int(rng.geometric(1.0 / (mean + 1.0)))
    return int(min(g, phase.inner_gap_max))


def _join(parts: Iterable[np.ndarray]) -> np.ndarray:
    parts = [p for p in parts if p.size]
    if not parts:
        return np.empty(0, dtype=np.uint8)
    return np.concatenate(parts)


# ----------------------------------------------------------------------
# unit samplers
# ----------------------------------------------------------------------
def _unit_letter(rng, phase, pools) -> tuple[np.ndarray, int, str]:
    ch = ASCII_LETTERS[int(rng.integers(len(ASCII_LETTERS)))]
    if rng.random() < 0.55:
        b = bytes([ch]) + b" "
    else:
        b = bytes([ch])
    out = _repeat(encode_bits(b), rng, 1, 3)
    return out, int(out.size), "letter"


def _unit_letter_space(rng, phase, pools) -> tuple[np.ndarray, int, str]:
    ch = ASCII_LETTERS[int(rng.integers(len(ASCII_LETTERS)))]
    b = bytes([ch]) + b" "
    out = _repeat(encode_bits(b), rng, 1, 5)
    return out, int(out.size), "letter_space"


def _unit_space(rng, phase, pools) -> tuple[np.ndarray, int, str]:
    n = int(rng.integers(1, 5))
    out = np.tile(encode_bits(b" "), n)
    return out, int(out.size), "space"


def _unit_byte_pattern(rng, phase, pools) -> tuple[np.ndarray, int, str]:
    if rng.random() < 0.75:
        b = STRUCTURED_BYTES[int(rng.integers(len(STRUCTURED_BYTES)))]
    else:
        v = int(rng.integers(256))
        # Sometimes emit a bit-reversal or Gray-code partner.
        if rng.random() < 0.5:
            v = int(f"{v:08b}"[::-1], 2)
        else:
            v = v ^ (v >> 1)
        b = bytes([v])
    out = _repeat(encode_bits(b), rng, 2, 6)
    return out, int(out.size), "byte_pattern"


def _unit_short_letters(rng, phase, pools) -> tuple[np.ndarray, int, str]:
    n = int(rng.integers(2, 5))
    b = bytes(ASCII_LETTERS[int(rng.integers(len(ASCII_LETTERS)))] for _ in range(n)) + b" "
    out = _repeat(encode_bits(b), rng, 1, 3)
    return out, int(out.size), "short_letters"


def _unit_word(rng, phase, pools, word_cum) -> tuple[np.ndarray, int, str]:
    word = _sample_word(rng, pools, word_cum)
    b = word.encode("utf-8", errors="replace") + b" "
    bits = _repeat(_word_bits(word, pools, _WORKER["cache"]), rng, 1, 2)
    bits = _join([bits, encode_bits(b" ")])
    return bits, int(bits.size), "word"


def _unit_word_prefix(rng, phase, pools, word_cum) -> tuple[np.ndarray, int, str]:
    word = _sample_word(rng, pools, word_cum)
    k = int(rng.integers(1, max(2, min(len(word), 5))))
    b = word[:k].encode("utf-8", errors="replace")
    if rng.random() < 0.5:
        b += b" "
    out = _repeat(encode_bits(b), rng, 1, 3)
    return out, int(out.size), "word_prefix"


def _unit_subword(rng, phase, pools) -> tuple[np.ndarray, int, str]:
    subs = pools.get("subwords") or [w.encode() for w in pools.get("words", ["the"])]
    sub = subs[int(rng.integers(len(subs)))]
    bits = _part_bits(sub, _WORKER["part_cache"])
    if rng.random() < 0.5:
        bits = _join([bits, encode_bits(b" ")])
    out = _repeat(bits, rng, 1, 3)
    return out, int(out.size), "subword"


def _word_parts(word: str, pools: dict) -> list[bytes]:
    parts = pools["word_parts"].get(word)
    if not parts:
        if len(word) >= 4:
            k = max(1, len(word) // 2)
            parts = [word[:k].encode(), word[k:].encode()]
        else:
            parts = [word.encode()]
    return parts


def _unit_components_word(rng, phase, pools, word_cum) -> tuple[np.ndarray, int, str]:
    word = _sample_word(rng, pools, word_cum)
    parts = _word_parts(word, pools)
    seq: list[np.ndarray] = []
    payload = 0
    if rng.random() < 0.7:
        seq.append(encode_bits(b" "))
    for part in parts:
        pb = _part_bits(part, _WORKER["part_cache"])
        seq.append(pb)
        payload += pb.size
        seq.append(_noise_bits(rng, _inner_gap(rng, phase)))
    seq.append(encode_bits(b" "))
    seq.append(_noise_bits(rng, _inner_gap(rng, phase, 2.0)))
    wb = _word_bits(word, pools, _WORKER["cache"])
    seq.append(wb)
    payload += wb.size
    seq.append(encode_bits(b" "))
    return _join(seq), payload, "components_word"


def _unit_phrase(rng, phase, pools, word_cum) -> tuple[np.ndarray, int, str]:
    n = int(rng.integers(2, 4))
    words = [_sample_word(rng, pools, word_cum) for _ in range(n)]
    text = " ".join(words).encode("utf-8", errors="replace") + b" "
    return encode_bits(text), len(text) * 8, "phrase"


def _unit_interleaved_word(rng, phase, pools, word_cum) -> tuple[np.ndarray, int, str]:
    w1 = _sample_word(rng, pools, word_cum)
    w2 = _sample_word(rng, pools, word_cum)
    parts1 = _word_parts(w1, pools)
    parts2 = _word_parts(w2, pools)
    seq: list[np.ndarray] = []
    payload = 0
    for part in parts1:
        pb = _part_bits(part, _WORKER["part_cache"])
        seq.append(pb)
        payload += pb.size
        seq.append(_noise_bits(rng, _inner_gap(rng, phase)))
    seq.append(encode_bits(b" "))
    seq.append(_noise_bits(rng, _inner_gap(rng, phase, 2.0)))
    wb = _word_bits(w1, pools, _WORKER["cache"])
    seq.append(wb)
    payload += wb.size
    seq.append(encode_bits(b" "))
    seq.append(_noise_bits(rng, _inner_gap(rng, phase, 2.5)))
    if len(parts1) >= 2:
        partial = _join([_part_bits(parts1[0], _WORKER["part_cache"]),
                         _part_bits(parts1[1], _WORKER["part_cache"])])
        seq.append(partial)
        payload += partial.size
        seq.append(encode_bits(b" "))
        seq.append(_noise_bits(rng, _inner_gap(rng, phase, 2.0)))
    for part in parts2:
        pb = _part_bits(part, _WORKER["part_cache"])
        seq.append(pb)
        payload += pb.size
        seq.append(_noise_bits(rng, _inner_gap(rng, phase)))
    seq.append(encode_bits(b" "))
    seq.append(_noise_bits(rng, _inner_gap(rng, phase, 2.0)))
    wb2 = _word_bits(w2, pools, _WORKER["cache"])
    seq.append(wb2)
    payload += wb2.size
    seq.append(encode_bits(b" "))
    return _join(seq), payload, "interleaved_word"


def _pick_sentence(rng, pools) -> bytes:
    sents = pools.get("sentences") or []
    if sents:
        return sents[int(rng.integers(len(sents)))]
    words = pools.get("words") or ["the", "quick", "brown", "fox"]
    n = int(rng.integers(5, 12))
    return (" ".join(words[int(rng.integers(len(words)))] for _ in range(n)) + ".").encode()


def _pick_paragraph(rng, pools) -> bytes:
    paras = pools.get("paragraphs") or []
    if paras:
        return paras[int(rng.integers(len(paras)))]
    return (_pick_sentence(rng, pools) + b" " + _pick_sentence(rng, pools) + b"\n")


def _unit_sentence(rng, phase, pools) -> tuple[np.ndarray, int, str]:
    sentence = _pick_sentence(rng, pools)
    bits = _join([encode_bits(sentence), encode_bits(b" ")])
    return bits, int(bits.size), "sentence"


def _unit_synthetic_sentence(rng, phase, pools, word_cum) -> tuple[np.ndarray, int, str]:
    n = int(rng.integers(5, 16))
    words = [_sample_word(rng, pools, word_cum) for _ in range(n)]
    text = " ".join(words)
    text = text[0].upper() + text[1:] + "."
    b = text.encode("utf-8", errors="replace") + b" "
    return encode_bits(b), len(b) * 8, "synthetic_sentence"


def _decompose_word(rng, phase, pools, word: str) -> tuple[np.ndarray, int]:
    if rng.random() >= 0.35:
        return _word_bits(word, pools, _WORKER["cache"]), 0
    parts = _word_parts(word, pools)
    seq: list[np.ndarray] = []
    payload = 0
    for part in parts:
        pb = _part_bits(part, _WORKER["part_cache"])
        seq.append(pb)
        payload += pb.size
        seq.append(_noise_bits(rng, _inner_gap(rng, phase)))
    return _join(seq), payload


def _unit_sentence_components(rng, phase, pools) -> tuple[np.ndarray, int, str]:
    sentence = _pick_sentence(rng, pools)
    text = sentence.decode("utf-8", errors="replace")
    words = text.split()
    seq: list[np.ndarray] = []
    payload = 0
    for word in words:
        wb, p = _decompose_word(rng, phase, pools, word)
        seq.append(wb)
        payload += p
        seq.append(encode_bits(b" "))
        seq.append(_noise_bits(rng, _inner_gap(rng, phase)))
    # A delayed, contiguous copy of the whole sentence.
    seq.append(_noise_bits(rng, _inner_gap(rng, phase, 4.0)))
    seq.append(encode_bits(sentence))
    payload += len(sentence) * 8
    seq.append(encode_bits(b" "))
    return _join(seq), payload, "sentence_components"


def _unit_word_chain(rng, phase, pools, word_cum) -> tuple[np.ndarray, int, str]:
    n = int(rng.integers(3, 7))
    seq: list[np.ndarray] = []
    payload = 0
    for _ in range(n):
        word = _sample_word(rng, pools, word_cum)
        wb, p = _decompose_word(rng, phase, pools, word)
        seq.append(wb)
        payload += p
        seq.append(encode_bits(b" "))
        seq.append(_noise_bits(rng, _inner_gap(rng, phase)))
    return _join(seq), payload, "word_chain"


def _split_sentences(paragraph: bytes) -> list[bytes]:
    text = paragraph.decode("utf-8", errors="replace")
    import re

    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip().encode("utf-8", errors="replace") for p in parts if p.strip()]


def _unit_paragraph(rng, phase, pools) -> tuple[np.ndarray, int, str]:
    para = _pick_paragraph(rng, pools)
    bits = _join([encode_bits(para), encode_bits(b"\n")])
    return bits, int(bits.size), "paragraph"


def _unit_paragraph_sentences(rng, phase, pools) -> tuple[np.ndarray, int, str]:
    para = _pick_paragraph(rng, pools)
    sents = _split_sentences(para)
    if not sents:
        return _unit_paragraph(rng, phase, pools)
    seq: list[np.ndarray] = []
    payload = 0
    for s in sents:
        seq.append(encode_bits(s))
        payload += len(s) * 8
        seq.append(encode_bits(b" "))
        seq.append(_noise_bits(rng, _inner_gap(rng, phase)))
    seq.append(_noise_bits(rng, _inner_gap(rng, phase, 4.0)))
    seq.append(encode_bits(para))
    payload += len(para) * 8
    seq.append(encode_bits(b"\n"))
    seq.append(_noise_bits(rng, _inner_gap(rng, phase, 2.0)))
    pick = sents[int(rng.integers(len(sents)))]
    seq.append(encode_bits(pick))
    payload += len(pick) * 8
    seq.append(encode_bits(b" "))
    return _join(seq), payload, "paragraph_sentences"


# ----------------------------------------------------------------------
# block builder
# ----------------------------------------------------------------------
def _choose_kind(rng: np.random.Generator, weights: dict[str, float]) -> str:
    r = rng.random()
    acc = 0.0
    for k, v in weights.items():
        acc += v
        if r <= acc:
            return k
    return next(iter(weights))


def _sample_unit(rng, phase, pools, word_cum) -> tuple[np.ndarray, int, str]:
    kind = _choose_kind(rng, phase.unit_weights)
    if kind == "letter":
        return _unit_letter(rng, phase, pools)
    if kind == "letter_space":
        return _unit_letter_space(rng, phase, pools)
    if kind == "space":
        return _unit_space(rng, phase, pools)
    if kind == "byte_pattern":
        return _unit_byte_pattern(rng, phase, pools)
    if kind == "short_letters":
        return _unit_short_letters(rng, phase, pools)
    if kind == "word":
        return _unit_word(rng, phase, pools, word_cum)
    if kind == "word_prefix":
        return _unit_word_prefix(rng, phase, pools, word_cum)
    if kind == "subword":
        return _unit_subword(rng, phase, pools)
    if kind == "components_word":
        return _unit_components_word(rng, phase, pools, word_cum)
    if kind == "phrase":
        return _unit_phrase(rng, phase, pools, word_cum)
    if kind == "interleaved_word":
        return _unit_interleaved_word(rng, phase, pools, word_cum)
    if kind == "sentence":
        return _unit_sentence(rng, phase, pools)
    if kind == "synthetic_sentence":
        return _unit_synthetic_sentence(rng, phase, pools, word_cum)
    if kind == "sentence_components":
        return _unit_sentence_components(rng, phase, pools)
    if kind == "word_chain":
        return _unit_word_chain(rng, phase, pools, word_cum)
    if kind == "paragraph":
        return _unit_paragraph(rng, phase, pools)
    if kind == "paragraph_sentences":
        return _unit_paragraph_sentences(rng, phase, pools)
    raise ValueError(f"unknown unit kind {kind}")


def build_chunk(nbits: int, phase: PhaseConfig, pools: dict, seed: int) -> tuple[bytes, dict]:
    """Build one contiguous chunk of `nbits` bits and return packed bytes."""
    if "cache" not in _WORKER:
        _WORKER["pools"] = pools
        _WORKER["phase"] = phase
        _WORKER["cache"] = {}
        _WORKER["part_cache"] = {}
    rng = np.random.default_rng(seed)
    word_cum = _WORKER.get("word_cum")
    if word_cum is None:
        word_cum = np.cumsum(pools["word_probs"])
        word_cum[-1] = 1.0
        _WORKER["word_cum"] = word_cum
    block_bits = phase.block_bits
    if nbits % block_bits:
        raise ValueError("chunk size must be a multiple of block_bits")
    nblocks = nbits // block_bits

    out = rng.integers(0, 2, nbits, dtype=np.uint8)
    payload_bits = 0
    total_bits = 0
    kinds: dict[str, int] = {}
    gap_sum = 0
    gap_n = 0
    pure_noise_blocks = 0
    pure_signal_blocks = 0

    for b in range(nblocks):
        lo = b * block_bits
        hi = lo + block_bits
        # Curriculum within the phase: later blocks get slightly longer gaps.
        progress = (b + 1) / max(1, nblocks)
        gap_scale = 1.0 + phase.gap_growth * progress
        r = rng.random()
        if r < phase.pure_noise_prob:
            pure_noise_blocks += 1
            total_bits += block_bits
            continue
        signal_only = r < phase.pure_noise_prob + phase.pure_signal_prob
        if signal_only:
            pure_signal_blocks += 1
        cursor = lo + int(rng.integers(0, max(1, int(phase.gap_mean * gap_scale))))
        while cursor < hi:
            unit, payload, kind = _sample_unit(rng, phase, pools, word_cum)
            if unit.size == 0:
                cursor += 1
                continue
            take = min(unit.size, hi - cursor)
            out[cursor : cursor + take] = unit[:take]
            # Only count payload bits that actually landed in the block.
            text_take = int(round(payload * take / unit.size)) if unit.size else 0
            payload_bits += text_take
            total_bits += take
            kinds[kind] = kinds.get(kind, 0) + 1
            cursor += take
            if signal_only:
                continue
            g = _gap(rng, phase, gap_scale)
            gap_sum += g
            gap_n += 1
            cursor += g

    packed = np.packbits(out).tobytes()
    stats = {
        "bits": nbits,
        "payload_bits": payload_bits,
        "placed_bits": total_bits,
        "payload_fraction": payload_bits / max(1, nbits),
        "placed_fraction": total_bits / max(1, nbits),
        "blocks": nblocks,
        "pure_noise_blocks": pure_noise_blocks,
        "pure_signal_blocks": pure_signal_blocks,
        "kinds": kinds,
        "mean_gap": gap_sum / max(1, gap_n),
        "gap_samples": gap_n,
    }
    return packed, stats


def _worker_chunk(args):
    chunk_index, nbits, seed = args
    phase = _WORKER["phase"]
    pools = _WORKER["pools"]
    packed, stats = build_chunk(nbits, phase, pools, seed)
    stats["chunk_index"] = chunk_index
    return chunk_index, packed, stats


# ----------------------------------------------------------------------
# public builder
# ----------------------------------------------------------------------
def build_phase(
    phase: PhaseConfig,
    pools_path: Path,
    out_dir: Path,
    *,
    split: str = "train",
    bits: int | None = None,
    workers: int = 1,
    chunk_bits: int = 8_388_608,
    seed: int | None = None,
    verbose: bool = True,
) -> dict:
    phase = PhaseConfig(**asdict(phase))
    phase.bits = bits if bits is not None else phase.bits
    phase.validate()
    if phase.bits % phase.block_bits:
        raise ValueError("phase bits must be a multiple of block_bits")
    seed = phase.seed if seed is None else seed

    chunk_bits = min(chunk_bits, phase.bits)
    chunk_bits = (chunk_bits // phase.block_bits) * phase.block_bits
    if chunk_bits == 0:
        chunk_bits = phase.block_bits
    nchunks = math.ceil(phase.bits / chunk_bits)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{phase.name}_{split}.bin"
    tmp_path = out_path.with_suffix(".bin.tmp")
    stats_path = out_dir / f"{phase.name}_{split}.json"

    t0 = time.time()
    agg = {
        "phase": phase.name,
        "split": split,
        "bits": phase.bits,
        "chunk_bits": chunk_bits,
        "chunks": nchunks,
        "seed": seed,
        "config": asdict(phase),
        "workers": workers,
        "payload_bits": 0,
        "placed_bits": 0,
        "kinds": {},
        "pure_noise_blocks": 0,
        "pure_signal_blocks": 0,
        "gap_sum": 0.0,
        "gap_samples": 0,
    }

    tasks = []
    for i in range(nchunks):
        size = min(chunk_bits, phase.bits - i * chunk_bits)
        if size <= 0:
            break
        tasks.append((i, size, seed + i * 1_000_003))
    nchunks = len(tasks)
    sha = hashlib.sha256()
    if tmp_path.exists():
        tmp_path.unlink()
    with tmp_path.open("wb") as f:
        _init_worker(str(pools_path), asdict(phase))
        if workers <= 1:
            for args in tasks:
                idx, packed, stats = _worker_chunk(args)
                f.write(packed)
                sha.update(packed)
                _accumulate(agg, stats)
                if verbose and (idx + 1) % max(1, nchunks // 10) == 0:
                    print(
                        f"[build] {phase.name}/{split}: {idx + 1}/{nchunks} chunks, "
                        f"{agg['payload_bits'] / 1e6:.1f}M payload bits",
                        flush=True,
                    )
        else:
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=workers) as pool:
                for idx, packed, stats in pool.imap(_worker_chunk, tasks, chunksize=1):
                    f.write(packed)
                    sha.update(packed)
                    _accumulate(agg, stats)
                    if verbose and (idx + 1) % max(1, nchunks // 10) == 0:
                        print(
                            f"[build] {phase.name}/{split}: {idx + 1}/{nchunks} chunks, "
                            f"{agg['payload_bits'] / 1e6:.1f}M payload bits",
                            flush=True,
                        )
    tmp_path.replace(out_path)
    elapsed = time.time() - t0
    agg.update(
        {
            "sha256": sha.hexdigest(),
            "bytes": out_path.stat().st_size,
            "seconds": round(elapsed, 2),
            "bits_per_second": phase.bits / max(elapsed, 1e-9),
            "gzip_path": str(out_path),
        }
    )
    stats_path.write_text(json.dumps(agg, indent=2))
    if verbose:
        print(
            f"[build] {phase.name}/{split}: done {phase.bits / 1e9:.3f}B bits, "
            f"payload={100 * agg['payload_bits'] / phase.bits:.1f}%, "
            f"{elapsed:.1f}s, {phase.bits / elapsed / 1e6:.1f}Mbit/s",
            flush=True,
        )
    return agg


def _accumulate(agg: dict, stats: dict) -> None:
    agg["payload_bits"] += stats["payload_bits"]
    agg["placed_bits"] += stats["placed_bits"]
    agg["pure_noise_blocks"] += stats["pure_noise_blocks"]
    agg["pure_signal_blocks"] += stats["pure_signal_blocks"]
    agg["gap_sum"] += stats["mean_gap"] * stats["gap_samples"]
    agg["gap_samples"] += stats["gap_samples"]
    for k, v in stats["kinds"].items():
        agg["kinds"][k] = agg["kinds"].get(k, 0) + v


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build binary phase corpora.")
    ap.add_argument("--pools", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--phases", default="all", help="comma-separated phase names or all")
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--bits", type=int, default=None, help="override phase bits (smoke test)")
    ap.add_argument("--workers", type=int, default=max(1, min(20, os.cpu_count() or 1)))
    ap.add_argument("--chunk-bits", type=int, default=8_388_608)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--probe", action="store_true", help="only build a tiny probe and report stats")
    args = ap.parse_args(argv)

    names = [p.name for p in PHASES] if args.phases == "all" else [n.strip() for n in args.phases.split(",")]
    table = phases_by_name()
    for name in names:
        if name not in table:
            print(f"unknown phase {name}; choose from {sorted(table)}")
            return 2
        phase = table[name]
        bits = args.bits
        if args.probe:
            bits = max(phase.block_bits, 1_048_576)
        build_phase(
            phase,
            args.pools,
            args.out_dir,
            split=args.split,
            bits=bits,
            workers=args.workers,
            chunk_bits=args.chunk_bits,
            seed=args.seed,
            verbose=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
