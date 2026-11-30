"""Text normalization, bit packing, and the phase pool builder."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

# Keep the model-facing stream byte-oriented.  The corpus builder is allowed
# to know about words and sentences; the learner never sees these labels.
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]{1,24}")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")
PARA_SPLIT_RE = re.compile(r"\n\s*\n")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_RE.sub(" ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove the most common Project Gutenberg header/footer blocks."""
    start = text.find("*** START OF THE PROJECT GUTENBERG EBOOK")
    if start != -1:
        nl = text.find("\n", start)
        text = text[nl + 1 :] if nl != -1 else text[start:]
    end = text.find("*** END OF THE PROJECT GUTENBERG EBOOK")
    if end != -1:
        text = text[:end]
    return text


def doc_split(doc_id: str) -> str:
    h = hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest()
    v = int.from_bytes(h, "little") % 1000
    if v < 10:
        return "test"
    if v < 60:
        return "val"
    return "train"


def encode_bits(value: str | bytes) -> np.ndarray:
    if isinstance(value, str):
        value = value.encode("utf-8", errors="replace")
    if not value:
        return np.empty(0, dtype=np.uint8)
    return np.unpackbits(np.frombuffer(value, dtype=np.uint8))


def pack_bits(bits: np.ndarray) -> bytes:
    return np.packbits(bits.astype(np.uint8, copy=False)).tobytes()


def unpack_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def iter_documents(raw_dir: Path, split: str | None = None) -> Iterator[dict]:
    for path in sorted(raw_dir.glob("*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if split is None or doc.get("split") == split:
                    yield doc


def count_document_bytes(raw_dir: Path, split: str | None = None) -> int:
    total = 0
    for doc in iter_documents(raw_dir, split):
        total += len(doc.get("text", ""))
    return total


def extract_words(text: str) -> list[str]:
    return WORD_RE.findall(text)


def extract_sentences(text: str, limit: int = 200_000) -> list[bytes]:
    out: list[bytes] = []
    for chunk in SENT_SPLIT_RE.split(text):
        chunk = chunk.strip()
        if 20 <= len(chunk) <= 500:
            words = chunk.split()
            if 4 <= len(words) <= 60:
                out.append(chunk.encode("utf-8", errors="replace"))
                if len(out) >= limit:
                    break
    return out


def extract_paragraphs(text: str, limit: int = 20_000) -> list[bytes]:
    out: list[bytes] = []
    for chunk in PARA_SPLIT_RE.split(text):
        chunk = chunk.strip()
        if 200 <= len(chunk) <= 3000:
            out.append(chunk.encode("utf-8", errors="replace"))
            if len(out) >= limit:
                break
    return out


def _train_bpe(samples: Iterable[str], vocab_size: int):
    try:
        from tokenizers import ByteLevelBPETokenizer
    except Exception:
        return None
    tok = ByteLevelBPETokenizer()
    tok.train_from_iterator(
        samples,
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[],
        show_progress=False,
    )
    return tok


def _bpe_parts(tok, word: str) -> list[bytes]:
    if tok is None:
        return []
    enc = tok.encode(word)
    parts: list[bytes] = []
    for token_id in enc.ids:
        piece = tok.decode([token_id])
        piece = piece.strip()
        if piece:
            parts.append(piece.encode("utf-8", errors="replace"))
    # Merge single-character pieces into slightly longer components when the
    # BPE vocabulary is small; this gives the phase-3/4 builder useful
    # intermediate units instead of one byte per component.
    if len(parts) > 1:
        merged: list[bytes] = []
        i = 0
        while i < len(parts):
            if i + 1 < len(parts) and len(parts[i]) + len(parts[i + 1]) <= 6:
                merged.append(parts[i] + parts[i + 1])
                i += 2
            else:
                merged.append(parts[i])
                i += 1
        parts = merged
    return parts


def build_pools(
    raw_dir: Path,
    out_path: Path,
    *,
    max_docs: int = 4000,
    max_chars: int = 250_000_000,
    max_words: int = 120_000,
    max_sentences: int = 400_000,
    max_paragraphs: int = 60_000,
    bpe_vocab: int = 1024,
    seed: int = 17,
    split: str = "train",
) -> dict:
    """Build word/subword/sentence/paragraph pools from TRAIN documents.

    The pools are only used by the environment builder.  They are pickled for
    reproducibility and never loaded by the model.
    """
    rng = np.random.default_rng(seed)
    counts: Counter[str] = Counter()
    sentences: list[bytes] = []
    paragraphs: list[bytes] = []
    bpe_samples: list[str] = []
    bpe_chars = 0
    seen_chars = 0
    seen_docs = 0

    for doc in iter_documents(raw_dir, split):
        text = normalize_text(doc.get("text", ""))
        if not text:
            continue
        seen_docs += 1
        seen_chars += len(text)
        counts.update(w.lower() for w in extract_words(text))
        if len(sentences) < max_sentences:
            sentences.extend(extract_sentences(text, limit=max_sentences - len(sentences)))
        if len(paragraphs) < max_paragraphs:
            paragraphs.extend(extract_paragraphs(text, limit=max_paragraphs - len(paragraphs)))
        if bpe_chars < 60_000_000:
            # Train BPE on a bounded but diverse sample.
            take = min(2000, len(text))
            bpe_samples.append(text[:take])
            bpe_chars += take
        if seen_docs >= max_docs or seen_chars >= max_chars:
            break

    words = [w for w, c in counts.most_common(max_words) if 2 <= len(w) <= 24 and c >= 2]
    if not words:
        words = ["the", "and", "of", "to", "a", "in", "is", "it", "you", "that"]
        counts.update(words)

    # A heavy-tail word distribution makes the corpus look natural while
    # still giving every frequent word exposure.
    probs = np.array([counts[w] ** 0.55 for w in words], dtype=np.float64)
    probs /= probs.sum()

    tok = _train_bpe(bpe_samples, bpe_vocab)
    word_parts: dict[str, list[bytes]] = {}
    subword_counter: Counter[bytes] = Counter()
    for w in words[: min(len(words), 80_000)]:
        parts = _bpe_parts(tok, w)
        if len(parts) < 2 and len(w) >= 4:
            # Fallback: a prefix and suffix split for words BPE kept whole.
            k = max(1, len(w) // 2)
            parts = [w[:k].encode(), w[k:].encode()]
        if parts:
            word_parts[w] = parts
            subword_counter.update(parts)
    subwords = [s for s, _ in subword_counter.most_common(4000) if s]
    if not subwords:
        subwords = [w.encode("utf-8", errors="replace") for w in words[: min(200, len(words))]]

    pools = {
        "words": words,
        "word_probs": probs,
        "word_counts": dict(counts.most_common(max_words)),
        "word_parts": word_parts,
        "subwords": subwords,
        "sentences": sentences,
        "paragraphs": paragraphs,
        "bpe_vocab": bpe_vocab,
        "stats": {
            "documents": seen_docs,
            "chars": seen_chars,
            "words": len(words),
            "subwords": len(subwords),
            "sentences": len(sentences),
            "paragraphs": len(paragraphs),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(pools, f, protocol=pickle.HIGHEST_PROTOCOL)
    return pools


def load_pools(path: Path) -> dict:
    with path.open("rb") as f:
        return pickle.load(f)


def save_bits(path: Path, bits: np.ndarray) -> str:
    raw = pack_bits(bits)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()
