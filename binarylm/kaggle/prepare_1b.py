#!/usr/bin/env python3
"""Prepare a 1B-token FineWeb/DCLM dataset for Kaggle.

Run in a Kaggle CPU notebook with Internet enabled.  It streams FineWeb-Edu and
DCLM, trains a 32k byte-level BPE, and writes uint16 token shards plus the
token-bytes mapping needed by the bit-focal model.
"""

from __future__ import annotations

import argparse
import array
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer, Tokenizer


def stream(name: str, config: str | None):
    kwargs = {"split": "train", "streaming": True}
    if config:
        kwargs["name"] = config
    return load_dataset(name, **kwargs)


def write_text(out: Path, target_chars: int, shard_chars: int = 256_000_000):
    sources = [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", 0.60),
        ("mlfoundations/dclm-baseline-1.0", None, 0.40),
    ]
    total = 0
    shard = 0
    buf = bytearray()

    def flush():
        nonlocal shard, buf
        if not buf:
            return
        path = out / "text" / f"shard_{shard:03d}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf)
        print(f"[text] {path} {len(buf)/1e6:.0f}MB", flush=True)
        shard += 1
        buf = bytearray()

    for name, config, share in sources:
        target = int(target_chars * share)
        got = 0
        try:
            ds = stream(name, config)
        except Exception as exc:  # noqa: BLE001
            print(f"[text] skip {name}: {exc}", flush=True)
            continue
        for doc in ds:
            b = doc.get("text", "").encode("utf-8", errors="replace")
            buf.extend(b)
            got += len(b)
            total += len(b)
            if len(buf) >= shard_chars:
                flush()
            if got >= target:
                break
        flush()
        print(f"[text] {name} {got/1e6:.0f}MB", flush=True)
    print(f"[text] total {total/1e6:.0f}MB", flush=True)


def train_tokenizer(out: Path, vocab: int):
    files = sorted((out / "text").glob("*.txt"))[:2]
    tok = ByteLevelBPETokenizer()
    tok.train(
        [str(p) for p in files],
        vocab_size=vocab,
        min_frequency=2,
        special_tokens=["<pad>"],
    )
    path = out / "tokenizer.json"
    tok.save(str(path))
    print(f"[tok] {path} vocab {tok.get_vocab_size()}", flush=True)
    return Tokenizer.from_file(str(path))


def tokenize(out: Path, tok: Tokenizer, target_tokens: int, shard_tokens: int = 100_000_000):
    ids = array.array("H")
    total = 0
    shard = 0

    def flush():
        nonlocal shard, ids
        if not ids:
            return
        path = out / "tokens" / f"shard_{shard:03d}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.frombuffer(ids, dtype=np.uint16))
        print(f"[tok] {path} {len(ids)/1e6:.0f}M", flush=True)
        shard += 1
        ids = array.array("H")

    for path in sorted((out / "text").glob("*.txt")):
        with path.open("rb") as f:
            while True:
                chunk = f.read(4_000_000)
                if not chunk:
                    break
                enc = tok.encode(chunk.decode("utf-8", errors="ignore"))
                ids.extend(enc.ids)
                total += len(enc.ids)
                if len(ids) >= shard_tokens:
                    flush()
                if total >= target_tokens:
                    break
        if total >= target_tokens:
            break
    flush()
    print(f"[tok] total {total/1e6:.0f}M tokens", flush=True)
    return total


def token_bytes(out: Path, tok: Tokenizer):
    data = []
    for i in range(tok.get_vocab_size()):
        try:
            data.append(tok.decode([i]).encode("utf-8").hex())
        except Exception:  # noqa: BLE001
            data.append("")
    (out / "token_bytes.json").write_text(json.dumps(data))
    print(f"[tok] token_bytes {len(data)}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=1_000_000_000)
    ap.add_argument("--chars-per-token", type=float, default=4.0)
    ap.add_argument("--vocab", type=int, default=32_000)
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working/binarylm_1b"))
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    write_text(args.out, int(args.tokens * args.chars_per_token))
    tok = train_tokenizer(args.out, args.vocab)
    total = tokenize(args.out, tok, args.tokens)
    token_bytes(args.out, tok)
    manifest = {
        "tokens": total,
        "vocab": tok.get_vocab_size(),
        "source": "FineWeb-Edu sample-10BT (60%) + DCLM baseline (40%)",
        "tokenizer": "byte-level BPE 32k",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    metadata = {
        "title": "BinaryLM 1B FineWeb DCLM 32k",
        "id": "shem42/binarylm-1b-fineweb-dclm-32k",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (args.out / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"[done] {args.out} {total/1e9:.2f}B tokens", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
