#!/usr/bin/env python3
"""Train a train-only byte-level BPE vocabulary for the v7 streaming tokenizer.

Reads only train splits (Wiki train excluding calibration span/holdout and
general-train files), trains a 16K ByteLevel BPE tokenizer with HuggingFace
``tokenizers``, converts the vocabulary to raw token byte strings, and saves
the compact JSON used by ``StreamingSubwordTokenizer``.
"""
from __future__ import annotations
import argparse, base64, json, random
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


BYTE_DECODER = {v: k for k, v in bytes_to_unicode().items()}


def token_bytes(token: str) -> bytes:
    out = bytearray()
    for ch in token:
        if ch not in BYTE_DECODER:
            return b""
        out.append(BYTE_DECODER[ch])
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki-train", default="/home/ubuntu/data/v3data/wiki.train.raw")
    ap.add_argument("--general-dir", default="/home/ubuntu/data/general_train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab-size", type=int, default=16385)
    ap.add_argument("--wiki-mb", type=float, default=12.0)
    ap.add_argument("--general-mb", type=float, default=12.0)
    ap.add_argument("--chunk-kb", type=int, default=128)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--cal-lo", type=int, default=17_500_000)
    ap.add_argument("--cal-hi", type=int, default=17_508_192)
    a = ap.parse_args()
    rng = random.Random(7)
    chunk = int(a.chunk_kb) * 1024
    texts = []
    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
    L = len(raw)
    need = int(a.wiki_mb * 1024 * 1024)
    got = 0; tries = 0
    while got < need and tries < 10000:
        tries += 1
        off = rng.randrange(0, max(1, L - a.holdout_bytes - chunk - 1))
        if off + chunk > a.cal_lo and off < a.cal_hi:
            continue
        s = raw[off:off + chunk].tobytes().decode("utf-8", errors="ignore")
        if len(s) < chunk // 4:
            continue
        texts.append(s); got += chunk
    gneed = int(a.general_mb * 1024 * 1024)
    files = sorted(Path(a.general_dir).glob("train_*.raw"))
    gf = []
    for fp in files:
        arr = np.memmap(fp, mode="r", dtype=np.uint8)
        if len(arr) > chunk * 2:
            gf.append((fp.name, arr))
    if gf:
        per = max(1, gneed // len(gf))
    for name, arr in gf:
        g2 = 0; t2 = 0
        while g2 < per and t2 < 2000:
            t2 += 1
            off = rng.randrange(0, max(1, len(arr) - chunk - 1))
            s = arr[off:off + chunk].tobytes().decode("utf-8", errors="ignore")
            if len(s) < chunk // 4:
                continue
            texts.append(s); g2 += chunk
    print(f"TOKENIZER_CORPUS texts={len(texts)} wiki_bytes~={got} general_bytes~={sum(len(t.encode('utf-8',errors='ignore')) for t in texts[-len(gf)*int((gneed//max(1,len(gf)))//chunk):] if True) if False else gneed}", flush=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=int(a.vocab_size), min_frequency=2, show_progress=False,
        special_tokens=[], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts, trainer=trainer, length=len(texts))
    vocab = tok.get_vocab()
    by_id = sorted(vocab.items(), key=lambda kv: kv[1])
    seen = set()
    token_list = []
    for s, _ in by_id:
        b = token_bytes(s)
        if not b or len(b) > 32 or b in seen:
            continue
        seen.add(b); token_list.append(b)
    for b in range(256):
        t = bytes([b])
        if t not in seen:
            seen.add(t); token_list.append(t)
    if len(token_list) > 16384:
        token_list = token_list[:16384]
    out = {
        "format": "sscf-v7-stream-tokenizer-v1",
        "partial_buckets": 16384,
        "max_pending_len": 32,
        "vocab_size": len(token_list),
        "vocab_b64": [base64.b64encode(t).decode("ascii") for t in token_list],
        "meta": {"source": "train-only Wiki + general_train", "bpe_vocab_size_requested": int(a.vocab_size)},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out) + "\n")
    lens = [len(t) for t in token_list]
    print(json.dumps({"status": "V7_TOKENIZER_DONE", "out": a.out, "vocab": len(token_list),
                      "max_len": max(lens), "mean_len": sum(lens) / len(lens)}), flush=True)


if __name__ == "__main__":
    main()
