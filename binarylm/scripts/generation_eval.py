#!/usr/bin/env python3
"""Systematic bit-level generation evaluation.

Generates continuations for several prompts, seeds and temperatures from one
or more checkpoints, then reports printable fraction, word-likeness,
dictionary hit rate, repetition and teacher-forced text scoring.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from generate import decode, encode, generate, load_model, score_text  # noqa: E402


def metrics(sample: str, vocab: set[str]) -> dict:
    raw = sample.encode("utf-8", errors="replace")
    printable = sum(32 <= b < 127 or b in (9, 10, 13) for b in raw) / max(1, len(raw))
    letters = sum(chr(b).isalpha() for b in raw if b < 128) / max(1, len(raw))
    words = re.findall(r"[A-Za-z]{2,}", sample)
    hits = sum(w.lower() in vocab for w in words)
    ngrams = [sample[i : i + 4] for i in range(max(0, len(sample) - 3))]
    rep = 1.0 - len(set(ngrams)) / max(1, len(ngrams))
    return {
        "length": len(sample),
        "printable": printable,
        "letters": letters,
        "words": len(words),
        "dict_hit": hits / max(1, len(words)),
        "repetition4": rep,
        "replacement_chars": sample.count("\ufffd"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--name", action="append", default=None)
    ap.add_argument("--prompts", default="The |In the beginning, |Memory is |It is a truth |When the ")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--temperatures", default="0.6,0.8")
    ap.add_argument("--bytes", type=int, default=32)
    ap.add_argument("--score-text", default="The history of human knowledge is a history of memory and of the tools that carry it.")
    ap.add_argument("--vocab-pools", type=Path, default=Path("artifacts/corpora/pools.pkl"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    names = args.name or [Path(p).parent.name for p in args.checkpoint]
    vocab: set[str] = set()
    if args.vocab_pools.exists():
        with args.vocab_pools.open("rb") as f:
            pools = pickle.load(f)
        vocab = {w.lower() for w in pools.get("words", [])[:30000]}

    results = []
    for name, path in zip(names, args.checkpoint):
        model = load_model(Path(path), device)
        score = score_text(model, args.score_text, device)
        rows = []
        for prompt in args.prompts.split("|"):
            for seed in [int(s) for s in args.seeds.split(",") if s]:
                for temp in [float(t) for t in args.temperatures.split(",") if t]:
                    text = generate(
                        model,
                        prompt,
                        args.bytes * 8,
                        temp,
                        seed,
                        device,
                    )
                    row = {
                        "prompt": prompt,
                        "seed": seed,
                        "temperature": temp,
                        "sample": text,
                        **metrics(text, vocab),
                    }
                    rows.append(row)
                    print(json.dumps({k: v for k, v in row.items() if k != "sample"}), flush=True)
        results.append({"name": name, "checkpoint": path, "score": score, "samples": rows})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    lines = ["# Bit-level generation evaluation", ""]
    for block in results:
        lines.append(f"## {block['name']}")
        lines.append("")
        lines.append(f"Teacher-forced score: `{block['score']}`")
        lines.append("")
        lines.append("| Prompt | Seed | T | Sample | Printable | Dict hit | Rep4 |")
        lines.append("| --- | ---: | ---: | --- | ---: | ---: | ---: |")
        for r in block["samples"]:
            sample = r["sample"].replace("\n", "\\n").replace("|", "\\|")
            lines.append(
                f"| `{r['prompt']}` | {r['seed']} | {r['temperature']} | "
                f"`{sample}` | {r['printable']:.2f} | {r['dict_hit']:.2f} | "
                f"{r['repetition4']:.2f} |"
            )
        lines.append("")
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out} and {args.out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
