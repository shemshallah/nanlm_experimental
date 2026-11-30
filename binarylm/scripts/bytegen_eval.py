#!/usr/bin/env python3
"""Batch evaluation of byte-level top-p generation (never greedy)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from generate import load_model  # noqa: E402
from generate_bytes import decode_bytes  # noqa: E402
from generation_eval import metrics  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--name", action="append", default=None)
    ap.add_argument("--prompts", default="The |In the beginning, |Memory is |It is a truth |When the ")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--temperatures", default="0.3,0.5")
    ap.add_argument("--bytes", type=int, default=32)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--rep-penalty", type=float, default=1.0)
    ap.add_argument("--no-repeat-ngram", type=int, default=0)
    ap.add_argument("--vocab-pools", type=Path, default=Path("artifacts/corpora/pools.pkl"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    names = args.name or [Path(p).parent.name for p in args.checkpoint]
    vocab = set()
    if args.vocab_pools.exists():
        import pickle

        with args.vocab_pools.open("rb") as f:
            pools = pickle.load(f)
        vocab = {w.lower() for w in pools.get("words", [])[:30000]}

    blocks = []
    for name, path in zip(names, args.checkpoint):
        model = load_model(Path(path), device)
        rows = []
        for prompt in args.prompts.split("|"):
            for seed in [int(s) for s in args.seeds.split(",") if s]:
                for temp in [float(t) for t in args.temperatures.split(",") if t]:
                    text = decode_bytes(
                        model,
                        prompt,
                        args.bytes,
                        beam=1,
                        top_p=args.top_p,
                        temperature=temp,
                        rep_penalty=args.rep_penalty,
                        no_repeat_ngram=args.no_repeat_ngram,
                        seed=seed,
                        device=device,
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
        blocks.append({"name": name, "checkpoint": path, "samples": rows})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(blocks, indent=2) + "\n")
    lines = ["# Byte-level top-p generation", ""]
    for b in blocks:
        rs = b["samples"]
        lines += [
            f"## {b['name']}",
            "",
            f"- printable: {np.mean([r['printable'] for r in rs]):.3f}",
            f"- dictionary hit: {np.mean([r['dict_hit'] for r in rs]):.3f}",
            f"- four-gram repetition: {np.mean([r['repetition4'] for r in rs]):.3f}",
            "",
            "| Prompt | Seed | T | Sample |",
            "| --- | ---: | ---: | --- |",
        ]
        for r in rs:
            s = r["sample"].replace("|", "\\|")
            lines.append(f"| `{r['prompt']}` | {r['seed']} | {r['temperature']} | `{s}` |")
        lines.append("")
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out} and {args.out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
