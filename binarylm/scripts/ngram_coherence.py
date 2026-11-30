#!/usr/bin/env python3
"""Word n-gram coherence of generated samples against the raw corpus.

For each sample we count the fraction of generated word bigrams, trigrams and
four-grams that occur in a reference corpus.  This is a local-composition
metric: unigram dictionary hit alone cannot distinguish word salad from
plausible phrases.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import re
from pathlib import Path

TOKEN = re.compile(r"[a-z']+")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def build_ngrams(raw_dir: Path, sources: list[str], max_tokens: int):
    grams = {n: set() for n in (1, 2, 3, 4)}
    seen = 0
    for name in sources:
        path = raw_dir / f"{name}.jsonl.gz"
        if not path.exists():
            continue
        with gzip.open(path, "rt") as f:
            for line in f:
                words = tokens(json.loads(line)["text"])
                seen += len(words)
                for n in (1, 2, 3, 4):
                    for i in range(len(words) - n + 1):
                        grams[n].add(tuple(words[i : i + n]))
                if seen >= max_tokens:
                    break
        if seen >= max_tokens:
            break
    return grams, seen


def score(grams, prompt: str, sample: str) -> dict[str, float]:
    pw = tokens(prompt)
    words = pw + tokens(sample)
    out = {}
    for n in (2, 3, 4):
        total = hit = 0
        for i in range(len(words) - n + 1):
            if i + n - 1 < len(pw):
                continue
            total += 1
            hit += tuple(words[i : i + n]) in grams[n]
        out[str(n)] = hit / max(1, total)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("artifacts/raw"))
    ap.add_argument("--sources", default="fineweb,gutenberg,pg19")
    ap.add_argument("--max-tokens", type=int, default=800_000)
    ap.add_argument("--samples", action="append", required=True, help="name=glob")
    ap.add_argument("--prompts", default=None, help="pipe-separated prompt whitelist")
    ap.add_argument("--temperatures", default=None, help="comma-separated temperature whitelist")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    grams, seen = build_ngrams(
        args.raw_dir, args.sources.split(","), args.max_tokens
    )
    print(f"[ngram] reference tokens {seen} 4-grams {len(grams[4])}")

    prompts = set(args.prompts.split("|")) if args.prompts else None
    temps = {float(t) for t in args.temperatures.split(",")} if args.temperatures else None
    out = {
        "reference_tokens": seen,
        "prompts": sorted(prompts) if prompts else None,
        "temperatures": sorted(temps) if temps else None,
        "groups": {},
    }
    for spec in args.samples:
        name, pattern = spec.split("=", 1)
        rows = []
        for path in sorted(glob.glob(pattern)):
            d = json.loads(Path(path).read_text())
            if prompts is not None and d["prompt"] not in prompts:
                continue
            if temps is not None and float(d.get("temperature", 0.0)) not in temps:
                continue
            rows.append((float(d.get("temperature", 0.0)), score(grams, d["prompt"], d["sample"])))
        group = {}
        for n in ("2", "3", "4"):
            for temp in sorted({r[0] for r in rows}):
                vals = [r[1][n] for r in rows if r[0] == temp]
                group[f"{n}gram_t{temp}"] = sum(vals) / max(1, len(vals))
        out["groups"][name] = group
        print(name, {k: round(v, 3) for k, v in group.items()})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
