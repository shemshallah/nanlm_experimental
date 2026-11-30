#!/usr/bin/env python3
"""Build a clean text-only bitstream for generation adaptation.

The packed .bin is the concatenated UTF-8 bytes of the raw documents.  The
trainer unpacks those bytes into bits, so this is the same binary translation
used by the cumulative corpus, without noise or relational layers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from binarylm.corpus.text import iter_documents, normalize_text


def build(raw_dir: Path, out_path: Path, target_bytes: int, split: str, seed: int) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    written = 0
    docs = 0
    with out_path.open("wb") as f:
        for doc in iter_documents(raw_dir, split):
            text = normalize_text(doc.get("text", ""))
            if len(text) < 200:
                continue
            data = text.encode("utf-8", errors="replace")
            if written + len(data) > target_bytes:
                take = target_bytes - written
                if take > 0:
                    data = data[:take]
                    f.write(data)
                    h.update(data)
                    written += len(data)
                break
            f.write(data)
            h.update(data)
            written += len(data)
            docs += 1
    return {
        "bits": written * 8,
        "bytes": written,
        "docs": docs,
        "split": split,
        "seed": seed,
        "sha256": h.hexdigest(),
        "task": "text_only",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("artifacts/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/textcorpora"))
    ap.add_argument("--name", default="cumulative_v2")
    ap.add_argument("--bits", type=int, default=500_000_000)
    ap.add_argument("--val-bits", type=int, default=4_194_304)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    for split, bits in (("train", args.bits), ("val", args.val_bits)):
        stats = build(
            args.raw_dir,
            args.out_dir / f"{args.name}_{split}.bin",
            bits // 8,
            split,
            args.seed,
        )
        (args.out_dir / f"{args.name}_{split}.json").write_text(
            json.dumps(stats, indent=2) + "\n"
        )
        print(json.dumps(stats), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
