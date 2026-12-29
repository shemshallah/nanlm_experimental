#!/usr/bin/env python3
"""Build a decontaminated WordNet definition training corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_cl_audit import (  # noqa: E402
    ANCHOR_LEN,
    ROLE_RE,
    WORDNET_URL,
    AnchorFilter,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki-train", required=True)
    ap.add_argument("--audit-blocks", required=True)
    ap.add_argument("--self2-mix", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--seed", type=int, default=20261231)
    a = ap.parse_args()
    cache_dir = Path(a.cache_dir) if a.cache_dir else Path(a.out).parent / "cache_wordnet"
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
    n_wiki = len(raw)
    cal = np.asarray(raw[17_500_000:17_508_192], dtype=np.uint8).tobytes()
    tail = np.asarray(raw[n_wiki - 2_000_000:n_wiki], dtype=np.uint8).tobytes()
    az = np.load(a.audit_blocks)
    audit_bytes = np.asarray(az["bytes"], dtype=np.uint8).tobytes()
    protected = [
        ("wiki_train_calib", cal, 1),
        ("wiki_tail_holdout_2MB", tail, 8),
        ("cl_audit_blocks_v1", audit_bytes, 1),
    ]
    if a.self2_mix:
        self2 = np.asarray(np.memmap(a.self2_mix, mode="r", dtype=np.uint8),
                           dtype=np.uint8).tobytes()
        protected.append(("self2_mix_training", self2, 48))
    af = AnchorFilter(protected)
    zp = cache_dir / "wordnet.zip"
    if not zp.exists():
        import requests
        r = requests.get(WORDNET_URL, timeout=120)
        r.raise_for_status()
        zp.write_bytes(r.content)
    docs = []
    seen = set()
    rejected_role = rejected_anchor = rejected_short = 0
    with zipfile.ZipFile(zp) as z:
        for fn in ["wordnet/data.noun", "wordnet/data.verb",
                   "wordnet/data.adj", "wordnet/data.adv"]:
            if fn not in z.namelist():
                continue
            with z.open(fn) as f:
                for raw_line in f:
                    if raw_line.startswith(b"  "):
                        continue
                    line = raw_line.decode("utf-8", "ignore")
                    if " | " not in line:
                        continue
                    left, gloss = line.split(" | ", 1)
                    toks = left.split()
                    if len(toks) < 5:
                        continue
                    try:
                        wcnt = int(toks[3], 16)
                    except ValueError:
                        continue
                    words = []
                    for i in range(wcnt):
                        idx = 4 + 2 * i
                        if idx < len(toks):
                            words.append(toks[idx].replace("_", " "))
                    if not words:
                        continue
                    gloss = " ".join(gloss.strip().split())
                    if len(gloss) < 12:
                        continue
                    txt = f"{', '.join(words)}: {gloss}"
                    b = txt.encode("utf-8", "ignore") + b"\n"
                    if len(b) < 24:
                        rejected_short += 1
                        continue
                    if ROLE_RE.search(txt):
                        rejected_role += 1
                        continue
                    h = hashlib.sha256(b).digest()
                    if h in seen:
                        continue
                    if af.hits(b):
                        rejected_anchor += 1
                        continue
                    seen.add(h)
                    docs.append((hashlib.sha256(b).hexdigest(), b))
    rng = random.Random(int(a.seed))
    rng.shuffle(docs)
    out = b"".join(b for _, b in docs)
    Path(a.out).write_bytes(out)
    manifest = {
        "version": "wordnet_defs_train_v1",
        "seed": int(a.seed),
        "url": WORDNET_URL,
        "license": "Princeton WordNet 3.0 License",
        "source": "NLTK Princeton WordNet 3.0 data.noun/verb/adj/adv glosses transformed to plain definition text",
        "docs": len(docs),
        "bytes": len(out),
        "sha256": hashlib.sha256(out).hexdigest(),
        "anchor_len": ANCHOR_LEN,
        "anchor_counts": af.counts,
        "protected": [p[0] for p in protected],
        "role_regex": ROLE_RE.pattern,
        "rejected": {
            "short": rejected_short,
            "role_marker": rejected_role,
            "anchor_overlap": rejected_anchor,
        },
    }
    Path(a.manifest).write_text(json.dumps(manifest, indent=2))
    print("WORDNET_CORPUS_BUILT", json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
