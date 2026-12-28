#!/usr/bin/env python3
"""Build a fresh dense/diverse public definitions/exposition training corpus.

Sources are Cosmopedia (openstax/stanford/khanacademy/web_samples_v2/stories)
text fields and FineWeb-Edu sample-10BT text, fetched at deterministic public
dataset-server row offsets.  Documents are filtered for role-prompt markers and
48-byte anchor overlap with wiki train-calib, the 2MB wiki tail holdout, the
persistent self2 training corpus, and the reserved cl_audit_blocks_v1 evaluation
blocks.  No assistant/user/human role prompts; text fields only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_cl_audit import (  # noqa: E402
    ANCHOR_LEN,
    ROLE_RE,
    AnchorFilter,
    clean_text,
    fetch_hf_multi,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki-train", required=True)
    ap.add_argument("--self2-mix", required=True)
    ap.add_argument("--audit-blocks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--target-bytes", type=int, default=8_000_000)
    ap.add_argument("--seed", type=int, default=20261229)
    a = ap.parse_args()
    cache_dir = Path(a.cache_dir) if a.cache_dir else Path(a.out).parent / "cache_corpus"
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
    n_wiki = len(raw)
    cal = np.asarray(raw[17_500_000:17_508_192], dtype=np.uint8).tobytes()
    tail = np.asarray(raw[n_wiki - 2_000_000:n_wiki], dtype=np.uint8).tobytes()
    self2 = np.asarray(np.memmap(a.self2_mix, mode="r", dtype=np.uint8),
                       dtype=np.uint8).tobytes()
    az = np.load(a.audit_blocks)
    audit_bytes = np.asarray(az["bytes"], dtype=np.uint8).tobytes()
    af = AnchorFilter([
        ("wiki_train_calib", cal, 1),
        ("wiki_tail_holdout_2MB", tail, 8),
        ("self2_mix_training", self2, 48),
        ("cl_audit_blocks_v1", audit_bytes, 1),
    ])
    source_stats = {}
    docs = []
    rng = random.Random(a.seed)
    for ci, cfg in enumerate(["openstax", "stanford", "khanacademy",
                              "web_samples_v2", "stories"]):
        d, offs = fetch_hf_multi("HuggingFaceTB/cosmopedia", cfg, 4,
                                 a.seed + 131 * (ci + 1), cache_dir, length=80)
        source_stats[f"cosmopedia/{cfg}"] = {"offsets": offs, "rows": len(d)}
        docs.extend(d)
    d, offs = fetch_hf_multi("HuggingFaceFW/fineweb-edu", "sample-10BT", 8,
                             a.seed + 977, cache_dir, length=80)
    source_stats["fineweb-edu/sample-10BT"] = {"offsets": offs, "rows": len(d)}
    docs.extend(d)
    rng.shuffle(docs)
    kept_docs = 0
    rejected_role = rejected_anchor = rejected_short = 0
    parts = []
    total = 0
    seen = set()
    for d in docs:
        txt = clean_text(d.get("text", ""))
        if not txt:
            rejected_short += 1
            continue
        if ROLE_RE.search(txt):
            rejected_role += 1
            continue
        b = txt.encode("utf-8", "ignore").strip() + b"\n\n"
        if af.hits(b):
            rejected_anchor += 1
            continue
        h = hashlib.sha256(b).digest()
        if h in seen:
            continue
        seen.add(h)
        parts.append(b)
        total += len(b)
        kept_docs += 1
        if total >= a.target_bytes:
            break
    out_bytes = b"".join(parts)
    Path(a.out).write_bytes(out_bytes)
    manifest = {
        "version": "cl_train_defs_v1",
        "seed": int(a.seed),
        "target_bytes": int(a.target_bytes),
        "bytes": len(out_bytes),
        "kept_docs": kept_docs,
        "rejected": {"short_or_empty": rejected_short,
                     "role_marker": rejected_role,
                     "anchor_overlap": rejected_anchor},
        "sha256": hashlib.sha256(out_bytes).hexdigest(),
        "anchor_len": ANCHOR_LEN,
        "anchor_counts": af.counts,
        "protected": ["wiki_train_calib", "wiki_tail_holdout_2MB",
                      "self2_mix_training", "cl_audit_blocks_v1"],
        "role_regex": ROLE_RE.pattern,
        "sources": {
            "cosmopedia": {"dataset": "HuggingFaceTB/cosmopedia",
                           "license": "Apache-2.0", "configs": [
                               "openstax", "stanford", "khanacademy",
                               "web_samples_v2", "stories"]},
            "fineweb_edu": {"dataset": "HuggingFaceFW/fineweb-edu",
                            "config": "sample-10BT", "license": "ODC-BY 1.0"},
            "fetch": source_stats,
        },
        "note": "text fields only; no prompt/role templates; fresh public docs decontaminated with 48-byte anchors from protected calib/tail holdout, self2 training corpus, and reserved audit blocks",
    }
    Path(a.manifest).write_text(json.dumps(manifest, indent=2))
    print("CL_TRAIN_CORPUS_BUILT", json.dumps({
        "out": a.out, "bytes": len(out_bytes), "kept_docs": kept_docs,
        "rejected": manifest["rejected"], "sha256": manifest["sha256"],
    }), flush=True)


if __name__ == "__main__":
    sys.exit(main())
