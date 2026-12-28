#!/usr/bin/env python3
"""Build decontaminated public continual-learning audit blocks.

Produces fixed 8192-byte blocks (four 2048-byte evaluation segments each) from
fresh public definition/text sources plus old zero-retrieval grounding splits.
Every candidate is filtered for role-prompt markers and checked for 48-byte
anchor overlap against wiki train-calib, the 2MB wiki tail holdout, and the
self2 training corpus.  Protected anchors are sampled on fixed strides; all
sliding 48-byte windows of accepted documents/blocks are tested (self2 stride
48 therefore rejects any >=96-byte copied span, wiki calib/tail strides 1/8
reject any >=56-byte copied span).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import requests

ANCHOR_LEN = 48
BLOCK_BYTES = 8192
ROLE_RE = re.compile(
    r"(?im)^\s*(?:user|assistant|human|system|ai)\s*:"
    r"|<\|\s*(?:user|assistant|system|human)\s*\|>"
    r"|\[/?INST\]|###\s*(?:instruction|response)\b")
HF_ROWS = "https://datasets-server.huggingface.co/rows"
HF_SPLITS = "https://datasets-server.huggingface.co/splits"
WORDNET_URL = ("https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/"
               "packages/corpora/wordnet.zip")
GROUNDING_FILES = [
    ("grounding_external", "external_val.raw"),
    ("grounding_fineweb_edu", "fineweb_edu_val.raw"),
    ("grounding_openwebmath", "openwebmath_val.raw"),
    ("grounding_cosmo_openstax", "cosmo_openstax_val.raw"),
    ("grounding_cosmo_khan", "cosmo_khan_val.raw"),
]


def h48(window: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(window, digest_size=8).digest(), "big")


class AnchorFilter:
    def __init__(self, protected: list[tuple[str, bytes, int]]):
        self.union: set[int] = set()
        self.counts: dict[str, int] = {}
        for name, data, stride in protected:
            n = 0
            for off in range(0, max(0, len(data) - ANCHOR_LEN + 1), int(stride)):
                self.union.add(h48(data[off:off + ANCHOR_LEN]))
                n += 1
            self.counts[name] = int(n)
        print("ANCHORS", json.dumps(self.counts), "union", len(self.union),
              flush=True)

    def hits(self, data: bytes) -> int:
        n = len(data) - ANCHOR_LEN + 1
        if n <= 0:
            return 0
        hits = 0
        u = self.union
        for off in range(n):
            if h48(data[off:off + ANCHOR_LEN]) in u:
                hits += 1
                if hits >= 1:
                    return hits
        return hits


def clean_text(raw: str) -> str:
    s = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    s = s.strip()
    if len(s.encode("utf-8", "ignore")) < 64:
        return ""
    if ROLE_RE.search(s):
        return ""
    return s


def add_blocks_from_stream(stream_chunks: list[tuple[str, bytes]],
                           task: str, n_blocks: int, af: AnchorFilter,
                           max_scan_chunks: int = 200000) -> list[dict]:
    """Concatenate clean chunks and slice non-overlapping clean 8KB blocks."""
    out = []
    buf = bytearray()
    buf_prov: list[tuple[int, int, str]] = []
    # (start_offset, end_offset, provenance_string) in current buf
    cur_start = 0
    scanned = 0
    for prov, raw in stream_chunks:
        scanned += 1
        if scanned > max_scan_chunks:
            break
        if not clean_text(raw.decode("utf-8", "ignore")):
            continue
        b = raw.strip() + b"\n\n"
        if af.hits(b):
            continue
        start = len(buf)
        buf.extend(b)
        buf_prov.append((start, len(buf), prov))
        while len(buf) >= BLOCK_BYTES and len(out) < n_blocks:
            chunk = bytes(buf[:BLOCK_BYTES])
            del buf[:BLOCK_BYTES]
            # Shift provenance ranges.
            new_prov = []
            for s, e, p in buf_prov:
                ns, ne = s - BLOCK_BYTES, e - BLOCK_BYTES
                if ne > 0:
                    new_prov.append((max(0, ns), ne, p))
            buf_prov = new_prov
            if ROLE_RE.search(chunk.decode("utf-8", "ignore")):
                continue
            if af.hits(chunk):
                continue
            h = hashlib.sha256(chunk).hexdigest()
            provs = sorted({p for s, e, p in buf_prov if s < BLOCK_BYTES and e > 0})
            # Provenance of the removed block is not in buf_prov anymore; use
            # the last chunk's provenance fallback via caller-supplied metadata.
            out.append({
                "name": f"{task}_{len(out)}",
                "task": task,
                "sha256": h,
                "owner": provs[0] if provs else prov,
                "bytes": chunk,
            })
        if len(out) >= n_blocks:
            break
    return out


def blocks_from_docs(docs: list[dict], task: str, n_blocks: int,
                     af: AnchorFilter) -> list[dict]:
    """Build clean non-overlapping blocks from ordered cleaned docs with provenance."""
    out = []
    buf = bytearray()
    buf_prov = []
    for di, d in enumerate(docs):
        txt = clean_text(d["text"])
        if not txt:
            continue
        b = txt.encode("utf-8", "ignore").strip() + b"\n\n"
        if af.hits(b):
            continue
        start = len(buf)
        buf.extend(b)
        buf_prov.append((start, len(buf), str(d.get("id", di))))
        while len(buf) >= BLOCK_BYTES and len(out) < n_blocks:
            chunk = bytes(buf[:BLOCK_BYTES])
            owners = []
            for s, e, p in buf_prov:
                if s < BLOCK_BYTES and e > 0:
                    owners.append(p)
            del buf[:BLOCK_BYTES]
            new_prov = []
            for s, e, p in buf_prov:
                ns, ne = s - BLOCK_BYTES, e - BLOCK_BYTES
                if ne > 0:
                    new_prov.append((max(0, ns), ne, p))
            buf_prov = new_prov
            if ROLE_RE.search(chunk.decode("utf-8", "ignore")):
                continue
            if af.hits(chunk):
                continue
            out.append({
                "name": f"{task}_{len(out)}",
                "task": task,
                "sha256": hashlib.sha256(chunk).hexdigest(),
                "provenance": owners,
                "source": d.get("source", ""),
                "bytes": chunk,
            })
        if len(out) >= n_blocks:
            break
    return out


def fetch_hf_rows(dataset: str, config: str, split: str, offset: int,
                  length: int, cache_dir: Path) -> list[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(
        f"{dataset}|{config}|{split}|{offset}|{length}".encode()).hexdigest()[:20]
    fp = cache_dir / f"hf_{key}.json"
    if fp.exists():
        d = json.loads(fp.read_text())
    else:
        r = requests.get(HF_ROWS, params={
            "dataset": dataset, "config": config, "split": split,
            "offset": int(offset), "length": int(length)}, timeout=120)
        r.raise_for_status()
        d = r.json()
        fp.write_text(json.dumps(d))
    rows = []
    for item in d.get("rows", []):
        row = item.get("row", {})
        txt = row.get("text", "")
        if not isinstance(txt, str):
            continue
        docs = []
        rid = row.get("id")
        if rid is None:
            rid = f"{dataset}:{config}:{offset + int(item.get('row_idx', 0))}"
        rows.append({"id": str(rid), "text": txt,
                     "source": f"{dataset}/{config}/{split}@{offset}"})
    return rows, int(d.get("num_rows_total", 0))


def fetch_hf_multi(dataset: str, config: str, n_offsets: int, seed: int,
                   cache_dir: Path, length: int = 25) -> tuple[list[dict], list[int]]:
    probe = fetch_hf_rows(dataset, config, "train", 0, 1, cache_dir)
    total = probe[1] if isinstance(probe, tuple) else 0
    if total <= 0:
        total = 100000
    rng = random.Random(seed)
    max_off = max(1, total - length - 1)
    offsets = []
    for _ in range(n_offsets):
        offsets.append(int(rng.randrange(0, max_off)))
    docs = []
    seen = set()
    for off in offsets:
        rows, _ = fetch_hf_rows(dataset, config, "train", off, length, cache_dir)
        for d in rows:
            k = hashlib.sha256(d["text"].encode("utf-8", "ignore")).digest()
            if k in seen:
                continue
            seen.add(k)
            docs.append(d)
    return docs, offsets


def wordnet_docs(cache_dir: Path) -> list[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    zp = cache_dir / "wordnet.zip"
    if not zp.exists():
        r = requests.get(WORDNET_URL, timeout=120)
        r.raise_for_status()
        zp.write_bytes(r.content)
    docs = []
    with zipfile.ZipFile(zp) as z:
        for fn in ["wordnet/data.noun", "wordnet/data.verb",
                   "wordnet/data.adj", "wordnet/data.adv"]:
            if fn not in z.namelist():
                continue
            with z.open(fn) as f:
                for lineno, raw in enumerate(f):
                    if raw.startswith(b"  "):
                        continue
                    try:
                        line = raw.decode("utf-8", "ignore")
                    except Exception:
                        continue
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
                    docs.append({
                        "id": f"wn:{toks[0]}-{toks[1]}-{toks[2]}",
                        "text": txt,
                        "source": f"NLTK Princeton-WordNet-3.0/{fn}",
                    })
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki-train", required=True)
    ap.add_argument("--self2-mix", required=True)
    ap.add_argument("--grounding-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--n-blocks", type=int, default=4,
                    help="blocks per new task and per grounding split")
    ap.add_argument("--seed", type=int, default=20261228)
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(a.cache_dir) if a.cache_dir else out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
    n_wiki = len(raw)
    cal_lo, cal_hi = 17_500_000, 17_508_192
    tail_bytes = 2_000_000
    calib = np.asarray(raw[cal_lo:cal_hi], dtype=np.uint8).tobytes()
    tail = np.asarray(raw[n_wiki - tail_bytes:n_wiki], dtype=np.uint8).tobytes()
    self2 = np.memmap(a.self2_mix, mode="r", dtype=np.uint8)
    self2_bytes = np.asarray(self2, dtype=np.uint8).tobytes()
    af = AnchorFilter([
        ("wiki_train_calib", calib, 1),
        ("wiki_tail_holdout_2MB", tail, 8),
        ("self2_mix_training", self2_bytes, 48),
    ])

    all_blocks = []
    # Old zero-retrieval grounding splits: all four disjoint 8KB blocks per 32KB file.
    grounding_dir = Path(a.grounding_dir)
    for task, fn in GROUNDING_FILES:
        p = grounding_dir / fn
        if not p.exists():
            raise FileNotFoundError(p)
        data = p.read_bytes()
        kept = 0
        for bi in range(min(4, len(data) // BLOCK_BYTES)):
            chunk = data[bi * BLOCK_BYTES:(bi + 1) * BLOCK_BYTES]
            if ROLE_RE.search(chunk.decode("utf-8", "ignore")) or af.hits(chunk):
                continue
            all_blocks.append({
                "name": f"{task}_{kept}", "task": task,
                "sha256": hashlib.sha256(chunk).hexdigest(),
                "source": f"nanlm-general-grounding-mix/{fn}@{bi * BLOCK_BYTES}",
                "provenance": [f"{fn}@{bi * BLOCK_BYTES}"],
                "bytes": chunk,
            })
            kept += 1

    # New public definition/text blocks.
    wn = wordnet_docs(cache_dir)
    print("WORDNET_DOCS", len(wn), flush=True)
    wblocks = blocks_from_docs(wn, "new_wordnet_defs", a.n_blocks, af)
    all_blocks.extend(wblocks)

    cosmo_docs, cosmo_offsets = [], {}
    for ci, cfg in enumerate(["openstax", "stanford", "khanacademy", "web_samples_v2"]):
        docs, offs = fetch_hf_multi("HuggingFaceTB/cosmopedia", cfg, 2,
                                    a.seed + 101 * (ci + 1), cache_dir, length=20)
        cosmo_offsets[cfg] = offs
        cosmo_docs.extend(docs)
    print("COSMO_DOCS", len(cosmo_docs), cosmo_offsets, flush=True)
    cblocks = blocks_from_docs(cosmo_docs, "new_cosmo_defs_text", a.n_blocks, af)
    all_blocks.extend(cblocks)

    fw_docs, fw_offsets = fetch_hf_multi(
        "HuggingFaceFW/fineweb-edu", "sample-10BT", 4, a.seed + 777,
        cache_dir, length=20)
    print("FINEWEB_DOCS", len(fw_docs), fw_offsets, flush=True)
    fblocks = blocks_from_docs(fw_docs, "new_fineweb_edu_text", a.n_blocks, af)
    all_blocks.extend(fblocks)

    names = [b["name"] for b in all_blocks]
    tasks = [b["task"] for b in all_blocks]
    arr = np.stack([np.frombuffer(b["bytes"], dtype=np.uint8)
                    for b in all_blocks], axis=0)
    np.savez_compressed(out_dir / "cl_audit_blocks_v1.npz",
                        names=np.array(names), tasks=np.array(tasks), bytes=arr)
    manifest = {
        "version": "cl_audit_v1",
        "seed": int(a.seed),
        "block_bytes": BLOCK_BYTES,
        "anchor_len": ANCHOR_LEN,
        "protected": {
            "wiki_train_calib_span": [cal_lo, cal_hi],
            "wiki_tail_holdout_2MB_span": [n_wiki - tail_bytes, n_wiki],
            "self2_mix_training": [0, int(len(self2))],
        },
        "anchor_stride": {
            "wiki_train_calib": 1, "wiki_tail_holdout_2MB": 8,
            "self2_mix_training": 48,
        },
        "anchor_counts": af.counts,
        "filters": {
            "role_markers": ROLE_RE.pattern,
            "guide": "text-only public sources; text field only for Cosmopedia/FineWeb; no prompt field; no assistant/user/human role formatting",
        },
        "sources": {
            "wordnet": {"url": WORDNET_URL, "license": "Princeton WordNet 3.0 License"},
            "cosmopedia": {"dataset": "HuggingFaceTB/cosmopedia", "license": "Apache-2.0",
                           "configs": ["openstax", "stanford", "khanacademy", "web_samples_v2"],
                           "offsets": cosmo_offsets, "rows_per_offset": 20},
            "fineweb_edu": {"dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT",
                            "license": "ODC-BY 1.0", "offsets": fw_offsets,
                            "rows_per_offset": 20},
            "grounding": {"dataset": "shem42/nanlm-general-grounding-mix",
                          "files": [fn for _, fn in GROUNDING_FILES]},
        },
        "blocks": [{k: v for k, v in b.items() if k != "bytes"} for b in all_blocks],
        "task_counts": {t: int(sum(1 for x in tasks if x == t))
                        for t in sorted(set(tasks))},
    }
    (out_dir / "cl_audit_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("AUDIT_BUILT", json.dumps({
        "blocks": len(all_blocks),
        "task_counts": manifest["task_counts"],
        "npz": str(out_dir / "cl_audit_blocks_v1.npz"),
        "manifest": str(out_dir / "cl_audit_manifest.json"),
    }), flush=True)


if __name__ == "__main__":
    sys.exit(main())
