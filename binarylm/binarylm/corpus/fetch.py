"""Streaming corpus fetcher.

Usage:
    python -m binarylm.corpus.fetch --raw-dir artifacts/raw
    python -m binarylm.corpus.fetch --raw-dir artifacts/raw --scale 0.05

The fetcher is intentionally boring: it streams one public dataset at a time,
normalizes text, removes the most common Gutenberg boilerplate, assigns a
deterministic train/val/test split, and writes gzipped JSONL.  It never
downloads a dataset that is larger than the per-source cap.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from .sources import SOURCES, Source
from .text import doc_split, normalize_text, strip_gutenberg_boilerplate


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "\n".join(_as_text(v) for v in value)
    if isinstance(value, dict):
        for key in ("text", "content", "abstract", "value"):
            if key in value:
                return _as_text(value[key])
    return str(value)


def _open_writer(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return gzip.open(path, "wt", encoding="utf-8", compresslevel=6)


def fetch_source(
    src: Source,
    raw_dir: Path,
    *,
    scale: float = 1.0,
    max_docs_override: int | None = None,
    force: bool = False,
) -> dict:
    out_path = raw_dir / f"{src.name}.jsonl.gz"
    target_bytes = int(src.target_mb * 1024 * 1024 * scale)
    max_docs = max_docs_override or src.max_docs
    if out_path.exists() and not force:
        existing = out_path.stat().st_size
        # Gzip size is a lower bound on uncompressed text; a completed run is
        # recorded in the manifest, but this quick check makes restarts cheap.
        return {
            "name": src.name,
            "status": "exists",
            "gzip_bytes": existing,
            "path": str(out_path),
        }

    t0 = time.time()
    written = 0
    docs = 0
    skipped = 0
    seen_hashes: set[str] = set()
    tmp_path = out_path.with_suffix(".jsonl.gz.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    try:
        from datasets import load_dataset
    except Exception as e:  # pragma: no cover - environment dependent
        raise RuntimeError("the `datasets` package is required to fetch corpora") from e

    print(
        f"[fetch] {src.name}: {src.path}"
        f"{'/' + src.config if src.config else ''} split={src.split} "
        f"target={target_bytes / 1e6:.0f}MB max_docs={max_docs}",
        flush=True,
    )

    ds = load_dataset(
        src.path,
        src.config,
        split=src.split,
        streaming=True,
        trust_remote_code=False,
    )
    it = iter(ds)
    with _open_writer(tmp_path) as f:
        while docs < max_docs and written < target_bytes:
            try:
                ex = next(it)
            except StopIteration:
                break
            except Exception as e:
                skipped += 1
                if skipped <= 3:
                    print(f"[fetch] {src.name}: skip example ({type(e).__name__}: {e})", flush=True)
                continue
            text = _as_text(ex.get(src.field))
            if not text:
                # Some sources keep the payload under a differently named
                # column; try the common alternatives before giving up.
                for alt in ("text", "content", "abstract", "document"):
                    if alt in ex:
                        text = _as_text(ex.get(alt))
                        if text:
                            break
            if not text:
                skipped += 1
                continue
            if src.kind == "book":
                text = strip_gutenberg_boilerplate(text)
            text = normalize_text(text)
            if len(text) < src.min_chars:
                skipped += 1
                continue
            digest = hashlib.blake2b(text[:4096].encode("utf-8"), digest_size=8).hexdigest()
            if digest in seen_hashes:
                skipped += 1
                continue
            seen_hashes.add(digest)
            doc_id = f"{src.name}:{docs:08d}:{digest}"
            row = {
                "id": doc_id,
                "source": src.name,
                "kind": src.kind,
                "lang": src.lang,
                "split": doc_split(doc_id),
                "text": text,
            }
            line = json.dumps(row, ensure_ascii=False) + "\n"
            f.write(line)
            written += len(line.encode("utf-8"))
            docs += 1
            if docs % 2000 == 0:
                print(
                    f"[fetch] {src.name}: {docs} docs, "
                    f"{written / 1e6:.1f}MB, {time.time() - t0:.1f}s",
                    flush=True,
                )

    if written == 0:
        tmp_path.unlink(missing_ok=True)
        return {"name": src.name, "status": "empty", "docs": 0}

    tmp_path.replace(out_path)
    elapsed = time.time() - t0
    stat = out_path.stat()
    print(
        f"[fetch] {src.name}: done {docs} docs, {written / 1e6:.1f}MB "
        f"uncompressed, {stat.st_size / 1e6:.1f}MB gzip, {elapsed:.1f}s",
        flush=True,
    )
    return {
        "name": src.name,
        "status": "ok",
        "docs": docs,
        "skipped": skipped,
        "uncompressed_bytes": written,
        "gzip_bytes": stat.st_size,
        "seconds": round(elapsed, 2),
        "path": str(out_path),
        "source": {
            "path": src.path,
            "config": src.config,
            "split": src.split,
            "field": src.field,
            "kind": src.kind,
            "lang": src.lang,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch a diverse public-domain corpus.")
    ap.add_argument("--raw-dir", type=Path, default=Path("artifacts/raw"))
    ap.add_argument("--scale", type=float, default=1.0, help="scale all per-source caps")
    ap.add_argument("--sources", default="all", help="comma-separated source names, or all")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    if args.list:
        for s in SOURCES:
            print(f"{s.name:16s} {s.kind:12s} {s.lang:3s} {s.target_mb:6.0f}MB  {s.path}")
        return 0

    if args.sources == "all":
        selected = list(SOURCES)
    else:
        names = {n.strip() for n in args.sources.split(",") if n.strip()}
        selected = [s for s in SOURCES if s.name in names]
        missing = names - {s.name for s in selected}
        if missing:
            print(f"unknown sources: {sorted(missing)}", file=sys.stderr)
            return 2

    raw_dir = args.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "manifest.json"
    manifest = {"sources": {}, "created_at": time.time()}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception:
            pass

    for src in selected:
        try:
            row = fetch_source(
                src,
                raw_dir,
                scale=args.scale,
                force=args.force,
            )
        except Exception as e:
            print(f"[fetch] {src.name}: FAILED {type(e).__name__}: {e}", flush=True)
            row = {"name": src.name, "status": "failed", "error": f"{type(e).__name__}: {e}"}
        manifest["sources"][src.name] = row
        manifest["updated_at"] = time.time()
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"[fetch] {src.name}: {row.get('status')}", flush=True)

    ok = [r for r in manifest["sources"].values() if r.get("status") in ("ok", "exists")]
    total = sum(r.get("uncompressed_bytes", 0) for r in ok)
    print(
        f"[fetch] {len(ok)}/{len(selected)} sources available, "
        f"{total / 1e6:.1f}MB uncompressed",
        flush=True,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
