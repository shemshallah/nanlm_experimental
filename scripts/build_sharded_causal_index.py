"""Build the production disk-sharded causal byte index."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from binarylm.adapters.sharded_byte_index import build_sharded_index


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--context-bytes", type=int, default=4)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--chunk-records", type=int, default=1_000_000)
    ap.add_argument("--exclude-range", action="append", default=[])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    exclusions = []
    for item in args.exclude_range:
        try:
            lo, hi = map(int, item.split(":"))
        except Exception as exc:
            raise SystemExit(f"invalid exclusion {item!r}; expected START:END") from exc
        exclusions.append((lo, hi))
    manifest = build_sharded_index(
        args.train, args.out, context_bytes=args.context_bytes,
        stride=args.stride, exclude_ranges=exclusions,
        chunk_records=args.chunk_records, overwrite=args.overwrite,
    )
    print(json.dumps({
        "format": manifest["format"],
        "source_sha256": manifest["source_sha256"],
        "records": manifest["total_records"],
        "unique_pairs": manifest["total_unique_pairs"],
        "context_bytes": manifest["context_bytes"],
        "stride": manifest["stride"],
        "exclude_ranges": manifest["exclude_ranges"],
        "output": str(args.out),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
