#!/usr/bin/env python3
"""Carry the last measured gradient norm across accumulation-only log rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    report = json.loads(args.report.read_text())
    last = None
    fixed = 0
    for row in report.get("rows", []):
        gn = row.get("grad_norm", 0.0)
        if gn and gn > 0:
            last = gn
        elif last is not None:
            row["grad_norm"] = last
            fixed += 1
    args.report.write_text(json.dumps(report, indent=2))
    print(f"filled {fixed} accumulation-only grad_norm rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
