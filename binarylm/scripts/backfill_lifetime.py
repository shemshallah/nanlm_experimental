#!/usr/bin/env python3
"""Backfill lifetime counters in a report produced before v1.1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--init-bits", type=int, default=None)
    ap.add_argument("--init-updates", type=int, default=None)
    args = ap.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    report = json.loads(args.report.read_text())
    init_bits = args.init_bits
    init_updates = args.init_updates
    if init_bits is None:
        init_bits = int(report.get("init_bits", 0))
    if init_updates is None:
        init_updates = int(report.get("init_updates", ck.get("inherited_updates", 0)))
    for row in report.get("rows", []):
        row["lifetime_bits"] = init_bits + int(row.get("bits", 0))
        row["lifetime_updates"] = init_updates + int(row.get("updates", 0))
    for ev in report.get("evals", []):
        ev["lifetime_bits"] = init_bits + int(ev.get("bits", 0))
    final = report.setdefault("final", {})
    final["lifetime_bits"] = init_bits + int(final.get("bits", 0))
    final["lifetime_updates"] = init_updates + int(final.get("updates", 0))
    final["inherited_bits"] = init_bits
    final["inherited_updates"] = init_updates
    report["init_bits"] = init_bits
    report["init_updates"] = init_updates
    if "config" in report:
        report["config"]["scheduler_bits"] = report["config"].get("scheduler_bits")
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps({"init_bits": init_bits, "init_updates": init_updates, "rows": len(report.get("rows", []))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
