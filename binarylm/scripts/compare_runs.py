#!/usr/bin/env python3
"""Compare two BinaryLM runs (e.g. sequential v1.0 vs cumulative v1.1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _last_eval(report: dict, phase: str | None = None) -> dict:
    evals = report.get("evals", [])
    if phase is not None:
        evals = [e for e in evals if e.get("phase") == phase]
    return evals[-1] if evals else {}


def _metric(e: dict, path: list[str], default=None):
    cur = e
    for p in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(p)
    return default if cur is None else cur


def _fmt(v, digits=4):
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return "—" if v is None else str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True, help="baseline report.json")
    ap.add_argument("--b", type=Path, required=True, help="new report.json")
    ap.add_argument("--label-a", default="v1.0")
    ap.add_argument("--label-b", default="v1.1")
    ap.add_argument("--out", type=Path, default=Path("COMPARISON.md"))
    args = ap.parse_args()
    a = json.loads(args.a.read_text())
    b = json.loads(args.b.read_text())
    ea = _last_eval(a)
    eb = _last_eval(b)
    rows = [
        ("Total bits", a.get("final", {}).get("bits"), b.get("final", {}).get("bits"), "{:,}"),
        ("Wall seconds", a.get("final", {}).get("wall_seconds"), b.get("final", {}).get("wall_seconds"), "{:.1f}"),
        ("Updates", a.get("final", {}).get("updates"), b.get("final", {}).get("updates"), "{:,}"),
        ("Phase-val bits/bit", _metric(ea, ["phase_val", "bits_per_bit"]), _metric(eb, ["phase_val", "bits_per_bit"]), "{:.4f}"),
        ("Clean byte top-1", _metric(ea, ["text", "clean_context", "byte_top1"]), _metric(eb, ["text", "clean_context", "byte_top1"]), "{:.4f}"),
        ("Clean byte top-5", _metric(ea, ["text", "clean_context", "byte_top5"]), _metric(eb, ["text", "clean_context", "byte_top5"]), "{:.4f}"),
        ("Mixed byte top-1", _metric(ea, ["text", "mixed_context", "byte_top1"]), _metric(eb, ["text", "mixed_context", "byte_top1"]), "{:.4f}"),
        ("Clean space AUC", _metric(ea, ["text", "clean_context", "space_auc"]), _metric(eb, ["text", "clean_context", "space_auc"]), "{:.4f}"),
        ("Mixed space AUC", _metric(ea, ["text", "mixed_context", "space_auc"]), _metric(eb, ["text", "mixed_context", "space_auc"]), "{:.4f}"),
    ]
    lines = [f"# {args.label_a} vs {args.label_b}", ""]
    lines.append(f"| Metric | {args.label_a} | {args.label_b} | Δ |")
    lines.append("| --- | ---: | ---: | ---: |")
    for name, va, vb, fmt in rows:
        try:
            sa = fmt.format(va) if va is not None else "—"
            sb = fmt.format(vb) if vb is not None else "—"
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                d = vb - va
                sd = f"{d:+.4f}" if isinstance(d, float) else f"{d:+,}"
            else:
                sd = "—"
        except Exception:
            sa, sb, sd = str(va), str(vb), "—"
        lines.append(f"| {name} | {sa} | {sb} | {sd} |")
    lines.append("")
    args.out.write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
