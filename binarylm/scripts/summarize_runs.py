#!/usr/bin/env python3
"""Generic multi-run summary for update-density and environment ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="label:path")
    ap.add_argument("--out", type=Path, default=Path("DENSITY_SUMMARY.md"))
    args = ap.parse_args()
    runs = []
    for spec in args.run:
        label, path = spec.split(":", 1)
        p = Path(path)
        rep = load(p / "report.json")
        cross = load(p / "cross_eval.json")
        alpha = load(p / "alphabet_probe.json")
        bank = load(p / "bank_analysis.json")
        phases = cross.get("phases", [])
        matrix = cross.get("matrix", [])
        scores = matrix[-1].get("scores", {}) if matrix else {}
        last_row = rep.get("rows", [])[-1] if rep.get("rows") else {}
        final = rep.get("final", {})
        banks = {b["name"]: b for b in bank.get("banks", [])}
        causal = bank.get("causal", {})
        runs.append(
            {
                "label": label,
                "path": str(p),
                "final": final,
                "last_row": last_row,
                "phases": phases,
                "scores": scores,
                "alpha": alpha,
                "banks": banks,
                "causal": causal,
            }
        )

    lines = ["# Multi-run summary", ""]
    lines.append("| Run | Bits | Updates | Bits/update | Wall s | Last train bits/bit |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for r in runs:
        f = r["final"]
        bits = f.get("bits", 0)
        updates = f.get("updates", 0)
        bpu = bits / max(1, updates)
        lines.append(
            f"| {r['label']} | {bits:,} | {updates:,} | {bpu:,.0f} | "
            f"{f.get('wall_seconds', 0):.1f} | {r['last_row'].get('loss_bits_per_bit', float('nan')):.4f} |"
        )

    all_phases = []
    for r in runs:
        for p in r["phases"]:
            if p not in all_phases:
                all_phases.append(p)
    if all_phases:
        lines.append("")
        lines.append("## Cross-phase validation (bits/bit, lower is better)")
        lines.append("")
        lines.append("| Run | " + " | ".join(all_phases) + " |")
        lines.append("| --- | " + " | ".join(["---:"] * len(all_phases)) + " |")
        for r in runs:
            lines.append(
                f"| {r['label']} | "
                + " | ".join(
                    "—" if r["scores"].get(p) is None else f"{r['scores'][p]['bits_per_bit']:.4f}"
                    for p in all_phases
                )
                + " |"
            )

    lines.append("")
    lines.append("## Internal alphabet")
    lines.append("")
    lines.append("| Run | Current byte | Current letter+space | Next byte | Cluster NMI | Eff. rank |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for r in runs:
        a = r["alpha"]
        def v(path):
            cur = a
            for key in path:
                if not isinstance(cur, dict):
                    return None
                cur = cur.get(key)
            return cur
        cb = v(["current_byte", "ridge_256", "test_accuracy"])
        cl = v(["current_byte", "ridge_letter_space", "test_accuracy"])
        nb = v(["next_byte", "ridge_256", "test_accuracy"])
        nmi = v(["clusters", "current_byte", "nmi"])
        er = a.get("effective_rank")
        fmt = lambda x: "—" if x is None else f"{x:.4f}"
        lines.append(
            f"| {r['label']} | {fmt(cb)} | {fmt(cl)} | {fmt(nb)} | {fmt(nmi)} | "
            f"{'—' if er is None else f'{er:.2f}'} |"
        )

    lines.append("")
    lines.append("## Banks")
    lines.append("")
    lines.append("| Run | memory rank | deep_r rank | deep_r half-life | deep_r causal Δ |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for r in runs:
        m = r["banks"].get("memory", {})
        d = r["banks"].get("deep_r", {})
        lines.append(
            "| {label} | {mr} | {dr} | {dh} | {dc} |".format(
                label=r["label"],
                mr="—" if not m else f"{m.get('effective_rank', 0):.2f}",
                dr="—" if not d else f"{d.get('effective_rank', 0):.2f}",
                dh="—" if not d else f"{d.get('gate', {}).get('half_life_bits', 0):.1f}",
                dc="—" if not d else f"{r['causal'].get('deep_r', {}).get('delta_vs_baseline', 0):+.4f}",
            )
        )
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
