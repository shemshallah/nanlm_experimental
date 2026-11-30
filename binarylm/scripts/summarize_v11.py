#!/usr/bin/env python3
"""Summarise the v1.0 / v1.1-2048 / v1.1-512 runs into one table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PHASES = [
    "phase1_letters",
    "phase2_bytes",
    "phase3_subwords",
    "phase4_interleaved",
    "phase5_sentences",
    "phase6_paragraphs",
    "cumulative_v1",
]


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def cross_scores(run_dir: Path) -> dict:
    c = load(run_dir / "cross_eval.json")
    rows = c.get("matrix", [])
    if not rows:
        return {}
    last = rows[-1]
    return {k: v.get("bits_per_bit") for k, v in last.get("scores", {}).items()}


def alphabet(run_dir: Path) -> dict:
    a = load(run_dir / "alphabet_probe.json")
    return {
        "current_256": a.get("current_byte", {}).get("ridge_256", {}).get("test_accuracy"),
        "current_28": a.get("current_byte", {}).get("ridge_letter_space", {}).get("test_accuracy"),
        "next_256": a.get("next_byte", {}).get("ridge_256", {}).get("test_accuracy"),
        "nmi": a.get("clusters", {}).get("current_byte", {}).get("nmi"),
        "rank": a.get("effective_rank"),
    }


def bank(run_dir: Path) -> dict:
    b = load(run_dir / "bank_analysis.json")
    out = {}
    for row in b.get("banks", []):
        out[row["name"]] = {
            "rank": row.get("effective_rank"),
            "half": row.get("gate", {}).get("half_life_bits"),
            "causal": b.get("causal", {}).get(row["name"], {}).get("delta_vs_baseline"),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v10", type=Path, default=Path("artifacts/run"))
    ap.add_argument("--run2048", type=Path, default=Path("artifacts/run_cum2048"))
    ap.add_argument("--run512", type=Path, default=Path("artifacts/run_cum512"))
    ap.add_argument("--out", type=Path, default=Path("V11_SUMMARY.md"))
    args = ap.parse_args()

    runs = {
        "v1.0": args.v10,
        "v1.1-2048": args.run2048,
        "v1.1-512": args.run512,
    }
    lines = ["# v1.1 summary", ""]
    lines.append("| Metric | " + " | ".join(runs) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(runs)) + " |")
    for label, key in [
        ("Bits (this run)", "bits"),
        ("Updates (this run)", "updates"),
        ("Lifetime bits", "lifetime_bits"),
        ("Lifetime updates", "lifetime_updates"),
        ("Wall seconds", "wall_seconds"),
        ("Mbit/s", "bits_per_second"),
    ]:
        vals = []
        for r in runs.values():
            rep = load(r / "report.json")
            v = rep.get("final", {}).get(key)
            if key == "bits_per_second" and v:
                v = v / 1e6
            vals.append("—" if v is None else (f"{v:,.2f}" if isinstance(v, float) else f"{v:,}"))
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    lines.append("")
    lines.append("## Retention (phase-val bits/bit, lower is better)")
    lines.append("")
    lines.append("| Run | " + " | ".join(PHASES) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(PHASES)) + " |")
    for name, r in runs.items():
        scores = cross_scores(r)
        lines.append(
            f"| {name} | "
            + " | ".join("—" if scores.get(p) is None else f"{scores[p]:.4f}" for p in PHASES)
            + " |"
        )

    lines.append("")
    lines.append("## Internal alphabet")
    lines.append("")
    lines.append("| Run | Current byte 256 | Current letter+space | Next byte 256 | Cluster NMI | Eff. rank |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, r in runs.items():
        a = alphabet(r)
        lines.append(
            "| {name} | {c} | {l} | {n} | {nmi} | {rank} |".format(
                name=name,
                c="—" if a["current_256"] is None else f"{a['current_256']:.4f}",
                l="—" if a["current_28"] is None else f"{a['current_28']:.4f}",
                n="—" if a["next_256"] is None else f"{a['next_256']:.4f}",
                nmi="—" if a["nmi"] is None else f"{a['nmi']:.4f}",
                rank="—" if a["rank"] is None else f"{a['rank']:.2f}",
            )
        )

    lines.append("")
    lines.append("## Banks")
    lines.append("")
    lines.append("| Run | memory rank | deep_r rank | deep_r half-life | deep_r causal Δ | memory causal Δ |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, r in runs.items():
        b = bank(r)
        m = b.get("memory", {})
        d = b.get("deep_r", {})
        lines.append(
            "| {name} | {mr} | {dr} | {dh} | {dc} | {mc} |".format(
                name=name,
                mr="—" if m.get("rank") is None else f"{m['rank']:.2f}",
                dr="—" if d.get("rank") is None else f"{d['rank']:.2f}",
                dh="—" if d.get("half") is None else f"{d['half']:.1f}",
                dc="—" if d.get("causal") is None else f"{d['causal']:+.4f}",
                mc="—" if m.get("causal") is None else f"{m['causal']:+.4f}",
            )
        )
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
