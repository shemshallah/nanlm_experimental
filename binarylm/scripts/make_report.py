#!/usr/bin/env python3
"""Turn artifacts/run/report.json into RESULTS.md and optional plots."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _phase_rows(report: dict) -> list[dict]:
    phases = report.get("phases", [])
    evals = report.get("evals", [])
    rows = []
    for i, p in enumerate(phases):
        name = p["name"]
        # The last eval for a phase is the phase-end measurement.
        pe = [e for e in evals if e.get("phase") == name]
        last = pe[-1] if pe else {}
        text = last.get("text", {})
        clean = text.get("clean_context", {})
        mixed = text.get("mixed_context", {})
        pv = last.get("phase_val", {})
        rows.append(
            {
                "phase": name,
                "bits": p.get("bits", 0),
                "start_bits": p.get("start_bits", 0),
                "phase_val_bpb": pv.get("bits_per_bit"),
                "phase_val_acc": pv.get("accuracy"),
                "clean_top1": clean.get("byte_top1"),
                "clean_top5": clean.get("byte_top5"),
                "clean_space_auc": clean.get("space_auc"),
                "mixed_top1": mixed.get("byte_top1"),
                "mixed_top5": mixed.get("byte_top5"),
                "mixed_space_auc": mixed.get("space_auc"),
            }
        )
    return rows


def _fmt(v, digits=4):
    if v is None:
        return "—"
    if isinstance(v, float):
        if math.isnan(v):
            return "—"
        return f"{v:.{digits}f}"
    return str(v)


def _cross_section(cross: dict | None) -> list[str]:
    if not cross or not cross.get("matrix"):
        return []
    phases = cross.get("phases", [])
    lines = ["## Cross-phase evaluation", ""]
    lines.append(
        "Each checkpoint is scored on every phase validation stream. This exposes "
        "specialisation and forgetting: the diagonal is the phase the checkpoint "
        "just trained; off-diagonal cells show retained or lost skill."
    )
    lines.append("")
    header = "| Checkpoint | Bits | " + " | ".join(phases) + " |"
    sep = "| --- | ---: | " + " | ".join(["---:"] * len(phases)) + " |"
    lines.append(header)
    lines.append(sep)
    for row in cross["matrix"]:
        vals = []
        for p in phases:
            v = row.get("scores", {}).get(p, {}).get("bits_per_bit")
            vals.append(_fmt(v))
        lines.append(
            f"| {row.get('checkpoint')} | {row.get('bits', 0):,} | " + " | ".join(vals) + " |"
        )
    lines.append("")
    # Forgetting summary for the final checkpoint.
    last = cross["matrix"][-1]
    scores = last.get("scores", {})
    if scores:
        best = min((v.get("bits_per_bit", 9) for v in scores.values()), default=None)
        worst = max((v.get("bits_per_bit", -1) for v in scores.values()), default=None)
        if best is not None:
            lines.append(
                f"The final checkpoint ranges from **{best:.4f}** to **{worst:.4f} bits/bit** "
                f"across the six held-out phase streams. A wide spread is the price of "
                f"sequential phase training without replay."
            )
            lines.append("")
    return lines


def make_markdown(report: dict, cross: dict | None = None) -> str:
    cfg = report.get("config", {})
    final = report.get("final", {})
    rows = _phase_rows(report)
    lines: list[str] = []
    lines.append("# BinaryLM GPU — 10B-bit saturation run")
    lines.append("")
    lines.append("Generated from `artifacts/run/report.json`.")
    lines.append("")
    lines.append("## Run summary")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("| --- | --- |")
    lines.append(f"| Total bits | {final.get('bits', 0):,} |")
    lines.append(f"| Optimizer updates | {final.get('updates', 0):,} |")
    lines.append(f"| Wall time | {final.get('wall_seconds', 0):.1f} s |")
    lines.append(f"| Throughput | {final.get('bits_per_second', 0) / 1e6:.2f} Mbit/s |")
    lines.append(f"| Parameters | {final.get('parameters', 0):,} |")
    lines.append(f"| Default lanes / window | {cfg.get('batch_lanes')} / {cfg.get('window_bits')} |")
    lines.append(f"| Learning rate | {cfg.get('lr')} → {cfg.get('min_lr')} |")
    lines.append("")
    lines.append("## Phase endpoints")
    lines.append("")
    lines.append(
        "| Phase | Bits | Phase val bits/bit | Acc | Clean byte top-1 | Clean top-5 | Space AUC | Mixed byte top-1 | Mixed top-5 | Mixed space AUC |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        lines.append(
            "| {phase} | {bits:,} | {pv} | {acc} | {c1} | {c5} | {ca} | {m1} | {m5} | {ma} |".format(
                phase=r["phase"],
                bits=r["bits"],
                pv=_fmt(r["phase_val_bpb"]),
                acc=_fmt(r["phase_val_acc"]),
                c1=_fmt(r["clean_top1"]),
                c5=_fmt(r["clean_top5"]),
                ca=_fmt(r["clean_space_auc"]),
                m1=_fmt(r["mixed_top1"]),
                m5=_fmt(r["mixed_top5"]),
                ma=_fmt(r["mixed_space_auc"]),
            )
        )
    lines.append("")
    lines.append("## Loss trajectory")
    lines.append("")
    lines.append("| Bits | Phase | Window | Loss bits/bit | LR | Grad norm | Mbit/s |")
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in report.get("rows", []):
        lines.append(
            "| {bits:,} | {phase} | {window} | {loss} | {lr} | {gn} | {bps} |".format(
                bits=row.get("bits", 0),
                phase=row.get("phase", ""),
                window=row.get("window", 0),
                loss=_fmt(row.get("loss_bits_per_bit")),
                lr=_fmt(row.get("lr"), 6),
                gn=_fmt(row.get("grad_norm"), 5),
                bps=_fmt((row.get("bits_per_second") or 0) / 1e6, 2),
            )
        )
    lines.append("")
    lines.append("## Saturation reading")
    lines.append("")
    vals = [r["phase_val_bpb"] for r in rows if r["phase_val_bpb"] is not None]
    if len(vals) >= 2:
        best = min(vals)
        worst = max(vals)
        lines.append(
            f"Phase-end validation ranges from **{best:.4f}** to **{worst:.4f} bits/bit** "
            f"across the six environments. The per-phase loss is measured on a fresh, "
            f"held-out stream built with the same environment recipe, so a flat or rising "
            f"phase-end loss is the saturation signal we are looking for."
        )
        lines.append("")
        lines.append(
            "A useful saturation check is the ratio of the last two phase-end losses. "
            "If it is near 1.0 while the corpus diversity and noise keep increasing, the "
            "model has stopped converting new data into lower loss under this recipe."
        )
    lines.append("")
    lines.extend(_cross_section(cross))
    lines.append("## Notes")
    lines.append("")
    lines.append("- The learner never sees token IDs, word boundaries, labels, or source IDs.")
    lines.append("- Every phase is built from untouched random bits plus payload fragments with variable gaps.")
    lines.append("- `phase_val` streams are disjoint from training documents and use a different seed.")
    lines.append("- The byte probes ask the model to rank the next byte among 256 candidates from a 128-bit context.")
    lines.append("- This is a single seed, one GPU, and a fixed recipe; it is not a scaling law.")
    lines.append("")
    return "\n".join(lines)


def make_plots(report: dict, out_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    rows = report.get("rows", [])
    if not rows:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    bits = [r["bits"] / 1e9 for r in rows]
    loss = [r["loss_bits_per_bit"] for r in rows]
    lr = [r["lr"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(bits, loss, lw=1.5, label="train bits/bit")
    for p in report.get("phases", []):
        ax.axvline(p.get("start_bits", 0) / 1e9, color="0.7", lw=0.6, ls="--")
    ax.set_xlabel("bits seen (billions)")
    ax.set_ylabel("bits/bit")
    ax.set_title("BinaryLM 10B — training loss and phase boundaries")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "loss.png", dpi=160)
    plt.close(fig)

    evals = report.get("evals", [])
    if evals:
        eb = [e["bits"] / 1e9 for e in evals]
        et1 = [e.get("text", {}).get("clean_context", {}).get("byte_top1") for e in evals]
        ea = [e.get("text", {}).get("clean_context", {}).get("space_auc") for e in evals]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(eb, et1, marker="o", ms=3, label="byte top-1")
        ax.plot(eb, ea, marker="s", ms=3, label="space AUC")
        ax.set_xlabel("bits seen (billions)")
        ax.set_ylabel("probe")
        ax.set_title("BinaryLM 10B — byte and space probes")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "probes.png", dpi=160)
        plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, default=Path("artifacts/run/report.json"))
    ap.add_argument("--out", type=Path, default=Path("RESULTS.md"))
    ap.add_argument("--plots", type=Path, default=Path("artifacts/run/plots"))
    ap.add_argument("--cross-eval", type=Path, default=Path("artifacts/run/cross_eval.json"))
    args = ap.parse_args()
    report = json.loads(args.report.read_text())
    cross = json.loads(args.cross_eval.read_text()) if args.cross_eval.exists() else None
    md = make_markdown(report, cross)
    args.out.write_text(md)
    make_plots(report, args.plots)
    print(f"wrote {args.out} and {args.plots}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
