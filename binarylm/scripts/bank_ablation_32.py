#!/usr/bin/env python3
"""All 32 subsets of the five memory banks, measured by causal readout ablation."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import torch

from binarylm.evaluate import load_bits, score_bits
from binarylm.model import BinaryLM

BANKS = ("memory", "abstract_u", "abstract_v", "deep_p", "deep_r")
SLICES = {i: slice(48 + 16 * i, 48 + 16 * (i + 1)) for i in range(5)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path("artifacts/run_v12_10b_hd/final.pt"))
    ap.add_argument("--val-bits", type=Path, default=Path("artifacts/run_v12_10b_hd/val_text.bin"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/run_v12_10b_hd/bank_ablation_32.json"))
    ap.add_argument("--md", type=Path, default=Path("BANK_ABLATION_32.md"))
    ap.add_argument("--max-bits", type=int, default=8_388_608)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.backends.cudnn.enabled = False
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = BinaryLM.from_state_dict(
        ck["model"], seed=ck.get("config", {}).get("seed", 1234)
    ).to(device)
    model.eval()
    bits = load_bits(args.val_bits)
    base = score_bits(
        model, bits, batch_lanes=args.batch, window=args.window,
        device=device, max_bits=args.max_bits,
    )
    rows = []
    w = model.readout.weight
    with torch.no_grad():
        for mask in range(32):
            old = {}
            for i in range(5):
                if mask & (1 << i):
                    old[i] = w[:, SLICES[i]].clone()
                    w[:, SLICES[i]].zero_()
            s = score_bits(
                model, bits, batch_lanes=args.batch, window=args.window,
                device=device, max_bits=args.max_bits,
            )
            for i, v in old.items():
                w[:, SLICES[i]].copy_(v)
            rows.append(
                {
                    "mask": mask,
                    "ablated": [BANKS[i] for i in range(5) if mask & (1 << i)],
                    "bits_per_bit": s["bits_per_bit"],
                    "delta_vs_baseline": s["bits_per_bit"] - base["bits_per_bit"],
                }
            )
    # Marginal contribution of each bank when all others are ablated.
    all_mask = 31
    full = next(r for r in rows if r["mask"] == all_mask)
    marginal = {}
    for i, name in enumerate(BANKS):
        without = all_mask ^ (1 << i)
        r = next(r for r in rows if r["mask"] == without)
        marginal[name] = r["delta_vs_baseline"] - full["delta_vs_baseline"]
    delta = {r["mask"]: r["delta_vs_baseline"] for r in rows}
    n = 5
    shapley = {}
    for i, name in enumerate(BANKS):
        total = 0.0
        others = [j for j in range(n) if j != i]
        for k in range(n):
            for subset in itertools.combinations(others, k):
                mask = sum(1 << j for j in subset)
                weight = (
                    math.factorial(len(subset))
                    * math.factorial(n - len(subset) - 1)
                    / math.factorial(n)
                )
                total += weight * (delta[mask | (1 << i)] - delta[mask])
        shapley[name] = total
    interactions = []
    for i in range(n):
        row = []
        for j in range(n):
            if i == j:
                row.append(0.0)
            else:
                a, b = 1 << i, 1 << j
                row.append(delta[a | b] - delta[a] - delta[b] + delta[0])
        interactions.append(row)
    result = {
        "checkpoint": str(args.checkpoint),
        "bits": int(ck.get("bits_seen", 0)),
        "baseline": base,
        "rows": rows,
        "marginal_when_all_others_ablated": marginal,
        "shapley": shapley,
        "pairwise_interactions": interactions,
        "best_single_ablation": max(rows, key=lambda r: r["delta_vs_baseline"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))

    lines = ["# All 32 bank ablations", ""]
    lines.append(f"Checkpoint: `{args.checkpoint}`  ")
    lines.append(f"Baseline: {base['bits_per_bit']:.4f} bits/bit")
    lines.append("")
    lines.append("| Mask | Ablated banks | bits/bit | Δ vs baseline |")
    lines.append("| ---: | --- | ---: | ---: |")
    for r in rows:
        lines.append(
            f"| {r['mask']} | {', '.join(r['ablated']) or 'none'} | "
            f"{r['bits_per_bit']:.4f} | {r['delta_vs_baseline']:+.4f} |"
        )
    lines.append("")
    lines.append("## Marginal contribution with all other banks ablated")
    lines.append("")
    lines.append("| Bank | Marginal Δ | Shapley Δ |")
    lines.append("| --- | ---: | ---: |")
    for name in BANKS:
        lines.append(f"| {name} | {marginal[name]:+.4f} | {shapley[name]:+.4f} |")
    lines.append("")
    lines.append("## Pairwise interactions")
    lines.append("")
    lines.append("Positive means the pair is more damaging than the additive expectation; negative means redundancy/cancellation.")
    lines.append("")
    lines.append("| | " + " | ".join(BANKS) + " |")
    lines.append("| --- | " + " | ".join(["---:"] * len(BANKS)) + " |")
    for i, name in enumerate(BANKS):
        lines.append(
            f"| {name} | "
            + " | ".join(f"{v:+.4f}" for v in interactions[i])
            + " |"
        )
    lines.append("")
    args.md.write_text("\n".join(lines))
    print(json.dumps(result, indent=2)[:4000])
    print(f"wrote {args.out} and {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
