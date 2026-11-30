#!/usr/bin/env python3
"""Bank density-matrix diagnostic.

Each bank produces a 16-dimensional state at every position.  Treat those
states as a sample from a distribution and form the normalized second-moment
matrix

    rho = E[b b^T] / tr(E[b b^T])

which is a density matrix (unit trace, positive semidefinite).  Its spectrum
gives the effective rank, purity, entropy, and participation ratio of the
bank's state space.  Cross-bank overlaps tr(rho_i rho_j) show how much two
banks occupy the same subspace.

This is a diagnostic, not a training objective.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from binarylm.model import BinaryLM


def load_bits(path: Path, n_bits: int) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    bits = np.unpackbits(raw)
    if bits.size < n_bits:
        raise SystemExit(f"{path} has {bits.size} bits, need {n_bits}")
    return bits[:n_bits]


def density(x: np.ndarray) -> dict:
    # x: (N, D)
    x = x.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    cov = x.T @ x / max(1, x.shape[0])
    trace = float(np.trace(cov))
    if trace <= 0:
        return {"trace": trace}
    rho = cov / trace
    vals = np.linalg.eigvalsh(rho)
    vals = np.clip(vals, 0.0, None)
    vals = vals / max(1e-30, vals.sum())
    nz = vals[vals > 1e-12]
    entropy = float(-(nz * np.log(nz)).sum())
    purity = float((vals**2).sum())
    return {
        "trace_raw": trace,
        "eigenvalues": [float(v) for v in vals[::-1]],
        "entropy": entropy,
        "purity": purity,
        "effective_rank": float(np.exp(entropy)),
        "participation_ratio": float(1.0 / purity),
        "top1": float(vals[-1]),
        "top4": float(vals[-4:].sum()),
        "condition": float(vals[-1] / max(1e-12, vals[0])),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=None,
                    help="packed bit file; default is deterministic random bits")
    ap.add_argument("--bits", type=int, default=2_097_152)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.backends.cudnn.enabled = False
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = BinaryLM.from_state_dict(
        ck["model"],
        seed=ck.get("config", {}).get("seed", 1234),
        shared_config=ck.get("shared_config"),
        delta_config=ck.get("delta_config"),
    ).to(device)
    model.eval()

    if args.data is not None:
        bits = load_bits(args.data, args.bits)
    else:
        rng = np.random.default_rng(args.seed)
        bits = rng.integers(0, 2, args.bits, dtype=np.uint8)

    n_banks = model.n_banks
    dim = model.bank_dim
    sums = [np.zeros((dim, dim), dtype=np.float64) for _ in range(n_banks)]
    counts = 0
    blocks = max(1, bits.size // (args.batch * args.window))
    for k in range(blocks):
        start = k * args.batch * args.window
        block = bits[start : start + args.batch * args.window]
        x = torch.from_numpy(block.reshape(args.batch, args.window).copy()).to(device)
        x = x.float() * 2 - 1
        with torch.no_grad():
            _, _, banks = model(x, return_banks=True)
        # banks: (n_banks, B, T, dim)
        for i in range(n_banks):
            b = banks[i].reshape(-1, dim).double().cpu().numpy()
            sums[i] += b.T @ b
        counts += args.batch * args.window

    results = []
    for i in range(n_banks):
        results.append({"bank": i, **density(sums[i] / max(1, counts))})

    overlaps = {}
    for i in range(n_banks):
        for j in range(i + 1, n_banks):
            ci = sums[i] / max(1, counts)
            cj = sums[j] / max(1, counts)
            ti = np.trace(ci)
            tj = np.trace(cj)
            if ti <= 0 or tj <= 0:
                continue
            overlaps[f"{i}-{j}"] = float(np.trace(ci @ cj) / (ti * tj))

    out = {
        "checkpoint": str(args.checkpoint),
        "bits": int(counts),
        "parameters": sum(p.numel() for p in model.parameters()),
        "banks": results,
        "cross_bank_overlap": overlaps,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")

    lines = [
        "# Bank density-matrix diagnostic",
        "",
        f"Checkpoint: `{args.checkpoint}`  ",
        f"Bits: {counts:,}",
        "",
        "| Bank | Effective rank | Participation | Purity | Entropy | Top-1 | Top-4 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['bank']} | {r['effective_rank']:.3f} | "
            f"{r['participation_ratio']:.3f} | {r['purity']:.4f} | "
            f"{r['entropy']:.4f} | {r['top1']:.4f} | {r['top4']:.4f} |"
        )
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"out": str(args.out), "banks": len(results)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
