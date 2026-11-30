#!/usr/bin/env python3
"""Calibration and abstention probe for retrieval predictions.

The retrieval probe measures whether copying helps.  This probe measures the
confidence of the predictions themselves: BPB, accuracy, high-confidence
fraction, and expected calibration error (ECE) at the target positions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from binarylm.model import BinaryLM


def sample_motifs(n, m, rng, excluded=None):
    out = rng.integers(0, 2, (n, m), dtype=np.uint8)
    if m <= 8 and excluded:
        weights = 1 << np.arange(m - 1, -1, -1)
        for i in range(n):
            while int(out[i].dot(weights)) in excluded:
                out[i] = rng.integers(0, 2, m, dtype=np.uint8)
    return out


def ece(prob, target, bins=10):
    conf = np.maximum(prob, 1.0 - prob)
    correct = ((prob > 0.5) == target).astype(np.float64)
    edges = np.linspace(0.5, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(total)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--motif-bits", type=int, default=8)
    ap.add_argument("--trials", type=int, default=1024)
    ap.add_argument("--gaps", default="4,8,9,12,16")
    ap.add_argument("--exclude-json", type=Path, default=None)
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

    m = args.motif_bits
    excluded = None
    if args.exclude_json is not None:
        meta = json.loads(args.exclude_json.read_text())
        raw = meta.get("motif_set", {}).get(str(m))
        if raw and m <= 8:
            excluded = {int(v) for v in raw}

    rng = np.random.default_rng(2026)
    results = []
    for gap in [int(v) for v in args.gaps.split(",") if v]:
        n = args.trials
        motif = sample_motifs(n, m, rng, excluded)
        other = sample_motifs(n, m, rng, excluded)
        for i in range(n):
            while np.array_equal(motif[i], other[i]):
                other[i] = sample_motifs(1, m, rng, excluded)[0]
        noise = rng.integers(0, 2, (n, gap), dtype=np.uint8)
        same = np.concatenate([motif, noise, motif], axis=1)
        diff = np.concatenate([motif, noise, other], axis=1)
        seqs = torch.from_numpy(np.concatenate([same, diff], 0).copy()).to(device)
        y = seqs.float()
        prev = torch.zeros(y.shape[0], 1, device=device)
        x = torch.cat([prev, y[:, :-1] * 2 - 1], dim=1)
        with torch.no_grad():
            logits, _ = model(x)
        target_start = m + gap
        lo, hi = target_start, target_start + m
        logit = logits[:, lo:hi]
        target = y[:, lo:hi]
        prob = torch.sigmoid(logit)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logit, target, reduction="none"
        ).cpu().numpy()
        prob = prob.cpu().numpy()
        target = target.cpu().numpy()
        row = {"gap": gap, "n": n}
        for name, sl in (("same", slice(0, n)), ("diff", slice(n, 2 * n))):
            p = prob[sl].reshape(-1)
            t = target[sl].reshape(-1)
            row[name] = {
                "bpb": float(bce[sl].mean()),
                "accuracy": float(((p > 0.5) == t).mean()),
                "confidence": float(np.maximum(p, 1 - p).mean()),
                "high_conf_fraction": float((np.maximum(p, 1 - p) > 0.75).mean()),
                "ece": ece(p, t),
            }
        results.append(row)
        print(json.dumps(row), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"checkpoint": str(args.checkpoint), "results": results}, indent=2)
        + "\n"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
