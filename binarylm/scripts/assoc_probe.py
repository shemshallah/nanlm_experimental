#!/usr/bin/env python3
"""A -> B association probe for the persistent delta memory.

The sequence contains a 12-bit configuration A followed by a continuation bit
B, then a gap, then A again.  The model must predict B at the second A.  This
is the native analogue of the standalone persistent-memory task; it differs
from the motif-repeat probe, where the address length varies with the prefix.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from binarylm.model import BinaryLM


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--bits-a", type=int, default=12)
    ap.add_argument("--trials", type=int, default=1024)
    ap.add_argument("--gaps", default="4,8,16,32,64,96")
    ap.add_argument("--prefix-bits", type=int, default=8)
    ap.add_argument("--eta", type=float, default=None,
                    help="override the delta write rate at inference")
    ap.add_argument("--gain", type=float, default=None,
                    help="override the delta residual gain at inference")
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
    if args.eta is not None and model.delta_head is not None:
        model.delta_head.eta.fill_(args.eta)
    if args.gain is not None and model.delta_head is not None:
        g = min(0.999, max(1e-4, args.gain))
        with torch.no_grad():
            model.delta_head.gain_logit.fill_(
                torch.log(torch.tensor(g / (1.0 - g)))
            )

    rng = np.random.default_rng(2026)
    m = args.bits_a
    p = args.prefix_bits
    results = []
    for gap in [int(v) for v in args.gaps.split(",") if v]:
        n = args.trials
        A = rng.integers(0, 2, (n, m), dtype=np.uint8)
        C = rng.integers(0, 2, (n, m), dtype=np.uint8)
        B = rng.integers(0, 2, (n, 1), dtype=np.uint8)
        pref = rng.integers(0, 2, (n, p), dtype=np.uint8)
        noise = rng.integers(0, 2, (n, gap), dtype=np.uint8)
        same = np.concatenate([pref, A, B, noise, A, B], axis=1)
        diff = np.concatenate([pref, A, B, noise, C, B], axis=1)
        seqs = torch.from_numpy(np.concatenate([same, diff], 0).copy()).to(device)
        y = seqs.float()
        prev = torch.zeros(y.shape[0], 1, device=device)
        x = torch.cat([prev, y[:, :-1] * 2 - 1], dim=1)
        with torch.no_grad():
            logits, _ = model(x)
        # target is the final bit (B) after the second A
        target_pos = p + m + 1 + gap + m
        logit = logits[:, target_pos]
        target = y[:, target_pos]
        prob = torch.sigmoid(logit)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logit, target, reduction="none"
        ).cpu().numpy()
        prob = prob.cpu().numpy()
        target = target.cpu().numpy()
        row = {"gap": gap, "n": n}
        for name, sl in (("same", slice(0, n)), ("diff", slice(n, 2 * n))):
            pp = prob[sl]
            tt = target[sl]
            row[name] = {
                "accuracy": float(((pp > 0.5) == tt).mean()),
                "bpb": float(bce[sl].mean()),
                "confidence": float(np.maximum(pp, 1 - pp).mean()),
                "pred_mean": float(pp.mean()),
                "target_mean": float(tt.mean()),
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
