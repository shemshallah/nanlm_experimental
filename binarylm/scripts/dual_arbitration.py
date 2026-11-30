#!/usr/bin/env python3
"""Post-hoc arbitration between the positional copy head and the shared head.

The dual model has two residuals: a positional copy logit and a shared-address
logit.  At long gaps the shared head still attends to the source, but the
positional logit can override it.  This script tests simple agreement gates
between the two attention maps without retraining.

The gate compares the attention-weighted slot of the copy head with that of the
shared head.  When they agree, the copy logit is trusted; when they disagree,
it is suppressed.  This is a diagnostic for the arbitration hypothesis, not a
trained router.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from binarylm.model import BinaryLM


def sample_motifs(n, m, rng, excluded=None):
    out = rng.integers(0, 2, (n, m), dtype=np.uint8)
    if m <= 8 and excluded:
        weights = 1 << np.arange(m - 1, -1, -1)
        for i in range(n):
            while int(out[i].dot(weights)) in excluded:
                out[i] = rng.integers(0, 2, m, dtype=np.uint8)
    return out


def bootstrap_ci(x, n=1000):
    rng = np.random.default_rng(0)
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def score_variant(
    logits: torch.Tensor,
    y: torch.Tensor,
    target_start: int,
    m: int,
) -> np.ndarray:
    lo = target_start
    hi = target_start + m
    loss = F.binary_cross_entropy_with_logits(
        logits[:, lo:hi], y[:, lo:hi], reduction="none"
    )
    return loss.cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--motif-bits", type=int, default=8)
    ap.add_argument("--trials", type=int, default=1024)
    ap.add_argument("--gaps", default="4,8,9,12,16")
    ap.add_argument("--prefix-bits", type=int, default=0)
    ap.add_argument("--exclude-json", type=Path, default=None)
    ap.add_argument("--tol", type=float, default=2.0,
                    help="slot disagreement tolerated before suppressing copy")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--source-threshold", type=float, default=0.2)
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
    if not model.use_copy_attention or model.shared_head is None:
        raise SystemExit("checkpoint needs both copy and shared heads")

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
        prefix = rng.integers(0, 2, (n, args.prefix_bits), dtype=np.uint8)
        same = np.concatenate([prefix, motif, noise, motif], axis=1)
        diff = np.concatenate([prefix, motif, noise, other], axis=1)
        seqs = torch.from_numpy(np.concatenate([same, diff], 0).copy()).to(device)
        y = seqs.float()
        prev = torch.zeros(y.shape[0], 1, device=device)
        x = torch.cat([prev, y[:, :-1] * 2 - 1], dim=1)
        with torch.no_grad():
            _, _, comp = model(x, return_components=True)
        base = comp["base"]
        copy = comp["copy"]
        shared = comp["shared"]
        copy_attn = comp["copy_attn"]
        shared_attn = comp["shared_attn"]
        if copy is None or shared is None or copy_attn is None or shared_attn is None:
            raise SystemExit("missing component logits/attention")

        slots = torch.arange(copy_attn.shape[-1], device=device, dtype=x.dtype)
        copy_slot = (copy_attn * slots).sum(-1)
        shared_slot = (shared_attn * slots).sum(-1)
        slot_diff = (copy_slot - shared_slot).abs()
        agree = (slot_diff <= args.tol).to(x.dtype)
        soft = torch.sigmoid((args.tol - slot_diff) / max(1e-3, args.temp))
        shared_idx = shared_attn.argmax(-1, keepdim=True)
        copy_at_shared = copy_attn.gather(-1, shared_idx).squeeze(-1)
        src_gate = (copy_at_shared >= args.source_threshold).to(x.dtype)
        src_soft = torch.sigmoid(
            (copy_at_shared - args.source_threshold) / max(1e-3, args.temp)
        )

        variants = {
            "all": base + copy + shared,
            "shared_only": base + shared,
            "copy_only": base + copy,
            "hard_agree": base + copy * agree + shared,
            "soft_agree": base + copy * soft + shared,
            "hard_source": base + copy * src_gate + shared,
            "soft_source": base + copy * src_soft + shared,
        }
        target_start = args.prefix_bits + m + gap
        row = {
            "gap": gap,
            "n": n,
            "mean_slot_disagreement": float(slot_diff[:, target_start:target_start + m].mean()),
            "mean_copy_at_shared": float(copy_at_shared[:, target_start:target_start + m].mean()),
        }
        for name, logits in variants.items():
            losses = score_variant(logits, y, target_start, m)
            s, d = losses[:n], losses[n:]
            adv = d - s
            ind = adv[:, 1:].reshape(-1)
            lo, hi = bootstrap_ci(ind)
            row[name] = {
                "full": float(adv.mean()),
                "induction": float(ind.mean()),
                "induction_ci95": [lo, hi],
            }
        results.append(row)
        print(json.dumps(row), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "tol": args.tol,
                "temp": args.temp,
                "source_threshold": args.source_threshold,
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
