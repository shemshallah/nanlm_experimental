#!/usr/bin/env python3
"""Byte accuracy of the bit-composition decoder on a raw bit file.

The binary model predicts each bit independently.  To turn its eight next-bit
predictions into a byte distribution we take the product of the Bernoulli
probabilities.  This is the baseline the byte heads are compared against.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from generate import load_model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--bits", type=Path, required=True)
    ap.add_argument("--windows", type=int, default=2048)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    bits = np.unpackbits(np.fromfile(args.bits, dtype=np.uint8))
    bits = bits[: args.windows * args.window]
    n = bits.size // args.window
    b_all = torch.from_numpy(bits.reshape(n, args.window).copy()).to(device)
    candidates = torch.arange(256, device=device)
    cand_bits = (
        (candidates[None, :] >> torch.arange(7, -1, -1, device=device)[:, None]) & 1
    ).float()

    correct = top5 = total = 0
    loss_sum = 0.0
    by_pos = torch.zeros(8, device=device)
    by_pos_n = torch.zeros(8, device=device)
    with torch.no_grad():
        for s in range(0, n, args.batch):
            b = b_all[s : s + args.batch]
            x = torch.cat([torch.zeros(b.shape[0], 1, device=device, dtype=b.dtype), b[:, :-1]], 1)
            logits, _, _ = model(x.float() * 2 - 1, return_banks=True)
            idx = torch.arange(8, args.window, 8, device=device)
            offsets = torch.arange(8, device=device)
            lg = logits[:, idx[:, None] + offsets[None, :]]
            lp = F.logsigmoid(lg)
            ln = F.logsigmoid(-lg)
            # B x bytes x 256
            byte_lp = (
                lp.unsqueeze(-1) * cand_bits[None, None, :, :]
                + ln.unsqueeze(-1) * (1 - cand_bits[None, None, :, :])
            ).sum(2)
            tgt = torch.zeros(b.shape[0], idx.numel(), dtype=torch.long, device=device)
            for j in range(8):
                tgt = tgt | (b[:, idx + j].long() << (7 - j))
            pred = byte_lp.argmax(-1)
            correct += (pred == tgt).sum().item()
            top = byte_lp.topk(5, dim=-1).indices
            top5 += (top == tgt.unsqueeze(-1)).any(-1).sum().item()
            total += tgt.numel()
            loss_sum += F.cross_entropy(
                byte_lp.reshape(-1, 256), tgt.reshape(-1), reduction="sum"
            ).item()
            # accuracy by position within the byte
            for j in range(8):
                bit_pred = (logits[:, idx + j] > 0).long()
                by_pos[j] += (bit_pred == b[:, idx + j].long()).sum().item()
                by_pos_n[j] += bit_pred.numel()

    result = {
        "checkpoint": str(args.checkpoint),
        "bits": int(n * args.window),
        "bytes": total,
        "byte_cross_entropy": loss_sum / total,
        "byte_top1": correct / total,
        "byte_top5": top5 / total,
        "bit_accuracy_by_position": (by_pos / by_pos_n).tolist(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
