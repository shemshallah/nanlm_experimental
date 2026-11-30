#!/usr/bin/env python3
"""Evaluate a byte-attention head on a raw bit file, full validation set."""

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
from binarylm.byteattn import ByteAttentionHead


def byte_targets(bits: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(bits.shape[0], idx.numel(), dtype=torch.long, device=bits.device)
    for j in range(8):
        out = out | (bits[:, idx + j].long() << (7 - j))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--bits", type=Path, required=True)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    ck = torch.load(args.head, map_location=device, weights_only=False)
    cfg = ck["config"]
    head = ByteAttentionHead(
        in_dim=cfg["in_dim"],
        d=cfg["d"],
        heads=cfg["heads"],
        layers=cfg["layers"],
        max_len=cfg["max_len"],
    ).to(device)
    head.load_state_dict(ck["head"])
    head.eval()

    bits = np.unpackbits(np.fromfile(args.bits, dtype=np.uint8))
    chunk = args.batch * args.window
    chunks = bits.size // chunk
    bits = bits[: chunks * chunk]
    b_all = torch.from_numpy(bits.reshape(chunks, args.batch, args.window).copy()).to(device)
    idx = torch.arange(8, args.window - 8, 8, device=device)

    ce_sum = correct = total = 0
    bit_sum = bit_n = 0
    with torch.no_grad():
        for c in range(chunks):
            b = b_all[c]
            x = torch.cat([torch.zeros(b.shape[0], 1, device=device, dtype=b.dtype), b[:, :-1]], 1)
            captured = {}

            def hook(_m, _i, out):
                captured["z"] = out[0]

            h = model.gru.register_forward_hook(hook)
            logits, _, banks = model(x.float() * 2 - 1, return_banks=True)
            h.remove()
            feat = torch.cat(
                [
                    captured["z"],
                    banks.permute(1, 2, 0, 3).reshape(b.shape[0], b.shape[1], -1),
                ],
                dim=-1,
            )
            st = feat[:, idx, :]
            use = idx
            if st.shape[1] > head.max_len:
                st = st[:, -head.max_len :]
                use = idx[-head.max_len :]
            logits_b = head(st)
            tgt = byte_targets(b, use)
            ce_sum += F.cross_entropy(
                logits_b.reshape(-1, 256), tgt.reshape(-1), reduction="sum"
            ).item()
            correct += (logits_b.argmax(-1) == tgt).sum().item()
            total += tgt.numel()
            bit_sum += F.binary_cross_entropy_with_logits(logits, b.float(), reduction="sum").item()
            bit_n += b.numel()

    result = {
        "checkpoint": str(args.checkpoint),
        "head": str(args.head),
        "bits": int(bits.size),
        "bytes": total,
        "byte_cross_entropy": ce_sum / total,
        "byte_accuracy": correct / total,
        "bit_bpb": bit_sum / bit_n,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
