#!/usr/bin/env python3
"""Train a 256-way byte readout on a frozen binary model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from binarylm.bytehead import ByteHead
from binarylm.model import BinaryLM


def load_bits(path: Path, max_bits: int | None = None) -> np.ndarray:
    bits = np.unpackbits(np.fromfile(path, dtype=np.uint8))
    if max_bits is not None:
        bits = bits[:max_bits]
    return bits.astype(np.uint8)


def features_for_chunk(model: BinaryLM, x: torch.Tensor):
    captured = {}

    def hook(_m, _i, out):
        captured["z"] = out[0]

    handle = model.gru.register_forward_hook(hook)
    with torch.no_grad():
        _, _, banks = model(x, return_banks=True)
    handle.remove()
    z = captured["z"]
    b = banks.permute(1, 2, 0, 3).reshape(x.shape[0], x.shape[1], -1)
    return torch.cat([z, b], dim=-1)


def byte_targets(bits: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(bits.shape[0], idx.numel(), dtype=torch.long, device=bits.device)
    for j in range(8):
        out = out | (bits[:, idx + j].long() << (7 - j))
    return out


def evaluate(model, head, bits, device, batch, window):
    head.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    chunks = bits.size // (batch * window)
    with torch.no_grad():
        for c in range(min(chunks, 64)):
            block = bits[c * batch * window : (c + 1) * batch * window]
            b = torch.from_numpy(block.reshape(batch, window).copy()).to(device)
            x = torch.cat([torch.zeros(batch, 1, device=device, dtype=b.dtype), b[:, :-1]], dim=1)
            x = x.float() * 2 - 1
            feat = features_for_chunk(model, x)
            idx = torch.arange(8, window - 8, 8, device=device)
            logits = head(feat[:, idx, :].reshape(-1, feat.shape[-1]))
            tgt = byte_targets(b, idx).reshape(-1)
            loss_sum += F.cross_entropy(logits, tgt, reduction="sum").item()
            correct += (logits.argmax(-1) == tgt).sum().item()
            total += tgt.numel()
    return {
        "bytes": total,
        "cross_entropy": loss_sum / max(1, total),
        "accuracy": correct / max(1, total),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--train-bits", type=Path, required=True)
    ap.add_argument("--val-bits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-train-bits", type=int, default=200_000_000)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = BinaryLM.from_state_dict(
        ck["model"],
        seed=ck.get("config", {}).get("seed", 1234),
        shared_config=ck.get("shared_config"),
        delta_config=ck.get("delta_config"),
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    train_bits = load_bits(args.train_bits, args.max_train_bits)
    val_bits = load_bits(args.val_bits)
    head = ByteHead(in_dim=model.hidden + model.n_banks * model.bank_dim, hidden=args.hidden).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)

    chunk = args.batch * args.window
    chunks = train_bits.size // chunk
    idx = torch.arange(8, args.window - 8, 8, device=device)
    print(f"[bytehead] base={args.checkpoint} bits={train_bits.size} chunks={chunks} window={args.window}", flush=True)
    for epoch in range(args.epochs):
        head.train()
        order = np.random.default_rng(epoch).permutation(chunks)
        loss_sum = 0.0
        correct = 0
        total = 0
        for step, c in enumerate(order):
            block = train_bits[c * chunk : (c + 1) * chunk]
            b = torch.from_numpy(block.reshape(args.batch, args.window).copy()).to(device)
            x = torch.cat([torch.zeros(args.batch, 1, device=device, dtype=b.dtype), b[:, :-1]], dim=1)
            x = x.float() * 2 - 1
            feat = features_for_chunk(model, x)
            logits = head(feat[:, idx, :].reshape(-1, feat.shape[-1]))
            tgt = byte_targets(b, idx).reshape(-1)
            loss = F.cross_entropy(logits, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * tgt.numel()
            correct += (logits.argmax(-1) == tgt).sum().item()
            total += tgt.numel()
            if step % 200 == 0:
                print(
                    f"[bytehead] epoch {epoch} step {step}/{chunks} "
                    f"loss {loss_sum / max(1,total):.4f} acc {correct / max(1,total):.4f}",
                    flush=True,
                )
        print(
            f"[bytehead] epoch {epoch} done loss {loss_sum / max(1,total):.4f} "
            f"acc {correct / max(1,total):.4f}",
            flush=True,
        )
        val = evaluate(model, head, val_bits, device, args.batch, args.window)
        print(f"[bytehead] val {json.dumps(val)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "head": head.state_dict(),
            "config": {
                "in_dim": model.hidden + model.n_banks * model.bank_dim,
                "hidden": args.hidden,
                "window": args.window,
                "base": str(args.checkpoint),
            },
        },
        args.out,
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
