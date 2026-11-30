#!/usr/bin/env python3
"""Train a causal byte attention head over binary-model state sequences.

Modes:
  frozen: the binary model is frozen; only the byte attention head trains.
  joint:  bit next-bit loss + lambda * byte cross-entropy, both train.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from binarylm.byteattn import ByteAttentionHead
from binarylm.model import BinaryLM


def load_bits(path: Path, max_bits: int | None = None) -> np.ndarray:
    bits = np.unpackbits(np.fromfile(path, dtype=np.uint8))
    if max_bits is not None:
        bits = bits[:max_bits]
    return bits.astype(np.uint8)


def forward_features(model: BinaryLM, x: torch.Tensor, grad: bool):
    captured = {}

    def hook(_m, _i, out):
        captured["z"] = out[0]

    h = model.gru.register_forward_hook(hook)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        logits, _, banks = model(x, return_banks=True)
    h.remove()
    z = captured["z"]
    b = banks.permute(1, 2, 0, 3).reshape(x.shape[0], x.shape[1], -1)
    feat = torch.cat([z, b], dim=-1)
    return logits, feat


def byte_targets(bits: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(bits.shape[0], idx.numel(), dtype=torch.long, device=bits.device)
    for j in range(8):
        out = out | (bits[:, idx + j].long() << (7 - j))
    return out


def evaluate(model, head, bits, device, batch, window, joint):
    head.eval()
    total = 0
    correct = 0
    ce_sum = 0.0
    bit_sum = 0.0
    bit_n = 0
    chunks = bits.size // (batch * window)
    with torch.no_grad():
        for c in range(chunks):
            block = bits[c * batch * window : (c + 1) * batch * window]
            b = torch.from_numpy(block.reshape(batch, window).copy()).to(device)
            x = torch.cat([torch.zeros(batch, 1, device=device, dtype=b.dtype), b[:, :-1]], 1)
            logits, feat = forward_features(model, x.float() * 2 - 1, grad=False)
            idx = torch.arange(8, window - 8, 8, device=device)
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
            bit_sum += F.binary_cross_entropy_with_logits(
                logits, b.float(), reduction="sum"
            ).item()
            bit_n += b.numel()
    return {
        "bytes": total,
        "byte_cross_entropy": ce_sum / max(1, total),
        "byte_accuracy": correct / max(1, total),
        "bit_bpb": bit_sum / max(1, bit_n),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--train-bits", type=Path, required=True)
    ap.add_argument("--val-bits", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["frozen", "joint"], default="frozen")
    ap.add_argument("--max-train-bits", type=int, default=200_000_000)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base-lr", type=float, default=1e-4)
    ap.add_argument("--lambda-byte", type=float, default=0.1)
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
    model.train(args.mode == "joint")
    if args.mode == "frozen":
        for p in model.parameters():
            p.requires_grad_(False)

    train_bits = load_bits(args.train_bits, args.max_train_bits)
    val_bits = load_bits(args.val_bits)
    head = ByteAttentionHead(
        in_dim=model.hidden + model.n_banks * model.bank_dim,
        d=args.d,
        heads=args.heads,
        layers=args.layers,
        max_len=args.max_len,
    ).to(device)
    params = [{"params": head.parameters(), "lr": args.lr}]
    if args.mode == "joint":
        params.append({"params": model.parameters(), "lr": args.base_lr})
    opt = torch.optim.AdamW(params, weight_decay=0.01)

    chunk = args.batch * args.window
    chunks = train_bits.size // chunk
    idx = torch.arange(8, args.window - 8, 8, device=device)
    print(
        f"[byteattn] mode={args.mode} base={args.checkpoint} bits={train_bits.size} "
        f"chunks={chunks} window={args.window} bytes/chunk={idx.numel()}",
        flush=True,
    )
    for epoch in range(args.epochs):
        head.train()
        order = np.random.default_rng(epoch).permutation(chunks)
        ce_sum = 0.0
        bit_sum = 0.0
        correct = 0
        total = 0
        bit_n = 0
        for step, c in enumerate(order):
            block = train_bits[c * chunk : (c + 1) * chunk]
            b = torch.from_numpy(block.reshape(args.batch, args.window).copy()).to(device)
            x = torch.cat(
                [torch.zeros(args.batch, 1, device=device, dtype=b.dtype), b[:, :-1]], 1
            )
            logits, feat = forward_features(
                model, x.float() * 2 - 1, grad=args.mode == "joint"
            )
            st = feat[:, idx, :]
            use = idx
            if st.shape[1] > head.max_len:
                st = st[:, -head.max_len :]
                use = idx[-head.max_len :]
            logits_b = head(st)
            tgt = byte_targets(b, use)
            byte_loss = F.cross_entropy(
                logits_b.reshape(-1, 256), tgt.reshape(-1)
            )
            if args.mode == "joint":
                bit_loss = F.binary_cross_entropy_with_logits(logits, b.float())
                loss = bit_loss + args.lambda_byte * byte_loss
                bit_sum += bit_loss.item() * b.numel()
                bit_n += b.numel()
            else:
                loss = byte_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ce_sum += byte_loss.item() * tgt.numel()
            correct += (logits_b.argmax(-1) == tgt).sum().item()
            total += tgt.numel()
            if step % 200 == 0:
                msg = (
                    f"[byteattn] epoch {epoch} step {step}/{chunks} "
                    f"byte_ce {ce_sum / max(1,total):.4f} "
                    f"byte_acc {correct / max(1,total):.4f}"
                )
                if bit_n:
                    msg += f" bit_bpb {bit_sum / bit_n:.4f}"
                print(msg, flush=True)
        print(
            f"[byteattn] epoch {epoch} done byte_ce {ce_sum / max(1,total):.4f} "
            f"byte_acc {correct / max(1,total):.4f}",
            flush=True,
        )
        val = evaluate(
            model, head, val_bits, device, args.batch, args.window, args.mode == "joint"
        )
        print(f"[byteattn] val {json.dumps(val)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "head": head.state_dict(),
            "base": model.state_dict() if args.mode == "joint" else None,
            "config": {
                "in_dim": model.hidden + model.n_banks * model.bank_dim,
                "d": args.d,
                "heads": args.heads,
                "layers": args.layers,
                "max_len": args.max_len,
                "mode": args.mode,
                "base": str(args.checkpoint),
            },
        },
        args.out,
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
