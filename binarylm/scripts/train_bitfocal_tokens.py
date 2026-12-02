#!/usr/bin/env python3
"""Train the bit-focal LM from pre-tokenized token shards.

The dataset stores only token ids plus a `token_bytes.json` mapping.  Byte spans
are reconstructed from that mapping, so the bit encoder still sees the raw byte
stream without storing the original text.

Shards are `.npy` uint16 arrays; use `--tokens a.npy b.npy ...`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from binarylm.bitfocal import BitFocalConfig, BitFocalLM
from binarylm.model import BinaryLM


def load_bit_model(path: Path, device: torch.device) -> BinaryLM:
    ck = torch.load(path, map_location=device, weights_only=False)
    return BinaryLM.from_state_dict(
        ck["model"],
        seed=ck.get("config", {}).get("seed", 1234),
        shared_config=ck.get("shared_config"),
        delta_config=ck.get("delta_config"),
    ).to(device)


def load_token_bytes(path: Path) -> list[bytes]:
    raw = json.loads(path.read_text())
    return [bytes.fromhex(x) for x in raw]


def make_batch(ids, tb, tokens, batch, rng):
    n = len(ids) - tokens - 1
    starts = rng.integers(0, n, size=batch)
    tok_in, tok_tgt, byte_list, span_list = [], [], [], []
    for s in starts:
        row = ids[s : s + tokens]
        tok_in.append(row)
        tok_tgt.append(ids[s + 1 : s + tokens + 1])
        buf = bytearray()
        spans = []
        for tid in row:
            b = tb[int(tid)]
            start = len(buf)
            buf.extend(b)
            spans.append((start, max(start + 1, len(buf))))
        byte_list.append(bytes(buf))
        span_list.append(spans)
    max_l = max(len(b) for b in byte_list)
    byte_t = torch.zeros(batch, max_l, dtype=torch.long)
    span_t = torch.zeros(batch, tokens, 2, dtype=torch.long)
    mask = torch.zeros(batch, max_l, dtype=torch.bool)
    for i, (b, sp) in enumerate(zip(byte_list, span_list)):
        byte_t[i, : len(b)] = torch.from_numpy(np.frombuffer(b, dtype=np.uint8).astype(np.int64))
        mask[i, : len(b)] = True
        sp = np.asarray(sp, dtype=np.int64)
        sp[:, 0] = np.clip(sp[:, 0], 0, max(0, len(b) - 1))
        sp[:, 1] = np.clip(sp[:, 1], sp[:, 0] + 1, len(b))
        span_t[i] = torch.from_numpy(sp)
    return (
        torch.from_numpy(np.stack(tok_in)).long(),
        torch.from_numpy(np.stack(tok_tgt)).long(),
        byte_t,
        span_t,
        mask,
    )


@torch.no_grad()
def evaluate(model, ids, tb, args, device, n_batches=8):
    model.eval()
    ce_sum = bits = total = bit_count = 0
    correct = 0
    rng = np.random.default_rng(999)
    for _ in range(n_batches):
        tok, tgt, byte, span, mask = make_batch(
            ids, tb, args.context, min(16, args.batch), rng
        )
        tok, tgt, byte, span = tok.to(device), tgt.to(device), byte.to(device), span.to(device)
        out = model(tok, byte, span)
        ce = F.cross_entropy(
            out["logits"].reshape(-1, out["logits"].shape[-1]),
            tgt.reshape(-1),
            reduction="sum",
        )
        ce_sum += float(ce)
        correct += int((out["logits"].argmax(-1) == tgt).sum())
        total += tgt.numel()
        bit_mask = mask.to(device).repeat_interleave(8, dim=1)
        bit = F.binary_cross_entropy_with_logits(
            out["bit_logits"], out["bit_targets"], reduction="none"
        )
        bits += float(bit.masked_select(bit_mask).sum())
        bit_count += int(bit_mask.sum())
    model.train()
    return {
        "tokens": total,
        "token_bpb": ce_sum / max(1, total) / math.log(2),
        "bit_bpb": bits / max(1, bit_count) / math.log(2),
        "accuracy": correct / max(1, total),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, nargs="+", required=True)
    ap.add_argument("--token-bytes", type=Path, required=True)
    ap.add_argument("--bit-checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init-from", type=Path, default=None)
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--states-per-token", type=int, default=4)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ff", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bit-lr", type=float, default=1e-4)
    ap.add_argument("--lambda-bit", type=float, default=0.1)
    ap.add_argument("--train-bit", action="store_true")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(1234)
    tb = load_token_bytes(args.token_bytes)
    ids = np.concatenate([np.load(p, mmap_mode="r") for p in args.tokens])
    print(f"[tokens] {len(ids)/1e6:.1f}M tokens vocab {len(tb)}", flush=True)
    split = int(len(ids) * 0.98)

    bit_model = load_bit_model(args.bit_checkpoint, device)
    if not args.train_bit:
        for p in bit_model.parameters():
            p.requires_grad_(False)
    cfg = BitFocalConfig(
        vocab=len(tb),
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        ff=args.ff,
        context=args.context,
        states_per_token=args.states_per_token,
        bit_dropout=tuple(
            max(0.0, 0.20 * (1 - i / max(1, args.layers - 1)))
            for i in range(args.layers)
        ),
        gate_init=tuple(
            1.5 - 1.5 * i / max(1, args.layers - 1) for i in range(args.layers)
        ),
    )
    model = BitFocalLM(cfg, bit_model, freeze_bit_encoder=not args.train_bit).to(device)
    if args.init_from is not None:
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"[tokens] resumed {args.init_from}", flush=True)
    token_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith("bit_encoder.")
    ]
    bit_params = [p for p in bit_model.parameters() if p.requires_grad]
    print(
        f"[tokens] params {sum(p.numel() for p in model.parameters()):,} "
        f"trainable {sum(p.numel() for p in token_params)+sum(p.numel() for p in bit_params):,}",
        flush=True,
    )
    groups = [{"params": token_params, "lr": args.lr}]
    if args.train_bit:
        groups.append({"params": bit_params, "lr": args.bit_lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(7)
    t0 = time.time()
    ce_run = bit_run = 0.0
    for step in range(1, args.steps + 1):
        tok, tgt, byte, span, mask = make_batch(
            ids[:split], tb, args.context, args.batch, rng
        )
        tok, tgt, byte, span = (
            tok.to(device),
            tgt.to(device),
            byte.to(device),
            span.to(device),
        )
        out = model(tok, byte, span)
        ce = F.cross_entropy(
            out["logits"].reshape(-1, cfg.vocab), tgt.reshape(-1)
        )
        bit_mask = mask.to(device).repeat_interleave(8, dim=1)
        bit = F.binary_cross_entropy_with_logits(
            out["bit_logits"], out["bit_targets"], reduction="none"
        ).masked_select(bit_mask).mean()
        loss = ce + args.lambda_bit * bit
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(token_params + bit_params, 1.0)
        warm = min(1.0, step / max(1, args.warmup))
        progress = step / max(1, args.steps)
        for g, base in zip(opt.param_groups, [args.lr] + ([args.bit_lr] if args.train_bit else [])):
            g["lr"] = base * warm * 0.5 * (1 + math.cos(math.pi * progress))
        opt.step()
        ce_run += float(ce.detach())
        bit_run += float(bit.detach())
        if step % args.log_every == 0:
            print(
                f"[tokens] step {step}/{args.steps} ce {ce_run/args.log_every:.4f} "
                f"bit {bit_run/args.log_every:.4f} lr {opt.param_groups[0]['lr']:.2e} "
                f"{step/(time.time()-t0):.1f} steps/s",
                flush=True,
            )
            ce_run = bit_run = 0.0
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(model, ids[split:], tb, args, device)
            print(f"[tokens] eval {json.dumps(ev)}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg.__dict__,
                    "bit_checkpoint": str(args.bit_checkpoint),
                    "token_bytes": str(args.token_bytes),
                    "steps": step,
                },
                args.out,
            )
            print(f"[tokens] saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
