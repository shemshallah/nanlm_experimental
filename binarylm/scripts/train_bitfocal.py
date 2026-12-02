#!/usr/bin/env python3
"""Train the bit-focal token LM on natural text bytes.

The bit encoder is the existing bank/GRU binary model.  The token model is a
causal byte Transformer that cross-attends to the bit-state sequence at every
layer.  Losses:

    token CE + lambda_bit * bit CE + lambda_align * byte-from-bit CE
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from binarylm.bitfocal import BitFocalConfig, BitFocalLM
from binarylm.model import BinaryLM


def read_text(path: Path, max_bytes: int) -> bytes:
    if not path.exists():
        raise SystemExit(f"missing {path}")
    out = bytearray()
    if path.suffix == ".gz" or path.name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", errors="replace") as f:
            for line in f:
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = doc.get("text", "")
                out.extend(text.encode("utf-8", errors="replace"))
                if len(out) >= max_bytes:
                    break
    else:
        out.extend(path.read_bytes()[:max_bytes])
    return bytes(out[:max_bytes])


def load_bit_model(path: Path, device: torch.device) -> BinaryLM:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = BinaryLM.from_state_dict(
        ck["model"],
        seed=ck.get("config", {}).get("seed", 1234),
        shared_config=ck.get("shared_config"),
        delta_config=ck.get("delta_config"),
    ).to(device)
    return model


def batches(data: np.ndarray, batch: int, context: int, steps: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(data) - context - 1
    for _ in range(steps):
        starts = rng.integers(0, n, size=batch)
        seq = np.stack([data[s : s + context + 1] for s in starts])
        yield torch.from_numpy(seq.astype(np.int64))


@torch.no_grad()
def corrupt(x: torch.Tensor, rate: float, mode: str = "bitflip") -> torch.Tensor:
    if rate <= 0:
        return x
    b, t = x.shape
    if mode == "bitrev":
        bits = ((x.unsqueeze(-1) >> torch.arange(7, -1, -1, device=x.device)) & 1)
        bits = bits.flip(-1)
        out = torch.zeros(b, t, dtype=torch.long, device=x.device)
        for j in range(8):
            out = (out << 1) | bits[..., j]
        return out
    if mode == "erase":
        mask = torch.rand(b, t, device=x.device) < rate
        return x.masked_fill(mask, 0)
    bits = ((x.unsqueeze(-1) >> torch.arange(7, -1, -1, device=x.device)) & 1)
    if mode == "burst":
        width = max(1, int(t * rate))
        start = torch.randint(0, max(1, t - width), (b, 1), device=x.device)
        pos = torch.arange(t, device=x.device).unsqueeze(0)
        mask = (pos >= start) & (pos < start + width)
        flip = mask.unsqueeze(-1).expand(b, t, 8).clone()
    else:
        flip = torch.rand(b, t, 8, device=x.device) < rate
    bits = bits ^ flip.long()
    out = torch.zeros(b, t, dtype=torch.long, device=x.device)
    for j in range(8):
        out = (out << 1) | bits[..., j]
    return out


def evaluate(model, data, batch, context, device, n_batches=8, flip=0.0, mode="bitflip"):
    import time as _time
    _t0 = _time.time()
    model.eval()
    ce_sum = bit_sum = correct = total = gate_sum = gate_n = 0
    for seq in batches(data, batch, context, n_batches, seed=12345):
        seq = seq.to(device)
        inp = corrupt(seq[:, :-1], flip, mode)
        out = model(inp)
        tgt = seq[:, 1:]
        ce = F.cross_entropy(
            out["logits"].reshape(-1, out["logits"].shape[-1]),
            tgt.reshape(-1),
            reduction="sum",
        )
        bit = F.binary_cross_entropy_with_logits(
            out["bit_logits"], out["bit_targets"], reduction="sum"
        )
        ce_sum += float(ce.detach())
        bit_sum += float(bit.detach())
        if out.get("gate") is not None:
            gate_sum += float(out["gate"].mean())
            gate_n += 1
        correct += int((out["logits"].argmax(-1) == tgt).sum())
        total += tgt.numel()
    model.train()
    return {
        "bytes": total,
        "byte_bpb": ce_sum / max(1, total) / math.log(2),
        "bit_bpb": bit_sum / max(1, total * 8) / math.log(2),
        "accuracy": correct / max(1, total),
        "gate": gate_sum / max(1, gate_n) if gate_n else None,
        "seconds": _time.time() - _t0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", type=Path, required=True)
    ap.add_argument("--bit-checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-bytes", type=int, default=50_000_000)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ff", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bit-lr", type=float, default=1e-4)
    ap.add_argument("--lambda-bit", type=float, default=0.1)
    ap.add_argument("--lambda-align", type=float, default=0.1)
    ap.add_argument("--train-bit", action="store_true")
    ap.add_argument("--no-bit-cross", action="store_true")
    ap.add_argument("--bit-flip", type=float, default=0.0)
    ap.add_argument("--eval-flips", default="0")
    ap.add_argument("--learned-gate", action="store_true")
    ap.add_argument("--gate-weight", type=float, default=0.1)
    ap.add_argument("--noisy-fraction", type=float, default=0.5)
    ap.add_argument("--hard-gate", action="store_true")
    ap.add_argument("--eval-modes", default="")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(1234)
    text = read_text(args.text, args.max_bytes)
    if len(text) < args.context * args.batch * 4:
        raise SystemExit("text too small")
    split = int(len(text) * 0.98)
    train = np.frombuffer(text[:split], dtype=np.uint8)
    val = np.frombuffer(text[split:], dtype=np.uint8)
    print(f"[bitfocal] text {len(text)/1e6:.1f}MB train {len(train)/1e6:.1f}MB", flush=True)

    bit_model = load_bit_model(args.bit_checkpoint, device)
    if not args.train_bit:
        for p in bit_model.parameters():
            p.requires_grad_(False)

    cfg = BitFocalConfig(
        vocab=256,
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        ff=args.ff,
        context=args.context,
        bit_dropout=tuple(
            max(0.0, 0.20 * (1 - i / max(1, args.layers - 1)))
            for i in range(args.layers)
        ),
        gate_init=tuple(
            1.5 - 1.5 * i / max(1, args.layers - 1) for i in range(args.layers)
        ),
        use_bit_cross=not args.no_bit_cross,
        learned_gate=args.learned_gate,
        hard_gate=args.hard_gate,
    )
    model = BitFocalLM(cfg, bit_model, freeze_bit_encoder=not args.train_bit).to(device)
    token_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith("bit_encoder.")
    ]
    bit_params = [p for p in bit_model.parameters() if p.requires_grad]
    print(
        f"[bitfocal] params {sum(p.numel() for p in model.parameters()):,} "
        f"trainable {sum(p.numel() for p in token_params) + sum(p.numel() for p in bit_params):,}",
        flush=True,
    )

    groups = [{"params": token_params, "lr": args.lr}]
    if args.train_bit:
        groups.append({"params": bit_params, "lr": args.bit_lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.01, betas=(0.9, 0.95))
    total_steps = args.steps
    step = 0
    t0 = time.time()
    ce_run = bit_run = align_run = 0.0
    for seq in batches(train, args.batch, args.context, total_steps, seed=7):
        seq = seq.to(device)
        inp, tgt = seq[:, :-1], seq[:, 1:]
        noisy = (
            bool(torch.rand(1).item() < args.noisy_fraction)
            if args.learned_gate
            else True
        )
        flip = args.bit_flip if noisy else 0.0
        inp = corrupt(inp, flip, "bitflip")
        gate_target = None
        if args.learned_gate:
            gate_target = torch.full(
                (inp.shape[0],), 1.0 if noisy else 0.0, device=device
            )
        out = model(inp, gate_target=gate_target)
        ce = F.cross_entropy(
            out["logits"].reshape(-1, 256), tgt.reshape(-1)
        )
        bit = F.binary_cross_entropy_with_logits(
            out["bit_logits"], out["bit_targets"]
        )
        align = F.cross_entropy(
            out["byte_from_bit"][:, :-1].reshape(-1, 256), tgt[:, 1:].reshape(-1)
        )
        loss = ce + args.lambda_bit * bit + args.lambda_align * align
        if out.get("gate_loss") is not None:
            loss = loss + args.gate_weight * out["gate_loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(token_params + bit_params, 1.0)
        lr_scale = min(1.0, (step + 1) / max(1, args.warmup))
        base_lrs = [args.lr] + ([args.bit_lr] if args.train_bit else [])
        progress = step / max(1, total_steps)
        for g, base in zip(opt.param_groups, base_lrs):
            g["lr"] = base * lr_scale * (0.5 * (1 + math.cos(math.pi * progress)))
        opt.step()
        ce_run += float(ce.detach())
        bit_run += float(bit.detach())
        align_run += float(align.detach())
        step += 1
        if step % args.log_every == 0:
            n = args.log_every
            print(
                f"[bitfocal] step {step}/{total_steps} ce {ce_run/n:.4f} "
                f"bit {bit_run/n:.4f} align {align_run/n:.4f} "
                f"lr {opt.param_groups[0]['lr']:.2e} "
                f"{step/(time.time()-t0):.1f} steps/s",
                flush=True,
            )
            ce_run = bit_run = align_run = 0.0
        if step % args.eval_every == 0 or step == total_steps:
            for flip in [float(x) for x in args.eval_flips.split(",") if x]:
                ev = evaluate(
                    model, val, min(16, args.batch), args.context, device, flip=flip
                )
                ev["bit_flip"] = flip
                ev["mode"] = "bitflip"
                print(f"[bitfocal] eval {json.dumps(ev)}", flush=True)
            for spec in [x for x in args.eval_modes.split(",") if ":" in x]:
                mode, rate = spec.split(":", 1)
                ev = evaluate(
                    model,
                    val,
                    min(16, args.batch),
                    args.context,
                    device,
                    flip=float(rate),
                    mode=mode,
                )
                ev["mode"] = mode
                ev["bit_flip"] = float(rate)
                print(f"[bitfocal] eval {json.dumps(ev)}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": cfg.__dict__,
            "bit_checkpoint": str(args.bit_checkpoint),
            "steps": step,
        },
        args.out,
    )
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
