#!/usr/bin/env python3
"""Train the bit-focal LM with a 16k byte-level BPE tokenizer.

Each token contributes `--states-per-token` bit states, sampled evenly across
its byte span, to the causal cross-attention.  The bit encoder can be frozen or
fine-tuned.  The BPE is byte-level, so every byte remains representable.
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
    out = bytearray()
    if path.name.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", errors="replace") as f:
            for line in f:
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out.extend(doc.get("text", "").encode("utf-8", errors="replace"))
                if len(out) >= max_bytes:
                    break
    else:
        out.extend(path.read_bytes()[:max_bytes])
    return bytes(out[:max_bytes])


def build_tokenizer(path: Path, sample: bytes, vocab: int):
    from tokenizers import ByteLevelBPETokenizer, Tokenizer

    if path.exists():
        return Tokenizer.from_file(str(path))
    tok = ByteLevelBPETokenizer()
    text = sample.decode("ascii", errors="ignore")

    def chunks():
        for i in range(0, len(text), 1_000_000):
            yield text[i : i + 1_000_000]

    tok.train_from_iterator(
        chunks(), vocab_size=vocab, min_frequency=2, special_tokens=["<pad>"]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return Tokenizer.from_file(str(path))


def load_bit_model(path: Path, device: torch.device) -> BinaryLM:
    ck = torch.load(path, map_location=device, weights_only=False)
    return BinaryLM.from_state_dict(
        ck["model"],
        seed=ck.get("config", {}).get("seed", 1234),
        shared_config=ck.get("shared_config"),
        delta_config=ck.get("delta_config"),
    ).to(device)


def make_batch(ids, offsets, data, tokens, batch, rng):
    n = len(ids) - tokens - 1
    starts = rng.integers(0, n, size=batch)
    tok_in, tok_tgt, byte_list, span_list = [], [], [], []
    for s in starts:
        tok_in.append(ids[s : s + tokens])
        tok_tgt.append(ids[s + 1 : s + tokens + 1])
        b0 = int(offsets[s, 0])
        b1 = int(offsets[s + tokens - 1, 1])
        byte_list.append(data[b0:b1])
        span_list.append(offsets[s : s + tokens] - b0)
    max_l = max(len(b) for b in byte_list)
    byte_t = torch.zeros(batch, max_l, dtype=torch.long)
    span_t = torch.zeros(batch, tokens, 2, dtype=torch.long)
    mask = torch.zeros(batch, max_l, dtype=torch.bool)
    for i, (b, sp) in enumerate(zip(byte_list, span_list)):
        byte_t[i, : len(b)] = torch.from_numpy(b.astype(np.int64))
        mask[i, : len(b)] = True
        sp = sp.copy()
        sp[:, 0] = np.clip(sp[:, 0], 0, max(0, len(b) - 1))
        sp[:, 1] = np.clip(sp[:, 1], sp[:, 0] + 1, len(b))
        span_t[i] = torch.from_numpy(sp.astype(np.int64))
    return (
        torch.from_numpy(np.stack(tok_in)).long(),
        torch.from_numpy(np.stack(tok_tgt)).long(),
        byte_t,
        span_t,
        mask,
    )


@torch.no_grad()
def evaluate(model, ids, offsets, data, args, device, n_batches=8):
    model.eval()
    ce_sum = bits = total = bit_count = 0
    correct = 0
    rng = np.random.default_rng(999)
    for _ in range(n_batches):
        tok, tgt, byte, span, mask = make_batch(
            ids, offsets, data, args.context, min(16, args.batch), rng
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
    ap.add_argument("--text", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--vocab", type=int, default=16000)
    ap.add_argument("--bit-checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init-from", type=Path, default=None)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--max-bytes", type=int, default=200_000_000)
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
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
    ap.add_argument("--no-bit-cross", action="store_true")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(1234)
    raw = read_text(args.text, args.max_bytes)
    tok = build_tokenizer(args.tokenizer, raw[:20_000_000], args.vocab)
    text = raw.decode("ascii", errors="ignore")
    enc = tok.encode(text)
    ids = np.asarray(enc.ids, dtype=np.int32)
    offsets = np.asarray(enc.offsets, dtype=np.int32)
    data = np.frombuffer(text.encode("ascii"), dtype=np.uint8)
    print(
        f"[bitfocal-bpe] chars {len(text)/1e6:.1f}M tokens {len(ids)/1e6:.1f}M "
        f"vocab {tok.get_vocab_size()} bytes {len(data)/1e6:.1f}M",
        flush=True,
    )
    split = int(len(ids) * 0.98)

    bit_model = load_bit_model(args.bit_checkpoint, device)
    if not args.train_bit:
        for p in bit_model.parameters():
            p.requires_grad_(False)
    cfg = BitFocalConfig(
        vocab=tok.get_vocab_size(),
        dim=args.dim,
        layers=args.layers,
        heads=args.heads,
        ff=args.ff,
        context=args.context,
        states_per_token=args.states_per_token,
        use_bit_cross=not getattr(args, "no_bit_cross", False),
        use_byte_from_bit=False,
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
        print(f"[bitfocal-bpe] resumed {args.init_from}", flush=True)
    token_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith("bit_encoder.")
    ]
    bit_params = [p for p in bit_model.parameters() if p.requires_grad]
    print(
        f"[bitfocal-bpe] params {sum(p.numel() for p in model.parameters()):,} "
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
        tok_in, tok_tgt, byte, span, mask = make_batch(
            ids[:split], offsets[:split], data, args.context, args.batch, rng
        )
        tok_in, tok_tgt, byte, span = (
            tok_in.to(device),
            tok_tgt.to(device),
            byte.to(device),
            span.to(device),
        )
        out = model(tok_in, byte, span)
        ce = F.cross_entropy(
            out["logits"].reshape(-1, cfg.vocab), tok_tgt.reshape(-1)
        )
        bit_mask = mask.to(device).repeat_interleave(8, dim=1)
        bit = F.binary_cross_entropy_with_logits(
            out["bit_logits"], out["bit_targets"], reduction="none"
        )
        bit = bit.masked_select(bit_mask).mean()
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
                f"[bitfocal-bpe] step {step}/{args.steps} ce {ce_run/args.log_every:.4f} "
                f"bit {bit_run/args.log_every:.4f} lr {opt.param_groups[0]['lr']:.2e} "
                f"{step/(time.time()-t0):.1f} steps/s",
                flush=True,
            )
            ce_run = bit_run = 0.0
        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate(
                model, ids[split:], offsets[split:], data, args, device
            )
            print(f"[bitfocal-bpe] eval {json.dumps(ev)}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg.__dict__,
                    "bit_checkpoint": str(args.bit_checkpoint),
                    "tokenizer": str(args.tokenizer),
                    "steps": step,
                },
                args.out,
            )
            print(f"[bitfocal-bpe] saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
