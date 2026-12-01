#!/usr/bin/env python3
"""Generate text from a bit-focal BPE LM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from binarylm.bitfocal import BitFocalConfig, BitFocalLM
from binarylm.model import BinaryLM


def load_model(ckpt: Path, device):
    from tokenizers import Tokenizer

    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = BitFocalConfig(**ck["config"])
    bit_ck = torch.load(ck["bit_checkpoint"], map_location=device, weights_only=False)
    bit = BinaryLM.from_state_dict(
        bit_ck["model"],
        seed=bit_ck.get("config", {}).get("seed", 1234),
        shared_config=bit_ck.get("shared_config"),
        delta_config=bit_ck.get("delta_config"),
    ).to(device)
    model = BitFocalLM(cfg, bit, freeze_bit_encoder=True).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = Tokenizer.from_file(ck["tokenizer"])
    return model, tok


def token_bytes(tok) -> list[bytes]:
    out = []
    for i in range(tok.get_vocab_size()):
        try:
            out.append(tok.decode([i]).encode("utf-8"))
        except Exception:
            out.append(b"")
    return out


@torch.no_grad()
def generate(model, tok, tb, prompt, n_tokens, top_p, temperature, seed, device):
    torch.manual_seed(seed)
    ids = tok.encode(prompt).ids
    raw = bytearray()
    for i in ids:
        raw.extend(tb[i])
    out_ids: list[int] = []
    for _ in range(n_tokens):
        ctx_ids = ids[-model.cfg.context :]
        ctx_bytes = bytearray()
        spans = []
        pos = 0
        for i in ctx_ids:
            n = len(tb[i])
            spans.append((pos, pos + max(1, n)))
            ctx_bytes.extend(tb[i])
            pos += max(1, n)
        x = torch.tensor([ctx_ids], dtype=torch.long, device=device)
        b = torch.tensor(
            [list(ctx_bytes)[:pos]], dtype=torch.long, device=device
        )
        sp = torch.tensor([spans], dtype=torch.long, device=device)
        logits = model(x, b, sp)["logits"][0, -1] / max(1e-3, temperature)
        probs = torch.softmax(logits, dim=0)
        order = torch.argsort(probs, descending=True)
        probs = probs[order]
        cum = torch.cumsum(probs, 0)
        keep = int((cum <= top_p).sum().item()) + 1
        keep = max(1, min(keep, probs.numel()))
        pick = order[int(torch.multinomial(probs[:keep], 1).item())]
        tid = int(pick.item())
        out_ids.append(tid)
        ids.append(tid)
        raw.extend(tb[tid])
    return tok.decode(ids)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--prompt", default="The ")
    ap.add_argument("--tokens", type=int, default=100)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, tok = load_model(args.checkpoint, device)
    tb = token_bytes(tok)
    text = generate(
        model,
        tok,
        tb,
        args.prompt,
        args.tokens,
        args.top_p,
        args.temperature,
        args.seed,
        device,
    )
    result = {
        "checkpoint": str(args.checkpoint),
        "prompt": args.prompt,
        "tokens": args.tokens,
        "top_p": args.top_p,
        "temperature": args.temperature,
        "seed": args.seed,
        "sample": text,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
