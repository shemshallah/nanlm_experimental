#!/usr/bin/env python3
"""Generate bytes with causal attention over binary-model state sequences."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from generate import encode, load_model  # noqa: E402
from binarylm.byteattn import ByteAttentionHead  # noqa: E402


def state_sequence(model, bits):
    """States at byte boundaries; state k summarises bytes [0, k)."""
    x = torch.cat(
        [torch.zeros(1, 1, device=bits.device, dtype=bits.dtype), bits.unsqueeze(0)],
        dim=1,
    )
    cap = {}

    def hook(_m, _i, out):
        cap["z"] = out[0]

    h = model.gru.register_forward_hook(hook)
    with torch.no_grad():
        _, _, banks = model(x.float() * 2 - 1, return_banks=True)
    h.remove()
    z = cap["z"]
    b = banks.permute(1, 2, 0, 3).reshape(1, x.shape[1], -1)
    feat = torch.cat([z, b], dim=-1)
    # Skip the leading zero token: byte-boundary states are at 8, 16, ...
    return feat[:, 8::8, :]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--prompt", default="The ")
    ap.add_argument("--bytes", type=int, default=32)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--rep-penalty", type=float, default=1.0)
    ap.add_argument("--no-repeat-ngram", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    base = load_model(args.checkpoint, device)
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

    pbits = encode(args.prompt)
    bits = torch.from_numpy(pbits.astype(np.float32)).to(device)
    out = []
    candidates = torch.arange(256, device=device)
    for _ in range(args.bytes):
        states = state_sequence(base, bits)
        logits = head(states)[0, -1] / max(1e-3, args.temperature)
        mask = (candidates < 32) | (candidates > 126)
        logits = logits.masked_fill(mask, -1e9)
        recent = out[-8:]
        if args.rep_penalty > 0 and recent:
            rt = torch.tensor(recent, device=device)
            hit = (candidates[:, None] == rt[None, :]).any(-1).float()
            logits = logits - args.rep_penalty * hit
        if args.no_repeat_ngram > 1 and len(out) >= args.no_repeat_ngram - 1:
            grams = {
                tuple(out[i : i + args.no_repeat_ngram])
                for i in range(len(out) - args.no_repeat_ngram + 1)
            }
            ctx = tuple(out[-(args.no_repeat_ngram - 1) :])
            blocked = torch.tensor(
                [(ctx + (int(c),)) in grams for c in candidates.cpu()],
                device=device,
                dtype=torch.bool,
            )
            logits = logits.masked_fill(blocked, -1e9)
        probs = torch.softmax(logits, dim=0)
        order = torch.argsort(probs, descending=True)
        probs = probs[order]
        cum = torch.cumsum(probs, 0)
        keep = int((cum <= args.top_p).sum().item()) + 1
        keep = max(1, min(keep, probs.numel()))
        nucleus = order[:keep]
        pick = nucleus[int(torch.multinomial(probs[:keep], 1).item())]
        byte = int(pick.item())
        out.append(byte)
        new_bits = torch.tensor(
            [(byte >> (7 - j)) & 1 for j in range(8)],
            device=device,
            dtype=torch.float32,
        )
        bits = torch.cat([bits, new_bits])

    text = bytes(out).decode("ascii", errors="replace")
    result = {
        "checkpoint": str(args.checkpoint),
        "head": str(args.head),
        "prompt": args.prompt,
        "bytes": args.bytes,
        "top_p": args.top_p,
        "temperature": args.temperature,
        "rep_penalty": args.rep_penalty,
        "no_repeat_ngram": args.no_repeat_ngram,
        "seed": args.seed,
        "sample": text,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
