#!/usr/bin/env python3
"""Generate bytes with a trained byte head on a frozen binary model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from generate import encode, load_model  # noqa: E402
from binarylm.bytehead import ByteHead  # noqa: E402


def last_feature(model, x):
    cap = {}

    def hook(_m, _i, out):
        cap["z"] = out[0]

    h = model.gru.register_forward_hook(hook)
    with torch.no_grad():
        _, _, banks = model(x, return_banks=True)
    h.remove()
    z = cap["z"][:, -1, :]
    b = banks.permute(1, 2, 0, 3).reshape(x.shape[0], x.shape[1], -1)[:, -1, :]
    return torch.cat([z, b], dim=-1)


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
    ap.add_argument("--ascii", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    base = load_model(args.checkpoint, device)
    ck = torch.load(args.head, map_location=device, weights_only=False)
    cfg = ck["config"]
    head = ByteHead(in_dim=cfg["in_dim"], hidden=cfg["hidden"]).to(device)
    head.load_state_dict(ck["head"])
    head.eval()

    pbits = encode(args.prompt)
    x = torch.cat(
        [
            torch.zeros(1, 1, device=device),
            torch.from_numpy(pbits.astype(np.float32)).unsqueeze(0).to(device),
        ],
        dim=1,
    )
    x = x * 2 - 1
    x[:, 0] = 0.0
    feat = last_feature(base, x)
    out = []
    candidates = torch.arange(256, device=device)
    for _ in range(args.bytes):
        logits = head(feat)[0] / max(1e-3, args.temperature)
        if args.ascii:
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
        bits = torch.tensor(
            [[(byte >> (7 - j)) & 1 for j in range(8)]],
            device=device,
            dtype=torch.float32,
        )
        feat = last_feature(base, bits * 2 - 1)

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
