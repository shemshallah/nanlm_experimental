#!/usr/bin/env python3
"""Generate bytes from a trained bit-focal LM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from binarylm.bitfocal import BitFocalConfig, BitFocalLM
from binarylm.model import BinaryLM


def load_model(ckpt: Path, device: torch.device) -> tuple[BitFocalLM, BitFocalConfig]:
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = BitFocalConfig(**ck["config"])
    bit_ck = torch.load(ck["bit_checkpoint"], map_location=device, weights_only=False)
    bit_model = BinaryLM.from_state_dict(
        bit_ck["model"],
        seed=bit_ck.get("config", {}).get("seed", 1234),
        shared_config=bit_ck.get("shared_config"),
        delta_config=bit_ck.get("delta_config"),
    ).to(device)
    model = BitFocalLM(cfg, bit_model, freeze_bit_encoder=True).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg


@torch.no_grad()
def generate(
    model: BitFocalLM,
    prompt: str,
    n_bytes: int,
    top_p: float,
    temperature: float,
    rep_penalty: float,
    no_repeat_ngram: int,
    seed: int,
    device: torch.device,
) -> str:
    torch.manual_seed(seed)
    ids = list(prompt.encode("utf-8", errors="replace"))
    out: list[int] = []
    for _ in range(n_bytes):
        ctx = ids[-model.cfg.context :]
        x = torch.tensor([ctx], dtype=torch.long, device=device)
        logits = model(x)["logits"][0, -1] / max(1e-3, temperature)
        logits = logits.clone()
        logits[:] = logits
        recent = out[-8:]
        if rep_penalty > 0 and recent:
            rt = torch.tensor(recent, device=device)
            hit = (torch.arange(256, device=device)[:, None] == rt[None, :]).any(-1)
            logits = logits - rep_penalty * hit.float()
        if no_repeat_ngram > 1 and len(out) >= no_repeat_ngram - 1:
            grams = {
                tuple(out[i : i + no_repeat_ngram])
                for i in range(len(out) - no_repeat_ngram + 1)
            }
            ctx_ng = tuple(out[-(no_repeat_ngram - 1) :])
            blocked = torch.tensor(
                [(ctx_ng + (int(c),)) in grams for c in range(256)],
                device=device,
                dtype=torch.bool,
            )
            logits = logits.masked_fill(blocked, -1e9)
        probs = torch.softmax(logits, dim=0)
        order = torch.argsort(probs, descending=True)
        probs = probs[order]
        cum = torch.cumsum(probs, 0)
        keep = int((cum <= top_p).sum().item()) + 1
        keep = max(1, min(keep, probs.numel()))
        pick = order[int(torch.multinomial(probs[:keep], 1).item())]
        byte = int(pick.item())
        ids.append(byte)
        out.append(byte)
    return bytes(out).decode("utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--prompt", default="The ")
    ap.add_argument("--bytes", type=int, default=200)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--rep-penalty", type=float, default=1.0)
    ap.add_argument("--no-repeat-ngram", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, _ = load_model(args.checkpoint, device)
    text = generate(
        model,
        args.prompt,
        args.bytes,
        args.top_p,
        args.temperature,
        args.rep_penalty,
        args.no_repeat_ngram,
        args.seed,
        device,
    )
    result = {
        "checkpoint": str(args.checkpoint),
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
