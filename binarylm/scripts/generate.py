#!/usr/bin/env python3
"""Bit-level generation and teacher-forced text scoring.

The primary model sees raw bits.  Generation feeds a UTF-8 prompt as bits,
then samples the next bit autoregressively from the model's Bernoulli logit.
The generated bits are decoded back to UTF-8 with replacement for invalid
sequences.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from binarylm.model import BinaryLM


def encode(text: str) -> np.ndarray:
    raw = text.encode("utf-8", errors="replace")
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).astype(np.uint8)


def decode(bits: np.ndarray) -> str:
    if bits.size % 8:
        bits = np.concatenate([bits, np.zeros(8 - bits.size % 8, dtype=np.uint8)])
    raw = np.packbits(bits.astype(np.uint8)).tobytes()
    return raw.decode("utf-8", errors="replace")


def load_model(path: Path, device: torch.device) -> BinaryLM:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = BinaryLM.from_state_dict(
        ck["model"],
        seed=ck.get("config", {}).get("seed", 1234),
        shared_config=ck.get("shared_config"),
        delta_config=ck.get("delta_config"),
    ).to(device)
    model.eval()
    return model


@torch.no_grad()
def generate(
    model: BinaryLM,
    prompt: str,
    nbits: int,
    temperature: float,
    seed: int,
    device: torch.device,
) -> str:
    torch.manual_seed(seed)
    pbits = encode(prompt)
    # Input at step t is y_{t-1}; feed a leading zero then the prompt.
    x = torch.tensor([0] + pbits.tolist(), device=device, dtype=torch.float32)
    x = x * 2 - 1
    x[0] = 0.0
    state = model.init_state(1, device)
    logits, state = model(x.unsqueeze(0), state)
    out = []
    for i in range(nbits):
        logit = logits[0, -1] / max(1e-3, temperature)
        p = torch.sigmoid(logit).item()
        bit = 1 if torch.rand(1, device=device).item() < p else 0
        out.append(bit)
        nxt = torch.tensor([[bit * 2.0 - 1.0]], device=device)
        logits, state = model(nxt, state)
    return decode(np.array(out, dtype=np.uint8))


@torch.no_grad()
def score_text(model: BinaryLM, text: str, device: torch.device) -> dict:
    bits = encode(text)
    if bits.size < 2:
        return {"bits": int(bits.size)}
    x = np.concatenate([[0], bits[:-1]]).astype(np.float32) * 2 - 1
    x[0] = 0.0
    state = model.init_state(1, device)
    logits, _ = model(torch.from_numpy(x).unsqueeze(0).to(device), state)
    target = torch.from_numpy(bits.astype(np.float32)).to(device).unsqueeze(0)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, target, reduction="none"
    ).cpu().numpy()
    pred = (torch.sigmoid(logits).cpu().numpy() > 0.5).astype(np.uint8)
    return {
        "bits": int(bits.size),
        "bpb": float(bce.mean()),
        "bit_accuracy": float((pred == bits).mean()),
        "byte_accuracy": float(
            (pred.reshape(-1, 8) == bits.reshape(-1, 8)).all(axis=1).mean()
        )
        if bits.size % 8 == 0
        else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--prompt", default="The ")
    ap.add_argument("--bits", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--score-text", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = load_model(args.checkpoint, device)
    sample = generate(
        model, args.prompt, args.bits, args.temperature, args.seed, device
    )
    score = score_text(model, args.score_text, device) if args.score_text else None
    result = {
        "checkpoint": str(args.checkpoint),
        "prompt": args.prompt,
        "bits": args.bits,
        "temperature": args.temperature,
        "seed": args.seed,
        "sample": sample,
        "score": score,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
