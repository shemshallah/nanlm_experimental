#!/usr/bin/env python3
"""Teacher-forced versus free-running bit accuracy over positions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from generate import encode, load_model  # noqa: E402


@torch.no_grad()
def run(model, text: str, prompt_bytes: int, gen_bits: int, temp: float, seed: int, device):
    bits = encode(text)
    prompt_bits = min(prompt_bytes * 8, max(1, bits.size - 1))
    total = min(bits.size, prompt_bits + gen_bits)
    true = bits[:total]
    x = np.concatenate([[0], true[:-1]]).astype(np.float32) * 2 - 1
    x[0] = 0.0
    state = model.init_state(1, device)
    logits, state = model(torch.from_numpy(x).unsqueeze(0).to(device), state)
    logits = logits[0]
    target = torch.from_numpy(true.astype(np.float32)).to(device)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, target, reduction="none"
    ).cpu().numpy()
    tf_pred = (torch.sigmoid(logits).cpu().numpy() > 0.5).astype(np.uint8)
    tf_acc = (tf_pred == true).astype(np.float32)

    # free-running from the prompt
    torch.manual_seed(seed)
    pbits = true[:prompt_bits]
    x = np.concatenate([[0], pbits]).astype(np.float32) * 2 - 1
    x[0] = 0.0
    state = model.init_state(1, device)
    logits, state = model(torch.from_numpy(x).unsqueeze(0).to(device), state)
    logits = logits[0, -1]
    fr_pred = []
    fr_acc = []
    for i in range(prompt_bits, total):
        p = torch.sigmoid(logits / max(1e-3, temp)).item()
        bit = 1 if torch.rand(1, device=device).item() < p else 0
        fr_pred.append(bit)
        fr_acc.append(float(bit == int(true[i])))
        nxt = torch.tensor([[bit * 2.0 - 1.0]], device=device)
        logits, state = model(nxt, state)
        logits = logits[0, 0]

    def curve(acc):
        out = []
        for start in range(0, len(acc), 32):
            chunk = acc[start : start + 32]
            out.append({"start": start + prompt_bits, "n": len(chunk), "acc": float(np.mean(chunk))})
        return out

    return {
        "text_bits": int(bits.size),
        "prompt_bits": prompt_bits,
        "generated_bits": total - prompt_bits,
        "teacher_forced_bpb": float(bce[prompt_bits:].mean()),
        "teacher_forced_accuracy": float(tf_acc[prompt_bits:].mean()),
        "free_running_accuracy": float(np.mean(fr_acc)) if fr_acc else None,
        "teacher_curve": curve(tf_acc[prompt_bits:].tolist()),
        "free_curve": curve(fr_acc),
        "free_bits": fr_pred,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--name", action="append", default=None)
    ap.add_argument("--text", required=True)
    ap.add_argument("--prompt-bytes", type=int, default=16)
    ap.add_argument("--gen-bits", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    names = args.name or [Path(p).parent.name for p in args.checkpoint]
    results = []
    for name, path in zip(names, args.checkpoint):
        model = load_model(Path(path), device)
        r = run(model, args.text, args.prompt_bytes, args.gen_bits, args.temperature, args.seed, device)
        r["name"] = name
        r["checkpoint"] = path
        results.append(r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("teacher_curve", "free_curve", "free_bits")}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
