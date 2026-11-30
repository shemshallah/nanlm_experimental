#!/usr/bin/env python3
"""Cross-phase evaluation matrix.

Loads each phase checkpoint and scores every phase validation stream.  This is
the saturation/forgetting view: a checkpoint should improve on the phase it
just trained, and later checkpoints should not destroy earlier-phase skill.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from binarylm.evaluate import evaluate_text, load_bits, score_bits
from binarylm.model import BinaryLM


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=Path("artifacts/run"))
    ap.add_argument("--corpora-dir", type=Path, default=Path("artifacts/corpora"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/run/cross_eval.json"))
    ap.add_argument("--max-bits", type=int, default=16_777_216)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.backends.cudnn.enabled = False
    val_text = (args.run_dir / "val_text.bin").read_bytes()
    phases = []
    for p in sorted(args.corpora_dir.glob("*_val.bin")):
        phases.append(p.name[: -len("_val.bin")])
    phases = sorted(phases)

    ckpts = [p for p in sorted(args.run_dir.glob("phase*.pt"))]
    final = args.run_dir / "final.pt"
    if final.exists():
        ckpts.append(final)
    # Keep the last occurrence of each checkpoint name; dedupe by bits.
    seen = set()
    unique = []
    for p in ckpts:
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            key = int(ck.get("bits_seen", -1))
        except Exception:
            continue
        if key in seen:
            continue
        seen.add(key)
        unique.append((p, ck))
    unique.sort(key=lambda x: int(x[1].get("bits_seen", 0)))

    results = {"phases": phases, "checkpoints": [], "matrix": []}
    for path, ck in unique:
        model = BinaryLM(
            hidden=48,
            bank_dim=16,
            n_banks=5,
            seed=ck.get("config", {}).get("seed", 1234),
        ).to(device)
        model.load_state_dict(ck["model"])
        row = {
            "checkpoint": path.name,
            "bits": int(ck.get("bits_seen", 0)),
            "phase": ck.get("phase_name", ""),
            "scores": {},
        }
        for phase in phases:
            p = args.corpora_dir / f"{phase}_val.bin"
            if not p.exists():
                continue
            bits = load_bits(p)
            row["scores"][phase] = score_bits(
                model,
                bits,
                batch_lanes=2048,
                window=512,
                device=device,
                max_bits=args.max_bits,
            )
        try:
            row["text"] = evaluate_text(model, val_text, device=device, n_contexts=96)
        except Exception as e:
            row["text_error"] = f"{type(e).__name__}: {e}"
        results["checkpoints"].append(row["checkpoint"])
        results["matrix"].append(row)
        print(json.dumps(row, default=str), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
