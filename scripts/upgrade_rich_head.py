#!/usr/bin/env python3
"""Add a zero-impact frozen-base rich-expert residual head to an R56 checkpoint."""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from binarylm.bitfirst_unified import (
    CHECKPOINT_FORMAT,
    BitFirstUnifiedLM,
    param_breakdown,
    save_unified_checkpoint,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rich-hid", type=int, default=512)
    ap.add_argument("--rich-channels", type=int, default=16)
    a = ap.parse_args()
    payload = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unexpected format {payload.get('format')!r}")
    cfg = copy.deepcopy(payload["config"])
    cfg.pop("architecture", None)
    cfg["fusion_rich_head_hid"] = int(a.rich_hid)
    cfg["fusion_rich_channels"] = int(a.rich_channels)
    model = BitFirstUnifiedLM(**cfg)
    weights = dict(payload["weights"])
    missing, unexpected = model.load_state_dict(weights, strict=False)
    bad = [k for k in missing if not k.startswith("fusion.rich_")]
    if unexpected or bad:
        raise RuntimeError(f"unexpected={unexpected} bad_missing={bad}")
    with torch.no_grad():
        model.fusion.rich_out_w.zero_()
        model.fusion.rich_out_b.zero_()
        model.fusion.rich_alpha.fill_(1.0)
    breakdown = param_breakdown(model)
    if int(breakdown["total"]) > 300_000_000:
        raise RuntimeError(f"parameter budget exceeded: {breakdown['total']}")
    meta = dict(payload.get("meta") or {})
    meta["rich_head_upgrade"] = {
        "from_checkpoint": str(a.checkpoint),
        "rich_hid": int(a.rich_hid),
        "rich_channels": int(a.rich_channels),
        "rich_in_dim": int(model.fusion.rich_in_dim),
        "params": int(breakdown["total"]),
        "param_breakdown": breakdown,
    }
    save_unified_checkpoint(a.out, model, meta)
    print("RICH_HEAD_INIT", {
        "out": str(a.out),
        "params": int(breakdown["total"]),
        "rich_in_dim": int(model.fusion.rich_in_dim),
        "missing_new": list(missing),
    }, flush=True)


if __name__ == "__main__":
    main()
