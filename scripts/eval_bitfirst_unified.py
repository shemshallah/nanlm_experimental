#!/usr/bin/env python3
"""Reload and evaluate the single-weight bit-first unified checkpoint.

Selection/scoring uses train_calib__0..3 only.  Strict causal conditional-bit
BPB is computed from raw bytes -> MSB-first bits through the unified path.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from binarylm.bitfirst_unified import (
    CHECKPOINT_FORMAT,
    evaluate_train_calib_bpb,
    load_unified_checkpoint,
    param_breakdown,
    param_count,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--wiki-train", default="/home/ubuntu/data/v3data/wiki.train.raw")
    ap.add_argument("--cal-offset", type=int, default=17_500_000)
    ap.add_argument("--segment-bytes", type=int, default=2048)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    device = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    model, meta = load_unified_checkpoint(a.checkpoint, device=device)
    model.eval()
    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
    calib = np.stack([
        np.asarray(raw[a.cal_offset + j * a.segment_bytes:
                       a.cal_offset + (j + 1) * a.segment_bytes], dtype=np.uint8).copy()
        for j in range(4)
    ])
    bpb, segs = evaluate_train_calib_bpb(model, calib, device=device)
    out = {
        "checkpoint": a.checkpoint,
        "format": CHECKPOINT_FORMAT,
        "train_calib_bpb": bpb,
        "train_calib_segments": segs,
        "params": param_count(model),
        "param_breakdown": param_breakdown(model),
        "meta": meta,
    }
    print("EVAL", json.dumps(out), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
