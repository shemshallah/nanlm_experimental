#!/usr/bin/env python3
"""Expand a trained v53 checkpoint from 40 to 56 retrieval channels.

Old 40 channels keep their exact positions/weights; 16 new rich causal
retrieval experts are appended with zero-initialized fusion/branch/deep-head
readout weights so training starts from the previous representation while
new experts contribute immediately after their first updates.
"""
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
    ap.add_argument("--new-channels", type=int, default=16)
    a = ap.parse_args()
    payload = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unexpected format {payload.get('format')!r}")
    cfg = copy.deepcopy(payload["config"])
    cfg.pop("architecture", None)
    Rold = int(cfg.get("n_retrieval_channels", 40))
    Rnew = Rold + int(a.new_channels)
    cfg["n_retrieval_channels"] = Rnew
    rmask = list(cfg.get("retrieval_channel_mask") or [1.0] * Rold)
    if len(rmask) < Rold:
        rmask += [1.0] * (Rold - len(rmask))
    rmask = rmask[:Rold] + [1.0] * (Rnew - Rold)
    cfg["retrieval_channel_mask"] = rmask
    model = BitFirstUnifiedLM(**cfg)
    target = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    oldw = payload["weights"]
    neww = {}
    dR = Rnew - Rold
    hfusion = int(cfg.get("fusion_hid", 128))
    for k, tgt in target.items():
        if k not in oldw:
            raise RuntimeError(f"missing old weight {k}")
        w = oldw[k].float()
        if tuple(w.shape) == tuple(tgt):
            neww[k] = w
            continue
        if k == "fusion.scalar_proj.weight":
            nw = torch.zeros(tgt, dtype=torch.float32)
            keep = 2 + Rold
            nw[:, :keep] = w[:, :keep]
            neww[k] = nw
        elif k == "fusion.retr_linear":
            nw = torch.zeros(tgt, dtype=torch.float32)
            nw[:, :Rold] = w[:, :Rold]
            neww[k] = nw
        elif k == "fusion.bayes_weights":
            nw = torch.full(tgt, -20.0, dtype=torch.float32)
            nw[:, :2 + Rold] = w[:, :2 + Rold]
            neww[k] = nw
        elif (".temp_attn." in k or ".temp_wide_attn." in k
              or ".temp_ultra_attn." in k):
            nw = torch.zeros(tgt, dtype=torch.float32)
            if k.endswith(".weight"):
                nw[:1 + Rold, :] = w[:1 + Rold, :]
            else:
                nw[:1 + Rold] = w[:1 + Rold]
            neww[k] = nw
        elif k == "fusion.temp_in_proj.weight":
            nw = torch.zeros(tgt, dtype=torch.float32)
            nw[:, :Rold] = w[:, :Rold]
            nw[:, Rnew:Rnew + 14] = w[:, Rold:Rold + 14]
            neww[k] = nw
        elif k in ("fusion.temp_wide_in_proj.weight",
                   "fusion.temp_ultra_in_proj.weight"):
            nw = torch.zeros(tgt, dtype=torch.float32)
            nw[:, :Rold] = w[:, :Rold]
            nw[:, Rnew:Rnew + Rold] = w[:, Rold:2 * Rold]
            nw[:, 2 * Rnew:2 * Rnew + 14] = w[:, 2 * Rold:2 * Rold + 14]
            neww[k] = nw
        elif k == "long_branch.retr_proj.weight":
            nw = torch.zeros(tgt, dtype=torch.float32)
            nw[:, :Rold * 8] = w[:, :Rold * 8]
            neww[k] = nw
        elif k == "long_branch.retr_bit_proj.weight":
            nw = torch.zeros(tgt, dtype=torch.float32)
            nw[:, :Rold] = w[:, :Rold]
            neww[k] = nw
        elif k == "long_branch.retr_norm.weight":
            nw = torch.zeros(tgt, dtype=torch.float32)
            nw[:Rold * 8] = w[:Rold * 8] * float(
                (float(Rold) / float(Rnew)) ** 0.5)
            neww[k] = nw
        elif k == "long_branch.retr_norm.bias":
            nw = torch.zeros(tgt, dtype=torch.float32)
            nw[:Rold * 8] = w[:Rold * 8]
            neww[k] = nw
        elif k == "fusion.deep_net.0.weight":
            # LayerNorm weight: layout [z(h), retr(R), rest]
            nw = torch.cat([
                w[:hfusion],
                torch.ones(dR, dtype=torch.float32),
                w[hfusion:],
            ], dim=0)
            neww[k] = nw
        elif k == "fusion.deep_net.0.bias":
            nw = torch.cat([
                w[:hfusion],
                torch.zeros(dR, dtype=torch.float32),
                w[hfusion:],
            ], dim=0)
            neww[k] = nw
        elif k == "fusion.deep_net.1.weight":
            # Linear weight [dh, din]: layout [z(h), retr(R), rest]
            nw = torch.cat([
                w[:, :hfusion],
                torch.zeros((w.shape[0], dR), dtype=torch.float32),
                w[:, hfusion:],
            ], dim=1)
            neww[k] = nw
        else:
            raise RuntimeError(f"unhandled shape change {k}: {tuple(w.shape)} -> {tuple(tgt)}")
    missing, unexpected = model.load_state_dict(neww, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"load mismatch missing={missing} unexpected={unexpected}")
    breakdown = param_breakdown(model)
    if int(breakdown["total"]) > 300_000_000:
        raise RuntimeError(f"parameter budget exceeded: {breakdown['total']}")
    meta = dict(payload.get("meta") or {})
    meta["rich_retrieval_upgrade"] = {
        "from_checkpoint": str(a.checkpoint),
        "n_retrieval_channels_old": Rold,
        "n_retrieval_channels_new": Rnew,
        "new_channels": int(dR),
        "params": int(breakdown["total"]),
        "param_breakdown": breakdown,
    }
    save_unified_checkpoint(a.out, model, meta)
    print("RICH_RETRIEVAL_MODEL_INIT", {
        "out": str(a.out),
        "Rold": Rold, "Rnew": Rnew,
        "params": int(breakdown["total"]),
        "param_breakdown": breakdown,
    }, flush=True)


if __name__ == "__main__":
    main()
