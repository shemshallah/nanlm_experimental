#!/usr/bin/env python3
"""Upgrade v42 checkpoint with deep symbiotic integration modules.

Adds (zero-impact at init):
  * optional slow-decay LongContextBlock(s) inside the dense branch
  * per-layer retrieval feature injection into the dense branch
  * dense branch hidden -> fusion long_proj conditioning
Optionally flips the sign of branch out_alpha/res_gate together (preserving
exact full-model output) so standalone branch logits become positive-aware
language-model logits for full-corpus pretraining.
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
    ap.add_argument("--long-ctx-layers", type=int, default=1)
    ap.add_argument("--long-ctx-mlp-hidden", type=int, default=384)
    ap.add_argument("--long-ctx-decay-bias", type=float, default=-6.5)
    ap.add_argument("--retrieval-inject", action="store_true")
    ap.add_argument("--fuse-hidden", action="store_true")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--prune-hash", action="store_true")
    ap.add_argument("--flip-branch-sign", action="store_true")
    a = ap.parse_args()

    payload = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unexpected checkpoint format {payload.get('format')!r}")
    cfg = copy.deepcopy(payload["config"])
    cfg.pop("architecture", None)
    if a.prune_hash:
        for ck in ("core_config", "notokenlm_config", "bytelm_config"):
            cfg[ck]["hash_buckets"] = 0
    cfg["long_branch_long_ctx_layers"] = int(a.long_ctx_layers)
    cfg["long_branch_long_ctx_mlp_hidden"] = int(a.long_ctx_mlp_hidden)
    cfg["long_branch_long_ctx_decay_bias"] = float(a.long_ctx_decay_bias)
    cfg["long_branch_retrieval_inject"] = bool(a.retrieval_inject)
    cfg["long_branch_fuse_hidden"] = bool(a.fuse_hidden)
    cfg["long_branch_dropout"] = float(a.dropout)
    model = BitFirstUnifiedLM(**cfg)
    weights = dict(payload["weights"])
    if a.prune_hash:
        for prefix in ("bit_core", "notokenlm", "bytelm"):
            for k in list(weights.keys()):
                if (k.startswith(prefix + ".hash_mem.")
                        or k in (prefix + ".hash_proj.weight",
                                 prefix + ".alpha_hash")):
                    weights.pop(k)
    missing, unexpected = model.load_state_dict(weights, strict=False)
    allowed_missing_prefixes = (
        "long_branch.long_blocks.",
        "long_branch.retr_norm.",
        "long_branch.retr_proj.",
        "long_branch.retr_bit_proj.",
        "long_branch.retr_gates",
        "fusion.long_proj.",
    )
    bad_missing = [k for k in missing
                   if not k.startswith(allowed_missing_prefixes)]
    if unexpected or bad_missing:
        raise RuntimeError(
            f"unexpected={unexpected} bad_missing={bad_missing}")
    with torch.no_grad():
        if a.flip_branch_sign:
            model.long_branch.out_alpha.mul_(-1.0)
            if model.long_branch.res_gate is not None:
                model.long_branch.res_gate.mul_(-1.0)
        model.fusion.long_proj.weight.zero_()
        if model.long_branch.retr_proj is not None:
            model.long_branch.retr_proj.weight.zero_()
            model.long_branch.retr_gates.fill_(1.0)
        if model.long_branch.retr_bit_proj is not None:
            model.long_branch.retr_bit_proj.weight.zero_()
        for blk in model.long_branch.long_blocks:
            blk.alpha_mem.zero_()
            blk.alpha_mlp.zero_()
    breakdown = param_breakdown(model)
    if int(breakdown["total"]) > 300_000_000:
        raise RuntimeError(f"parameter budget exceeded: {breakdown['total']}")
    meta = dict(payload.get("meta") or {})
    meta["deep_symbiotic_upgrade"] = {
        "from_checkpoint": str(a.checkpoint),
        "long_ctx_layers": int(a.long_ctx_layers),
        "long_ctx_mlp_hidden": int(a.long_ctx_mlp_hidden),
        "long_ctx_decay_bias": float(a.long_ctx_decay_bias),
        "retrieval_inject": bool(a.retrieval_inject),
        "fuse_hidden": bool(a.fuse_hidden),
        "dropout": float(a.dropout),
        "prune_hash": bool(a.prune_hash),
        "flip_branch_sign": bool(a.flip_branch_sign),
        "params": int(breakdown["total"]),
        "param_breakdown": breakdown,
    }
    save_unified_checkpoint(a.out, model, meta)
    print("DEEP_SYMBIOTIC_INIT", {
        "out": str(a.out),
        "params": int(breakdown["total"]),
        "param_breakdown": breakdown,
        "missing_new": list(missing),
        "out_alpha": float(model.long_branch.out_alpha),
        "res_gate": float(model.long_branch.res_gate),
    }, flush=True)


if __name__ == "__main__":
    main()
