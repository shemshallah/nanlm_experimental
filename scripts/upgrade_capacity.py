#!/usr/bin/env python3
"""Warm-start active-capacity expansion of the unified checkpoint.

Adds identity-initialized cloned BitFieldBlocks to BitFirstCore and optionally
cloned local blocks to NoTokenLM/ByTeLM.  New blocks have all ReZero/alpha gates
zeroed, so the expanded model reproduces the source checkpoint exactly at
initialization, while adding dense active memory/compute capacity in the one
unified state_dict (no separate modules/checkpoints).
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from binarylm.bitfirst_unified import (
    BitFirstUnifiedLM,
    param_breakdown,
    param_count,
    save_unified_checkpoint,
)

ZERO_SUFFIXES = {
    "alpha_conv", "alpha_mem", "alpha_mlp", "alpha_delta", "alpha_hash",
    "ortho_mix.alpha", "moe.alpha",
}


def expand_block_prefix(new_sd, src_sd, tgt_sd, prefix: str, old_layers: int,
                        new_layers: int, block_index_pos: int):
    for k, t in tgt_sd.items():
        if not k.startswith(prefix + "."):
            continue
        parts = k.split(".")
        bi = int(parts[block_index_pos])
        suffix = ".".join(parts[block_index_pos + 1:])
        src_bi = bi if bi < old_layers else (bi - old_layers) % old_layers
        sk = f"{prefix}.{src_bi}.{suffix}"
        if sk not in src_sd or tuple(src_sd[sk].shape) != tuple(t.shape):
            raise RuntimeError(f"cannot map expanded block key {k} <- {sk}")
        v = src_sd[sk].clone()
        if bi >= old_layers and suffix in ZERO_SUFFIXES:
            v.zero_()
        new_sd[k] = v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/ubuntu/data/ckpt/bitfirst_unified/sscf_bitfirst_unified.pt")
    ap.add_argument("--out", default="/home/ubuntu/data/ckpt/bitfirst_unified/sscf_capacity_init.pt")
    ap.add_argument("--extra-core-blocks", type=int, default=0)
    ap.add_argument("--extra-nt-blocks", type=int, default=0)
    ap.add_argument("--extra-bt-blocks", type=int, default=0)
    ap.add_argument("--enable-frontier", action="store_true")
    a = ap.parse_args()

    payload = torch.load(a.src, map_location="cpu", weights_only=False)
    if payload.get("format") != "sscf-bitfirst-unified-v5":
        raise ValueError(f"unexpected format {payload.get('format')}")
    cfg = dict(payload["config"])
    core_cfg = dict(cfg["core_config"])
    nt_cfg = dict(cfg["notokenlm_config"])
    bt_cfg = dict(cfg["bytelm_config"])
    old_core = int(core_cfg["n_layers"]); new_core = old_core + int(a.extra_core_blocks)
    old_nt = int(nt_cfg["n_layers"]); new_nt = old_nt + int(a.extra_nt_blocks)
    old_bt = int(bt_cfg["n_layers"]); new_bt = old_bt + int(a.extra_bt_blocks)
    core_cfg["n_layers"] = new_core
    nt_cfg["n_layers"] = new_nt
    bt_cfg["n_layers"] = new_bt
    if a.enable_frontier:
        core_cfg["use_frontier"] = True
        nt_cfg["use_frontier"] = True
        bt_cfg["use_frontier"] = True
    cfg["core_config"] = core_cfg
    cfg["notokenlm_config"] = nt_cfg
    cfg["bytelm_config"] = bt_cfg
    # v29+ has no fusion hash table; enforce pruned dead params.
    cfg["include_hash_memory"] = False

    sig = inspect.signature(BitFirstUnifiedLM.__init__).parameters
    kwargs = {k: cfg[k] for k in sig if k != "self" and k in cfg}
    model = BitFirstUnifiedLM(**kwargs)
    src_sd = dict(payload["weights"])
    tgt_sd = model.state_dict()
    new_sd = {}
    expand_block_prefix(new_sd, src_sd, tgt_sd, "bit_core.blocks",
                        old_core, new_core, 2)
    expand_block_prefix(new_sd, src_sd, tgt_sd, "notokenlm.local_blocks",
                        old_nt, new_nt, 2)
    expand_block_prefix(new_sd, src_sd, tgt_sd, "bytelm.local_blocks",
                        old_bt, new_bt, 2)
    for k, t in tgt_sd.items():
        if k in new_sd:
            continue
        if k in src_sd and tuple(src_sd[k].shape) == tuple(t.shape):
            new_sd[k] = src_sd[k].clone()
        else:
            new_sd[k] = t.clone()
    res = model.load_state_dict(new_sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f"state dict mismatch missing={res.missing_keys} unexpected={res.unexpected_keys}")

    meta = dict(payload.get("meta") or {})
    meta["capacity_expansion"] = {
        "source": a.src,
        "core_layers": [old_core, new_core],
        "nt_layers": [old_nt, new_nt],
        "bt_layers": [old_bt, new_bt],
        "frontier_enabled": bool(a.enable_frontier),
        "extra_blocks_identity_init": True,
        "fusion_hash_memory_omitted": True,
    }
    params = param_count(model)
    meta["params"] = params
    meta["param_breakdown"] = param_breakdown(model)
    meta["model_config"] = dict(model.config)
    meta["eval_units"] = "bits_per_byte"
    save_unified_checkpoint(a.out, model, meta)
    print("CAPACITY_UPGRADE", json.dumps({
        "out": a.out, "params": params, "breakdown": param_breakdown(model),
        "core_layers": new_core, "nt_layers": new_nt, "bt_layers": new_bt,
        "frontier_enabled": bool(a.enable_frontier),
    }), flush=True)


if __name__ == "__main__":
    main()
