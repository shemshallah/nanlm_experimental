#!/usr/bin/env python3
"""Zero-impact depth expansion of the dense long-context branch.

Clones existing DenseLongBlocks into new layers appended at the end of the
branch, with all ReZero alpha gates zeroed.  Also extends the per-block
historical-retrieval injection gates with zeros so the expanded model exactly
reproduces the source checkpoint at initialization.  New layers add active
dense capacity in the single unified state_dict.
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

ZERO_ALPHAS = {"alpha_conv", "alpha_mem", "alpha_mlp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/ubuntu/data/ckpt/bitfirst_unified/sscf_bitfirst_unified.pt")
    ap.add_argument("--out", default="/home/ubuntu/data/ckpt/bitfirst_unified/sscf_branch_depth.pt")
    ap.add_argument("--extra-layers", type=int, default=4)
    ap.add_argument("--extra-long-ctx-layers", type=int, default=0,
                    help="also append zero-impact slow LongContextBlocks")
    ap.add_argument("--mirror-cycle", action="store_true",
                    help="cycle source layers instead of cloning the last block")
    a = ap.parse_args()

    payload = torch.load(a.src, map_location="cpu", weights_only=False)
    if payload.get("format") != "sscf-bitfirst-unified-v5":
        raise ValueError(f"unexpected format {payload.get('format')}")
    cfg = dict(payload["config"])
    if int(cfg.get("long_branch_dim", 0)) <= 0:
        raise RuntimeError("source checkpoint has no dense long branch")
    old_layers = int(cfg["long_branch_layers"])
    new_layers = old_layers + int(a.extra_layers)
    cfg["long_branch_layers"] = new_layers
    old_long = int(cfg.get("long_branch_long_ctx_layers", 0))
    new_long = old_long + int(a.extra_long_ctx_layers)
    cfg["long_branch_long_ctx_layers"] = new_long

    sig = inspect.signature(BitFirstUnifiedLM.__init__).parameters
    kwargs = {k: cfg[k] for k in sig if k != "self" and k in cfg}
    # tuple-typed config fields may have been serialized as lists
    for k in list(kwargs):
        if k.endswith("dilations") or k.endswith("windows") or k.endswith("offsets"):
            if isinstance(kwargs[k], list):
                kwargs[k] = tuple(int(x) for x in kwargs[k])
    model = BitFirstUnifiedLM(**kwargs)
    src_sd = dict(payload["weights"])
    tgt_sd = model.state_dict()
    new_sd = {}
    for k, t in tgt_sd.items():
        if k.startswith("long_branch.blocks."):
            parts = k.split(".")
            bi = int(parts[2])
            suffix = ".".join(parts[3:])
            if bi < old_layers:
                src_bi = bi
            elif a.mirror_cycle:
                src_bi = (bi - old_layers) % old_layers
            else:
                src_bi = old_layers - 1
            sk = f"long_branch.blocks.{src_bi}.{suffix}"
            if sk not in src_sd or tuple(src_sd[sk].shape) != tuple(t.shape):
                raise RuntimeError(f"cannot map {k} <- {sk}")
            v = src_sd[sk].clone()
            if bi >= old_layers and suffix in ZERO_ALPHAS:
                v.zero_()
            new_sd[k] = v
        elif k.startswith("long_branch.long_blocks."):
            parts = k.split(".")
            bi = int(parts[2])
            suffix = ".".join(parts[3:])
            if old_long <= 0:
                raise RuntimeError("extra long blocks requested but source has none to clone")
            if bi < old_long:
                src_bi = bi
            elif a.mirror_cycle:
                src_bi = (bi - old_long) % old_long
            else:
                src_bi = old_long - 1
            sk = f"long_branch.long_blocks.{src_bi}.{suffix}"
            if sk not in src_sd or tuple(src_sd[sk].shape) != tuple(t.shape):
                raise RuntimeError(f"cannot map {k} <- {sk}")
            v = src_sd[sk].clone()
            if bi >= old_long and suffix in ZERO_ALPHAS:
                v.zero_()
            new_sd[k] = v
        elif k == "long_branch.retr_gates":
            old = src_sd.get(k)
            if old is None:
                new_sd[k] = t.clone()
            else:
                old_n = int(old.shape[0])
                extra = int(t.shape[0]) - old_n
                if extra < 0:
                    raise RuntimeError("retr_gates shrank unexpectedly")
                v = torch.zeros_like(t)
                v[:old_n] = old
                # New injection gates remain exactly zero to preserve parity.
                v[old_n:] = 0.0
                new_sd[k] = v
        elif k in src_sd and tuple(src_sd[k].shape) == tuple(t.shape):
            new_sd[k] = src_sd[k].clone()
        else:
            new_sd[k] = t.clone()
    res = model.load_state_dict(new_sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(
            f"state dict mismatch missing={res.missing_keys} unexpected={res.unexpected_keys}")

    meta = dict(payload.get("meta") or {})
    meta["branch_depth_upgrade"] = {
        "source": a.src,
        "old_layers": old_layers,
        "new_layers": new_layers,
        "extra_layers": int(a.extra_layers),
        "old_long_ctx_layers": old_long,
        "new_long_ctx_layers": new_long,
        "extra_long_ctx_layers": int(a.extra_long_ctx_layers),
        "mirror_cycle": bool(a.mirror_cycle),
        "identity_init": True,
    }
    params = param_count(model)
    meta["params"] = params
    meta["param_breakdown"] = param_breakdown(model)
    meta["model_config"] = dict(model.config)
    meta["eval_units"] = "bits_per_byte"
    save_unified_checkpoint(a.out, model, meta)
    print("BRANCH_DEPTH_UPGRADE", json.dumps({
        "out": a.out, "old_layers": old_layers, "new_layers": new_layers,
        "old_long_ctx_layers": old_long, "new_long_ctx_layers": new_long,
        "params": params, "breakdown": param_breakdown(model),
    }), flush=True)


if __name__ == "__main__":
    main()
