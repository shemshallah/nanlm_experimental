#!/usr/bin/env python3
"""Zero-impact expansion of v70 ActiveDefinitionMemory to more slots.

Preserves the original v70 slot prefix and all original weights, zero-inits
the new superposition/unknown/protection parameters, and leaves new slots free
for active definition writes.
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binarylm.bitfirst_unified import (  # noqa: E402
    BitFirstUnifiedLM,
    param_breakdown,
    param_count,
    save_unified_checkpoint,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slots", type=int, default=16384)
    ap.add_argument("--key-dim", type=int, default=128)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--value-dim", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20270101)
    a = ap.parse_args()
    payload = torch.load(a.src, map_location="cpu", weights_only=False)
    cfg = dict(payload["config"])
    old_slots = int(cfg.get("definition_memory_slots", 0))
    cfg["definition_memory_slots"] = int(a.slots)
    cfg["definition_memory_key_dim"] = int(a.key_dim)
    cfg["definition_memory_topk"] = int(a.topk)
    cfg["definition_memory_value_dim"] = int(a.value_dim)
    cfg["definition_memory_chunk"] = int(a.chunk)
    torch.manual_seed(int(a.seed))
    sig = inspect.signature(BitFirstUnifiedLM.__init__).parameters
    kwargs = {k: cfg[k] for k in sig if k != "self" and k in cfg}
    for k in list(kwargs):
        v = kwargs[k]
        if isinstance(v, list) and ("dilations" in k or "windows" in k or "offsets" in k):
            kwargs[k] = tuple(int(x) for x in v)
        if isinstance(v, list) and k == "retrieval_channel_mask":
            kwargs[k] = tuple(float(x) for x in v)
    model = BitFirstUnifiedLM(**kwargs)
    src_sd = dict(payload["weights"])
    tgt_sd = model.state_dict()
    new_sd = {}
    copied = []
    expanded = []
    new_keys = []
    for k, tens in tgt_sd.items():
        if k in src_sd and tuple(src_sd[k].shape) == tuple(tens.shape):
            new_sd[k] = src_sd[k].clone()
            copied.append(k)
        elif (k in src_sd and k.startswith("definition_memory.")
              and src_sd[k].ndim >= 1 and tuple(src_sd[k].shape[1:]) == tuple(tens.shape[1:])
              and src_sd[k].shape[0] <= tens.shape[0]):
            v = tens.clone()
            n0 = int(src_sd[k].shape[0])
            v[:n0] = src_sd[k].to(v.dtype)
            new_sd[k] = v
            expanded.append((k, n0, int(tens.shape[0])))
        else:
            v = tens.clone()
            if k.endswith(("superpos_gates", "unknown_mix", "unknown_value",
                           "slot_protected")) or ".unknown_proj." in k:
                v.zero_()
            new_sd[k] = v
            new_keys.append(k)
    res = model.load_state_dict(new_sd, strict=False)
    if res.unexpected_keys or res.missing_keys:
        raise RuntimeError(f"state mismatch {res.missing_keys} {res.unexpected_keys}")
    meta = dict(payload.get("meta") or {})
    meta["defmem2_upgrade"] = {
        "source": str(a.src),
        "old_slots": old_slots,
        "new_slots": int(a.slots),
        "expanded": expanded,
        "new_keys": new_keys,
        "identity_init": True,
    }
    params = param_count(model)
    meta["params"] = params
    meta["param_breakdown"] = param_breakdown(model)
    meta["model_config"] = dict(model.config)
    save_unified_checkpoint(a.out, model, meta)
    print("DEFMEM2_UPGRADE", json.dumps({
        "out": a.out, "params": params, "breakdown": param_breakdown(model),
        "expanded": expanded, "new_keys": len(new_keys),
    }), flush=True)


if __name__ == "__main__":
    main()
