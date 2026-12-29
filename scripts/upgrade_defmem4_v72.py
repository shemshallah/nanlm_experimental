#!/usr/bin/env python3
"""Zero-impact fast-bank capacity expansion for v72 concept super-slots.

Extends definition_memory2 slots and concept_capacity while copying every v72
tensor exactly into the prefix slice.  New slots/concepts remain unused, so the
upgraded checkpoint reproduces v72 outputs bit-for-bit until new writes occur.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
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


def _copy_or_expand(k: str, src_sd: dict, tens: torch.Tensor, old_slots: int,
                    old_concepts: int) -> tuple[torch.Tensor, bool]:
    """Return (tensor, expanded)."""
    if k in src_sd and tuple(src_sd[k].shape) == tuple(tens.shape):
        return src_sd[k].clone(), False
    old = src_sd.get(k)
    if old is None:
        v = tens.clone()
        if k.startswith("definition_memory2.concept_") or k.startswith("definition_memory2.slot_concept"):
            if k.endswith("concept_used"):
                v.zero_()
            elif k.endswith("slot_concept"):
                v.fill_(-1.0)
            elif k.endswith("concept_log_temp"):
                v.fill_(math.log(8.0))
            else:
                v.zero_()
        elif k.endswith("slot_concept"):
            v.fill_(-1.0)
        return v, True
    if k in ("definition_memory2.keys", "definition_memory2.values",
             "definition_memory2.slot_used", "definition_memory2.slot_writes",
             "definition_memory2.slot_protected", "definition_memory2.slot_concept"):
        v = torch.zeros_like(tens)
        if k.endswith("slot_concept"):
            v.fill_(-1.0)
        v[:old_slots] = old.to(v.dtype)
        return v, True
    if k in ("definition_memory2.concept_keys", "definition_memory2.concept_used"):
        v = torch.zeros_like(tens)
        v[:old_concepts] = old.to(v.dtype)
        return v, True
    raise RuntimeError(f"unexpected shape change for {k}: {tuple(old.shape)} -> {tuple(tens.shape)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slots", type=int, default=65536)
    ap.add_argument("--concept-capacity", type=int, default=1024)
    a = ap.parse_args()
    payload = torch.load(a.src, map_location="cpu", weights_only=False)
    cfg = dict(payload["config"])
    old_slots = int(cfg.get("definition_memory2_slots", 0))
    old_concepts = int(cfg.get("definition_memory2_concept_capacity", 0))
    if a.slots < old_slots or a.concept_capacity < old_concepts:
        raise ValueError("capacity expansion requires new >= old")
    cfg["definition_memory2_slots"] = int(a.slots)
    cfg["definition_memory2_concept_capacity"] = int(a.concept_capacity)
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
    expanded = []
    new_keys = []
    for k, tens in tgt_sd.items():
        if k in src_sd and tuple(src_sd[k].shape) == tuple(tens.shape):
            new_sd[k] = src_sd[k].clone()
        else:
            v, is_exp = _copy_or_expand(k, src_sd, tens, old_slots, old_concepts)
            new_sd[k] = v
            if is_exp:
                expanded.append(k)
            else:
                new_keys.append(k)
    res = model.load_state_dict(new_sd, strict=False)
    if res.unexpected_keys or res.missing_keys:
        raise RuntimeError(f"state mismatch {res.missing_keys} {res.unexpected_keys}")
    meta = dict(payload.get("meta") or {})
    meta["defmem4_upgrade"] = {
        "source": str(a.src),
        "old_slots": old_slots,
        "new_slots": int(a.slots),
        "old_concept_capacity": old_concepts,
        "new_concept_capacity": int(a.concept_capacity),
        "expanded_keys": expanded,
        "new_keys": new_keys,
        "identity_init": True,
        "zero_impact": True,
    }
    params = param_count(model)
    meta["params"] = params
    meta["param_breakdown"] = param_breakdown(model)
    meta["model_config"] = dict(model.config)
    save_unified_checkpoint(a.out, model, meta)
    print("DEFMEM4_UPGRADE", json.dumps({
        "out": a.out, "params": params, "breakdown": param_breakdown(model),
        "expanded": expanded, "new_keys": len(new_keys),
    }), flush=True)


if __name__ == "__main__":
    main()
