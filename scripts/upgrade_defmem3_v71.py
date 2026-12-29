#!/usr/bin/env python3
"""Zero-impact concept-super-slot upgrade of v71 fast memory bank.

Adds concept_capacity=512 to definition_memory2, reconstructs concept groups
for the 64 stored WordNet definition lines from v71 metadata, pools member
keys into concept_keys, and zero-inits the concept read gate.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concept-capacity", type=int, default=512)
    a = ap.parse_args()
    payload = torch.load(a.src, map_location="cpu", weights_only=False)
    cfg = dict(payload["config"])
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
    new_keys = []
    for k, tens in tgt_sd.items():
        if k in src_sd and tuple(src_sd[k].shape) == tuple(tens.shape):
            new_sd[k] = src_sd[k].clone()
        else:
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
            new_sd[k] = v
            new_keys.append(k)
    # Reconstruct fast-bank stored line concept groups from metadata.
    meta = dict(payload.get("meta") or {})
    fast_lines = []
    for rep in (meta.get("defmem_active_writes") or []):
        try:
            mode = rep["modes"]["store_lines"]
            if mode.get("memory_attr", "definition_memory") == "definition_memory2":
                fast_lines.extend(mode.get("lines", []))
        except Exception:
            pass
    slots = int(cfg.get("definition_memory2_slots", 0))
    err_entries = 1536
    if fast_lines and slots > 0:
        keys = src_sd["definition_memory2.keys"].float()
        slot_concept = new_sd["definition_memory2.slot_concept"]
        c_used = new_sd["definition_memory2.concept_used"]
        c_keys = new_sd["definition_memory2.concept_keys"]
        ptr = err_entries
        cap = int(a.concept_capacity)
        for ci, ln in enumerate(fast_lines[:cap]):
            n = int(ln["len"]) - 1
            if ptr + n > slots:
                break
            idx = torch.arange(ptr, ptr + n, dtype=torch.long)
            slot_concept[idx] = float(ci)
            c_used[ci] = 1.0
            kmean = keys[idx].mean(dim=0).float()
            c_keys[ci] = torch.nn.functional.normalize(kmean, dim=-1, eps=1e-6)
            ptr += n
        print("CONCEPTS_RECONSTRUCTED", len(fast_lines), "ptr", ptr,
              "used", int(c_used.sum().item()), flush=True)
    res = model.load_state_dict(new_sd, strict=False)
    if res.unexpected_keys or res.missing_keys:
        raise RuntimeError(f"state mismatch {res.missing_keys} {res.unexpected_keys}")
    meta["defmem3_upgrade"] = {
        "source": str(a.src),
        "concept_capacity": int(a.concept_capacity),
        "reconstructed_lines": len(fast_lines),
        "new_keys": new_keys,
        "identity_init": True,
    }
    params = param_count(model)
    meta["params"] = params
    meta["param_breakdown"] = param_breakdown(model)
    meta["model_config"] = dict(model.config)
    save_unified_checkpoint(a.out, model, meta)
    print("DEFMEM3_UPGRADE", json.dumps({
        "out": a.out, "params": params, "breakdown": param_breakdown(model),
        "new_keys": len(new_keys),
    }), flush=True)


if __name__ == "__main__":
    main()
