#!/usr/bin/env python3
"""Zero-impact upgrade: add a dense MultiScaleDilatedResidual adapter to bit_core."""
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
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--dilations", default="1,2,4,8,16,32,64")
    ap.add_argument("--seed", type=int, default=20270202)
    a = ap.parse_args()
    payload = torch.load(a.src, map_location="cpu", weights_only=False)
    cfg = dict(payload["config"])
    cc = dict(cfg.get("core_config") or {})
    cc["dense_adapter_hidden"] = int(a.hidden)
    cc["dense_adapter_dilations"] = [int(x) for x in str(a.dilations).split(",") if x.strip()]
    cfg["core_config"] = cc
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
    new_keys = []
    for k, tens in tgt_sd.items():
        if k in src_sd and tuple(src_sd[k].shape) == tuple(tens.shape):
            new_sd[k] = src_sd[k].clone()
        else:
            v = tens.clone()
            if k.startswith("bit_core.dense_adapter.") and (
                    k.endswith("out_proj.weight") or k.endswith("mlp_out.weight")):
                v.zero_()
            new_sd[k] = v
            new_keys.append(k)
    res = model.load_state_dict(new_sd, strict=False)
    if res.unexpected_keys or res.missing_keys:
        raise RuntimeError(f"state mismatch {res.missing_keys} {res.unexpected_keys}")
    meta = dict(payload.get("meta") or {})
    meta["dense_adapter_upgrade"] = {
        "source": str(a.src), "hidden": int(a.hidden),
        "dilations": cc["dense_adapter_dilations"],
        "new_keys": new_keys, "identity_init": True,
    }
    params = param_count(model)
    meta["params"] = params
    meta["param_breakdown"] = param_breakdown(model)
    meta["model_config"] = dict(model.config)
    save_unified_checkpoint(a.out, model, meta)
    print("DENSE_ADAPTER_UPGRADE", json.dumps({
        "out": a.out, "params": params, "breakdown": param_breakdown(model),
        "new_keys": len(new_keys),
    }), flush=True)


if __name__ == "__main__":
    main()
