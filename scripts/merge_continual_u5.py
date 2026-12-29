#!/usr/bin/env python3
"""Merge continual core-dilation adapter deltas into a base SSCF checkpoint.

Each adapter checkpoint must be a resume of the base model where only the
selected prefix (default ``bit_core.core_dilation.``) was trained.  The merge
forms ``base + sum_i coeff_i * (source_i - base)`` on that prefix only and
verifies every other weight is bit-identical to the base.  One final weight
set, config, and metadata are saved in the standard unified checkpoint format.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import torch


def parse_delta_arg(text: str):
    if ":" not in text:
        raise argparse.ArgumentTypeError("--delta must be PATH:COEFF")
    path, coeff = text.rsplit(":", 1)
    return str(path), float(coeff)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base unified checkpoint")
    ap.add_argument("--delta", action="append", type=parse_delta_arg,
                    required=True, help="adapter checkpoint:merge_coefficient")
    ap.add_argument("--prefix", default="bit_core.core_dilation.",
                    help="weight name prefix allowed to differ and merge")
    ap.add_argument("--out", required=True)
    ap.add_argument("--description", default="")
    a = ap.parse_args()

    base = torch.load(a.base, map_location="cpu", weights_only=False)
    weights = dict(base["weights"])
    sources = []
    for path, coeff in a.delta:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        w = ck["weights"]
        if set(w.keys()) != set(weights.keys()):
            raise RuntimeError(f"state_dict keys differ for {path}")
        sources.append((path, float(coeff), w))
    prefix = str(a.prefix)
    changed = 0
    other_diffs = []
    for k, base_t in list(weights.items()):
        src_t = [w[k] for _, _, w in sources]
        if k.startswith(prefix):
            out = base_t.to(torch.float32).clone()
            for _, coeff, w in sources:
                out.add_(w[k].to(torch.float32) - base_t.to(torch.float32),
                         alpha=coeff)
            weights[k] = out.to(base_t.dtype)
            changed += 1
        else:
            for path, _, w in sources:
                if not torch.equal(w[k], base_t):
                    other_diffs.append((path, k))
    if other_diffs:
        raise RuntimeError(
            f"non-merged weights differ from base: {other_diffs[:5]} "
            f"(total {len(other_diffs)})")
    bad = [k for k, v in weights.items()
           if v.is_floating_point() and not torch.isfinite(v).all()]
    if bad:
        raise RuntimeError(f"non-finite merged weights: {bad[:5]}")

    meta = copy.deepcopy(base.get("meta") or {})
    meta["merge"] = {
        "method": "weight-space delta merge of continual adapters into base",
        "base": str(a.base),
        "prefix": prefix,
        "changed_tensors": int(changed),
        "other_weights_bit_identical": True,
        "sources": [{"path": str(p), "coefficient": float(c)}
                    for p, c, _ in sources],
        "description": str(a.description),
    }
    if a.description:
        meta["architecture_refinement"] = (
            str(meta.get("architecture_refinement", "")) + "; " + a.description)
    meta["params"] = int(sum(v.numel() for v in weights.values()))
    payload = {
        "format": base["format"],
        "config": base["config"],
        "weights": weights,
        "meta": meta,
    }
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    h = hashlib.sha256()
    with open(out_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    print("MERGED", json.dumps({
        "out": str(out_path),
        "size": os.path.getsize(out_path),
        "sha256": h.hexdigest(),
        "changed_tensors": int(changed),
        "params": meta["params"],
        "sources": meta["merge"]["sources"],
    }), flush=True)


if __name__ == "__main__":
    sys.exit(main())
