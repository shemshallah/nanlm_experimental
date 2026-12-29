#!/usr/bin/env python3
"""Prepare a Stage-B deep-fusion init from a full-corpus dense-LM checkpoint.

Keeps all trained dense weights and unlocks the zero-initialized deep-fusion
adapters: sets branch res_gate to 0 so the starting full model exactly matches
the pruned-hash base score while the fusion long_proj and retrieval-injection
adapters begin training jointly with the dense branch.
"""
from __future__ import annotations

import argparse
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    w = dict(p["weights"])
    if "long_branch.res_gate" not in w:
        raise RuntimeError("checkpoint has no long_branch.res_gate")
    w["long_branch.res_gate"] = torch.zeros(1, dtype=w["long_branch.res_gate"].dtype)
    if "fusion.long_proj.weight" in w:
        w["fusion.long_proj.weight"] = torch.zeros_like(w["fusion.long_proj.weight"])
    if "long_branch.retr_proj.weight" in w:
        w["long_branch.retr_proj.weight"] = torch.zeros_like(
            w["long_branch.retr_proj.weight"])
    if "long_branch.retr_bit_proj.weight" in w:
        w["long_branch.retr_bit_proj.weight"] = torch.zeros_like(
            w["long_branch.retr_bit_proj.weight"])
    if "long_branch.retr_gates" in w:
        w["long_branch.retr_gates"] = torch.ones_like(w["long_branch.retr_gates"])
    p["weights"] = w
    meta = dict(p.get("meta") or {})
    meta["deep_fusion_stage"] = {
        "init_from": str(a.checkpoint),
        "branch_res_gate_reset": 0.0,
        "fusion_long_proj_zero_init": True,
        "retrieval_inject_zero_init": True,
    }
    p["meta"] = meta
    torch.save(p, a.out)
    print("DEEP_FUSION_INIT_SAVED", a.out, flush=True)


if __name__ == "__main__":
    main()
