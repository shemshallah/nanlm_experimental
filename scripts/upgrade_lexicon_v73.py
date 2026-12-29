#!/usr/bin/env python3
"""Zero-impact add a very large compact concept lexicon to v73.

The new ActiveConceptLexicon starts with read_gate=0 and no stored concepts,
so the v73 output is exactly reproduced (identity upgrade) before concepts are
written/trained.  The member-key table is initialized from the existing fast
memory query projection prefix so stored member keys share the v73 projection
geometry; it is frozen once definitions are written.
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
    ap.add_argument("--concepts", type=int, default=262144)
    ap.add_argument("--members", type=int, default=24)
    ap.add_argument("--key-dim", type=int, default=48)
    ap.add_argument("--top-concepts", type=int, default=32)
    ap.add_argument("--top-members", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=64)
    a = ap.parse_args()
    payload = torch.load(a.src, map_location="cpu", weights_only=False)
    cfg = dict(payload["config"])
    cfg.update({
        "definition_lexicon_concepts": int(a.concepts),
        "definition_lexicon_members": int(a.members),
        "definition_lexicon_key_dim": int(a.key_dim),
        "definition_lexicon_top_concepts": int(a.top_concepts),
        "definition_lexicon_top_members": int(a.top_members),
        "definition_lexicon_chunk": int(a.chunk),
    })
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
            if k.startswith("definition_lexicon."):
                if k == "definition_lexicon.query_proj.weight":
                    qk = "definition_memory2.query_proj.weight"
                    if qk in src_sd and src_sd[qk].ndim == 2:
                        old = src_sd[qk].float()
                        kd = int(v.shape[0])
                        rows = min(kd, int(old.shape[0]))
                        v.zero_()
                        v[:rows] = old[:rows].to(v.dtype)
                elif k.endswith(("read_gate", "trust_proj.weight", "trust_proj.bias",
                                 "sim_scale", "sim_bias", "concept_unknown_logit",
                                 "concept_unknown_proj.weight", "concept_unknown_proj.bias",
                                 "concept_keys", "member_keys", "concept_used",
                                 "member_valid")):
                    v.zero_()
                elif k.endswith("member_targets"):
                    v.fill_(-1.0)
                elif k.endswith("log_temp") or k.endswith("member_log_temp"):
                    v.fill_(2.07944154168)
                elif k.endswith("collapse_threshold"):
                    v.fill_(0.5)
            new_sd[k] = v
            new_keys.append(k)
    res = model.load_state_dict(new_sd, strict=False)
    if res.unexpected_keys or res.missing_keys:
        raise RuntimeError(f"state mismatch {res.missing_keys} {res.unexpected_keys}")
    meta = dict(payload.get("meta") or {})
    meta["definition_lexicon_upgrade"] = {
        "source": str(a.src),
        "concepts": int(a.concepts),
        "members": int(a.members),
        "key_dim": int(a.key_dim),
        "top_concepts": int(a.top_concepts),
        "top_members": int(a.top_members),
        "chunk": int(a.chunk),
        "new_keys": new_keys,
        "identity_init": True,
        "zero_impact": True,
        "query_proj_init": "first rows of definition_memory2.query_proj.weight",
    }
    params = param_count(model)
    if params >= 500_000_000:
        raise RuntimeError(f"parameter budget exceeded: {params}")
    meta["params"] = params
    meta["param_breakdown"] = param_breakdown(model)
    meta["model_config"] = dict(model.config)
    save_unified_checkpoint(a.out, model, meta)
    print("LEXICON_UPGRADE", json.dumps({
        "out": a.out, "params": params, "breakdown": param_breakdown(model),
        "new_keys": len(new_keys),
    }), flush=True)


if __name__ == "__main__":
    main()
