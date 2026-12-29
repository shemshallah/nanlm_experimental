#!/usr/bin/env python3
"""Zero-impact add SymbioticHierarchy (word -> sense -> definition -> metadata).

All legacy v74 tensors are copied exactly.  New hierarchy tensors start with
empty validity masks/pointers and zero residual gates, so outputs remain
bit-identical until hierarchy records are populated and read gates are trained.
Parameter count stays under the 500M budget.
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
    ap.add_argument("--words", type=int, default=32768)
    ap.add_argument("--senses", type=int, default=65536)
    ap.add_argument("--meta-fields", type=int, default=4)
    ap.add_argument("--word-dim", type=int, default=16)
    ap.add_argument("--sense-dim", type=int, default=48)
    ap.add_argument("--meta-dim", type=int, default=16)
    ap.add_argument("--max-senses-per-word", type=int, default=4)
    ap.add_argument("--max-chunks-per-sense", type=int, default=24)
    ap.add_argument("--top-words", type=int, default=8)
    ap.add_argument("--top-senses", type=int, default=4)
    ap.add_argument("--top-chunks", type=int, default=4)
    ap.add_argument("--top-members", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--loops", type=int, default=2)
    ap.add_argument("--lexicon-key-dim", type=int, default=48)
    ap.add_argument("--relation-types", type=int, default=32)
    ap.add_argument("--max-relation-edges", type=int, default=500000)
    a = ap.parse_args()
    payload = torch.load(a.src, map_location="cpu", weights_only=False)
    cfg = dict(payload["config"])
    cfg.update({
        "hierarchy_words": int(a.words),
        "hierarchy_senses": int(a.senses),
        "hierarchy_meta_fields": int(a.meta_fields),
        "hierarchy_word_dim": int(a.word_dim),
        "hierarchy_sense_dim": int(a.sense_dim),
        "hierarchy_meta_dim": int(a.meta_dim),
        "hierarchy_max_senses_per_word": int(a.max_senses_per_word),
        "hierarchy_max_chunks_per_sense": int(a.max_chunks_per_sense),
        "hierarchy_top_words": int(a.top_words),
        "hierarchy_top_senses": int(a.top_senses),
        "hierarchy_top_chunks": int(a.top_chunks),
        "hierarchy_top_members": int(a.top_members),
        "hierarchy_chunk": int(a.chunk),
        "hierarchy_loops": int(a.loops),
        "hierarchy_lexicon_key_dim": int(a.lexicon_key_dim),
        "hierarchy_relation_types": int(a.relation_types),
        "hierarchy_max_relation_edges": int(a.max_relation_edges),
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
            new_sd[k] = tens.clone()
            new_keys.append(k)
    res = model.load_state_dict(new_sd, strict=False)
    if res.unexpected_keys or res.missing_keys:
        raise RuntimeError(f"state mismatch {res.missing_keys} {res.unexpected_keys}")
    params = param_count(model)
    if params >= 500_000_000:
        raise RuntimeError(f"parameter budget exceeded: {params}")
    meta = dict(payload.get("meta") or {})
    meta["hierarchy_upgrade"] = {
        "source": str(a.src),
        "config": {k: cfg[k] for k in cfg if k.startswith("hierarchy_")},
        "new_keys": new_keys,
        "identity_init": True,
        "zero_impact": True,
    }
    meta["params"] = params
    meta["param_breakdown"] = param_breakdown(model)
    meta["model_config"] = dict(model.config)
    save_unified_checkpoint(a.out, model, meta)
    print("HIERARCHY_UPGRADE", json.dumps({
        "out": a.out, "params": params, "breakdown": param_breakdown(model),
        "new_keys": len(new_keys), "under_500m": params < 500_000_000,
    }), flush=True)


if __name__ == "__main__":
    main()
