#!/usr/bin/env python3
"""Warm-start depth expansion of the promoted v8 unified checkpoint.

Copies existing core blocks and inserts additional identity-initialized
ReZero blocks (weights cloned from existing blocks, gates set to zero), and
omits the dead/bypassed fusion hash table parameters so total parameter count
stays within the ~300M whole-system budget.  At initialization extra blocks
are exact identities; train-calib score must match the source checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from binarylm.bitfirst_unified import (
    BitFirstUnifiedLM,
    evaluate_train_calib_bpb,
    param_breakdown,
    param_count,
    save_unified_checkpoint,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/home/ubuntu/data/ckpt/bitfirst_unified/sscf_bitfirst_unified.pt")
    ap.add_argument("--out", default="/home/ubuntu/data/ckpt/bitfirst_unified/sscf_v9_depth_init.pt")
    ap.add_argument("--extra-blocks", type=int, default=5)
    ap.add_argument("--new-block-decay-biases", default="",
                    help="optional comma-separated GLA decay bias values for new blocks (e.g. -6.5,-7.5)")
    ap.add_argument("--retrieval-calib-cache", default="/home/ubuntu/work/retr_calib_v6.npz")
    a = ap.parse_args()
    decay_biases = [float(x) for x in str(a.new_block_decay_biases).split(",") if x.strip()]

    payload = torch.load(a.src, map_location="cpu", weights_only=False)
    assert payload.get("format") == "sscf-bitfirst-unified-v5"
    cfg = dict(payload["config"])
    core_cfg = dict(cfg["core_config"])
    old_layers = int(core_cfg["n_layers"])
    new_layers = old_layers + int(a.extra_blocks)
    core_cfg["n_layers"] = new_layers
    core_cfg["use_frontier"] = False
    nt_cfg = dict(cfg["notokenlm_config"]); nt_cfg["use_frontier"] = False
    bt_cfg = dict(cfg["bytelm_config"]); bt_cfg["use_frontier"] = False
    rmask = tuple(float(x) for x in (cfg.get("retrieval_channel_mask") or
                                     [1.0] * int(cfg.get("n_retrieval_channels", 10))))
    model = BitFirstUnifiedLM(
        core_config=core_cfg, notokenlm_config=nt_cfg, bytelm_config=bt_cfg,
        fusion_hid=int(cfg["fusion_hid"]),
        n_retrieval_channels=int(cfg["n_retrieval_channels"]),
        fusion_hash_buckets=int(cfg.get("fusion_hash_buckets", 9100000)),
        fusion_hash_dim=int(cfg.get("fusion_hash_dim", 8)),
        fusion_hash_offsets=tuple(cfg.get("fusion_hash_offsets", (0,1,2,3,4,5,7,9,11,13,15))),
        fusion_hash_views=int(cfg.get("fusion_hash_views", 4)),
        use_bayes_fusion=bool(cfg.get("use_bayes_fusion", True)),
        retrieval_channel_mask=rmask,
        fusion_hash_enabled=False,
        include_hash_memory=False,
    )
    src = dict(payload["weights"])
    tgt = model.state_dict()
    new_sd = {}
    skipped = []
    for k, t in tgt.items():
        if k.startswith("bit_core.blocks."):
            parts = k.split(".")
            bi = int(parts[2])
            suffix = ".".join(parts[3:])
            src_bi = bi if bi < old_layers else (bi - old_layers) % old_layers
            sk = f"bit_core.blocks.{src_bi}.{suffix}"
            if bi >= old_layers:
                new_sd[k] = src[sk].clone()
                if suffix in ("alpha_conv", "alpha_mem", "alpha_mlp", "alpha_delta",
                              "alpha_hash"):
                    new_sd[k].zero_()
                if suffix in ("ortho_mix.alpha", "moe.alpha"):
                    new_sd[k].zero_()
                if suffix == "mem.decay_proj.bias" and decay_biases:
                    val = float(decay_biases[(bi - old_layers) % len(decay_biases)])
                    new_sd[k].fill_(val)
            else:
                new_sd[k] = src[sk].clone()
        elif k in src and tuple(src[k].shape) == tuple(t.shape):
            new_sd[k] = src[k].clone()
        else:
            new_sd[k] = t.clone()
            skipped.append(k)
    ignored_src = [k for k in src if k not in tgt and k not in new_sd]
    missing = model.load_state_dict(new_sd, strict=False)
    if missing.missing_keys or missing.unexpected_keys:
        raise RuntimeError(f"state dict mismatch {missing}")
    print("UPGRADE_INFO", json.dumps({
        "old_layers": old_layers, "new_layers": new_layers,
        "skipped_target_keys": skipped[:10], "ignored_source_count": len(ignored_src),
        "ignored_source_hash_keys": [k for k in ignored_src if "hash_mem" in k or "hash_proj" in k or "alpha_hash" in k][:6],
        "params": param_count(model), "breakdown": param_breakdown(model),
    }), flush=True)
    meta = dict(payload.get("meta") or {})
    meta["depth_upgrade"] = {
        "source": a.src, "old_layers": old_layers, "new_layers": new_layers,
        "extra_blocks_identity_init": True,
        "fusion_hash_memory_omitted": True,
        "new_block_decay_biases": decay_biases,
    }
    meta["params"] = param_count(model)
    meta["param_breakdown"] = param_breakdown(model)
    meta["model_config"] = dict(model.config)
    meta["eval_units"] = "bits_per_byte"
    save_unified_checkpoint(a.out, model, meta)
    print("SAVED", a.out, flush=True)

    # Verify exact parity on train-calib (extra blocks are identities).
    cache = np.load(a.retrieval_calib_cache)
    calib = np.asarray(cache["bytes"], dtype=np.uint8)
    feats = torch.from_numpy(np.asarray(cache["feats"], dtype=np.float32)).cuda()
    model = model.cuda().eval()
    ev = evaluate_train_calib_bpb(model, calib, device="cuda", retr_logits=feats,
                                  return_breakdown=True)
    print("INIT_EVAL", json.dumps(ev), flush=True)


if __name__ == "__main__":
    main()
