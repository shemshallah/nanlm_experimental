#!/usr/bin/env python3
"""Build a self-contained portable unified checkpoint with a portable static expert.

Replaces the cached M3 static_warm dependency with an embedded portable byte
backbone (default HashContextStream50M_v3), optionally embeds an updated bytelm
state, and adds static-warm fusion experts in the unified router config.
"""
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path
import torch
from binarylm.sscf_external_unified import validate_external_hybrid_config


def norm_sd(sd):
    out = {}
    for k, v in sd.items():
        name = str(k)
        while name.startswith(("_orig_mod.", "module.")):
            name = name.split(".", 1)[1]
        out[name] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-checkpoint", required=True)
    ap.add_argument("--portable-static-state", default="",
                    help="state_dict checkpoint (fp16/fp32) for an embedded portable static module")
    ap.add_argument("--bytelm-state", default="", help="optional updated bytelm state_dict")
    ap.add_argument("--out", required=True)
    ap.add_argument("--static-bit-temperature", type=float, default=1.0)
    ap.add_argument("--portable-static-kind", choices=("canonical", "bytelm_local64", "bytelm_view"), default="canonical")
    ap.add_argument("--portable-static-window", type=int, default=0)
    ap.add_argument("--static-fusion", action="store_true",
                    help="add the tested static-warm fusion experts to the router config")
    ap.add_argument("--meta-json", default="{}")
    a = ap.parse_args()
    ck = torch.load(a.base_checkpoint, map_location="cpu", weights_only=False)
    ck["weights"] = dict(ck.get("weights", {}))
    if a.portable_static_kind != "bytelm_view":
        if not a.portable_static_state:
            raise SystemExit("--portable-static-state is required unless --portable-static-kind bytelm_view")
        ps = torch.load(a.portable_static_state, map_location="cpu", weights_only=False)
        ps_sd = ps.get("model_state_dict", ps.get("state_dict", ps.get("weights", ps))) if isinstance(ps, dict) else ps
        ck["weights"]["portable_static_state_dict"] = norm_sd(ps_sd)
    if a.bytelm_state:
        bs = torch.load(a.bytelm_state, map_location="cpu", weights_only=False)
        bsd = bs.get("model_state_dict", bs.get("state_dict", bs.get("weights", bs))) if isinstance(bs, dict) else bs
        ck["weights"]["external_state_dicts"] = dict(ck["weights"].get("external_state_dicts", {}))
        ck["weights"]["external_state_dicts"]["bytelm"] = norm_sd(bsd)
    cfg = dict(ck.get("config", {}))
    if a.portable_static_kind == "bytelm_view":
        ps_cfg = {
            "class": "ContinuousPool4LM",
            "kind": "bytelm_view",
            "backbone_id": "bytelm",
            "local_window": int(a.portable_static_window or 64),
            "bit_temperature": float(a.static_bit_temperature),
            "note": "shared embedded bytelm backbone view replacing cached M3 static_warm with zero extra parameters",
        }
    elif a.portable_static_kind == "bytelm_local64":
        bb = next((b for b in cfg.get("external_hybrid", {}).get("backbones", [])
                   if b.get("id") == "bytelm"), None)
        mcfg = dict((bb or {}).get("model_config") or {
            "d_model": 1024, "n_heads": 16, "n_layers": 26, "ffn_mult": 4,
            "dropout": 0.0, "pool_factor": 4, "vocab_size": 256, "max_len": 2048,
            "pos_type": "rope", "local_window": 64})
        ps_cfg = {
            "class": "ContinuousPool4LM",
            "kind": "bytelm_local64",
            "model_config": mcfg,
            "local_window": int(a.portable_static_window or mcfg.get("local_window", 64)),
            "bit_temperature": float(a.static_bit_temperature),
            "weights_key": "portable_static_state_dict",
            "note": "portable trained bytelm backbone replacing cached M3 static_warm",
        }
    else:
        ps_cfg = {
            "class": "HashContextStream50M_v3",
            "kind": "canonical",
            "chunk": 64,
            "bit_temperature": float(a.static_bit_temperature),
            "weights_key": "portable_static_state_dict",
            "note": "portable trained byte backbone replacing cached M3 static_warm",
        }
    cfg["portable_static"] = ps_cfg
    if a.static_fusion:
        ec = json.loads(json.dumps(cfg["external_hybrid"]))
        sf = [
            {"name": "sf_a", "static_weight": 0.5, "terms": {"notokenlm_ft20": 0.5, "bytelm56": 0.25}},
            {"name": "sf_a2", "static_weight": 0.5, "terms": {"notokenlm_ft20": 0.5, "bytelm56": 0.25}},
            {"name": "sf_c", "static_weight": 0.25, "terms": {"notokenlm_ft20": 1.0}},
        ]
        ec["static_fusion_experts"] = sf
        names = [e["name"] for e in sf]
        existing = list(ec["router"]["experts"])
        for n in names:
            if n not in existing:
                existing.append(n)
        ec["router"]["experts"] = existing
        pr = list(ec["router"].get("priors") or [0.0] * 10)
        while len(pr) < len(existing):
            pr.append(0.0)
        ec["router"]["priors"] = pr[:len(existing)]
        ec = validate_external_hybrid_config(ec)
        cfg["external_hybrid"] = ec
    ck["config"] = cfg
    meta = dict(ck.get("meta", {}))
    meta.update(json.loads(a.meta_json) if a.meta_json else {})
    meta["portable_static"] = {
        "kind": a.portable_static_kind,
        "source": str(a.portable_static_state) if a.portable_static_state else None,
        "bytelm_override": str(a.bytelm_state) if a.bytelm_state else None,
        "static_fusion": bool(a.static_fusion),
    }
    ck["meta"] = meta
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save(ck, tmp); os.replace(tmp, out)
    h = hashlib.sha256()
    with open(out, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    print(json.dumps({"status": "PORTABLE_UNIFIED_CHECKPOINT_BUILT", "out": str(out),
                      "bytes": os.path.getsize(out), "sha256": h.hexdigest()}))


if __name__ == "__main__":
    main()
