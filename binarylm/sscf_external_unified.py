"""Unified SSCF external byte-backbone hybrid.

Promotes the external byte-backbone route into the canonical unified SSCF
stack.  The canonical frozen 50M base, wiki experts, M3 static feature expert
and exact conditional-bit converter are retained unchanged.

Promoted architecture (``DEFAULT_EXTERNAL_HYBRID_CONFIG`` / config version 5,
single-checkpoint unified symbiotic byte hybrid):

  - One unified engine and one self-contained checkpoint embed the canonical
    50M SSCF base + wiki experts + M3 static warm features plus two native
    fine-tuned byte backbones: NoTokenLM-Gen-5.5 (train-only full-split
    fine-tuned weights) and bytelm-local64-350m (train-only prefix full
    fine-tuned overlay).  No external weight files, repositories or Hugging
    Face downloads are needed at inference time.
  - Views are lightweight inference overrides nested inside the two embedded
    backbones (no per-view model objects): six NoTokenLM entropy-patch
    thresholds theta=1.0, 1.4, 1.6, 1.8, 2.0 and 2.4163, plus one bytelm
    sliding-decoder window-56 view.  Theta 1.8/1.6/1.4/2.4163/1.0 feed bit
    fusion experts; theta 2.0 also feeds a synthetic fusion expert mixing
    canonical, NoTokenLM and bytelm bits.
  - The separate architecture families are combined symbiotically in one
    exported state dict/checkpoint: canonical SSCF path, native vendored
    NoTokenLM module, native vendored bytelm-local64 module, temperature-scaled
    byte-to-bit conversion, fused bit experts and the Bayesian tier router
    (compiled C kernel when a C compiler is available, pure-Python fallback
    otherwise).

The earlier promoted v3 compute-multiplier/fine-tune configuration is retained
as ``V3_EXTERNAL_HYBRID_CONFIG`` and the v1 single-view configuration as
``LEGACY_EXTERNAL_HYBRID_CONFIG`` for loading old checkpoints and converting
old train-calib reports.  No external weights are stored in the small unified
checkpoint; they are downloaded from upstream Apache-2.0 releases or located
from separate fine-tuned weights datasets and verified by SHA-256.  All
evaluation/tuning protocol constants remain under train-calib selection; panel
artifacts are only scored after the fixed configuration is promoted.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from binarylm.sscf_retrieval_unified import probs_to_bit_logits
    from binarylm.sscf_unified import SSCFUnifiedSystem, HashContextStream50M_v3, bayes_tier_router, bpb
except ImportError:  # pragma: no cover
    from sscf_retrieval_unified import probs_to_bit_logits
    from sscf_unified import SSCFUnifiedSystem, bayes_tier_router, bpb


# Current promoted default (single-checkpoint unified symbiotic byte hybrid).
DEFAULT_EXTERNAL_HYBRID_CONFIG = {
    "version": 5,
    "architecture": "bit_first_symbiotic_fusion",
    "primary_output": "conditional_bit_logits",
    "name": "SSCF Unified Symbiotic Byte Hybrid (canonical SSCF + native NoTokenLM-Gen-5.5 + native bytelm-local64)",
    "protocol": {
        "selection": "train_calib__0..3 only; panels evaluated once after fixed selection",
        "calibration_span": [17_500_000, 17_508_192],
        "holdout_bytes": 2_000_000,
        "segment_bytes": 2048,
    },
    "backbones": [
        {
            "id": "notokenlm",
            "kind": "notokenlm",
            "model_id": "VeroLM/NoTokenLM-Gen-5.5",
            "weights_file": "notokenlm_wiki_full_ft_best.pt",
            "weights_sha256": "9fa1f46c67ec6f3f01ad2cc340fc2986b8dda776528c655425d3dfe639676aee",
            "license": "Apache-2.0",
            "params": 168_862_668,
            "note": "train-only full-split fine-tuned NoTokenLM-Gen-5.5 embedded natively in the single checkpoint",
            "model_config": {
                "d": 768, "n_block": 5, "pattern": ["R", "A", "R", "R"], "ffn": 1792,
                "head_dim": 64, "lora_decay": 64, "lora_a": 64, "lora_v": 64, "lora_g": 128,
                "attn_gate": True, "qk_norm": True, "attn_block": 192, "ln_scale": True,
                "d_loc": 256, "enc_blocks": ["conv", "conv", "attn"], "n_dec": 4,
                "loc_heads": 4, "loc_window": 32, "loc_block": 0, "conv_k": 4,
                "loc_ffn": 704, "pool_heads": 8, "dec_cross": False, "cross_k": 8,
                "hash_orders": [3, 4, 5, 6, 7, 8], "hash_rows": [103424, 103424, 103424, 103424, 103424, 103424],
                "hash_dim": 32, "seq_len": 4096, "max_patches": 1536, "patch_target": 6.0,
                "patch_max_len": 16, "patch_stride": 6, "chunk": 16, "ent_d": 256,
                "ent_layers": 8, "ent_ffn": 704, "ent_k": 4, "ent_precision": "high",
                "vocab": 257, "rosa": True, "deepembed": "byte", "de_rows": 65536,
                "de_dim": 64, "z_loss": 1e-05, "theta": 2.4163, "training_step": 95367,
            },
            "views": [
                {"id": "notokenlm_ft18", "theta": 1.8, "patch_max_len": 16,
                 "loc_window": 32, "bit_temperature": 0.9},
                {"id": "notokenlm_ft16", "theta": 1.6, "patch_max_len": 16,
                 "loc_window": 32, "bit_temperature": 0.9},
                {"id": "notokenlm_ft14", "theta": 1.4, "patch_max_len": 16,
                 "loc_window": 32, "bit_temperature": 0.9},
                {"id": "notokenlm_ft24", "theta": 2.4163, "patch_max_len": 16,
                 "loc_window": 32, "bit_temperature": 0.9},
                {"id": "notokenlm_ft10", "theta": 1.0, "patch_max_len": 16,
                 "loc_window": 32, "bit_temperature": 0.9},
                {"id": "notokenlm_ft20", "theta": 2.0, "patch_max_len": 16,
                 "loc_window": 32, "bit_temperature": 0.9},
            ],
        },
        {
            "id": "bytelm",
            "kind": "bytelm_local64",
            "repo_url": "https://github.com/AsadullahMaliyawala/bytelm-local64/archive/refs/heads/main.tar.gz",
            "checkpoint_url": "https://huggingface.co/Asadullah1569/bytelm-local64-350m/resolve/main/matched350m_local64.pt",
            "checkpoint_sha256": "5080ed9b27bf491465b335f8dff6ceea200ec52d1e7fe4bcbd08a9cb35d0bd0a",
            "weights_file": "bytelm_full_ft_best_fp16.pt",
            "weights_sha256": "d440cc28837383fbe7c09522508a3afdee8e96867f738fe9996ed2cd10a4d182",
            "weights_scope": "full",
            "license": "Apache-2.0",
            "params": 351_286_528,
            "model_config": {
                "d_model": 1024,
                "n_heads": 16,
                "n_layers": 26,
                "ffn_mult": 4,
                "dropout": 0.0,
                "pool_factor": 4,
                "vocab_size": 256,
                "max_len": 2048,
                "pos_type": "rope",
                "local_window": 64,
            },
            "note": "train-only prefix full fine-tuned bytelm-local64 embedded natively in the single checkpoint",
            "views": [
                {"id": "bytelm56", "local_window": 56, "bit_temperature": 1.2},
            ],
        },
    ],
    "canonical": {"bit_temperature": 0.65, "fusion_weight": 0.03},
    "fusion_experts": [
        {
            "name": "wb_ft18",
            "canonical_weight": 0.03,
            "external_weights": {"notokenlm_ft18": 1.13},
        },
        {
            "name": "wb_ft16",
            "canonical_weight": 0.03,
            "external_weights": {"notokenlm_ft16": 1.13},
        },
        {
            "name": "wb_ft14",
            "canonical_weight": 0.03,
            "external_weights": {"notokenlm_ft14": 1.13},
        },
        {
            "name": "wb_ft24",
            "canonical_weight": 0.03,
            "external_weights": {"notokenlm_ft24": 1.13},
        },
        {
            "name": "wb_ft10",
            "canonical_weight": 0.03,
            "external_weights": {"notokenlm_ft10": 1.13},
        },
        {
            "name": "syn20",
            "canonical_weight": 0.048,
            "external_weights": {"notokenlm_ft20": 0.678, "bytelm56": 0.4},
        },
    ],
    "router": {
        "type": "bayes_tier_router",
        "experts": ["static_warm", "wb_ft18", "bytelm56", "wb_ft16", "wb_ft14",
                    "wb_ft24", "wb_ft10", "syn20", "syn20", "syn20"],
        "alpha": 2.0,
        "gamma": 0.95,
        "priors": [8192.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
}

# Earlier promoted external-byte v3 config retained for compatibility/report conversion.
V3_EXTERNAL_HYBRID_CONFIG = {
    "version": 3,
    "name": "SSCF Unified External Byte Compute-Multiplier + Train-Only Fine-Tune Hybrid",
    "protocol": {
        "selection": "train_calib__0..3 only; panels evaluated once after fixed selection",
        "calibration_span": [17_500_000, 17_508_192],
        "holdout_bytes": 2_000_000,
        "segment_bytes": 2048,
    },
    "experts": [
        {
            "id": "notokenlm_ft18",
            "kind": "notokenlm",
            "model_id": "VeroLM/NoTokenLM-Gen-5.5",
            "weights_file": "notokenlm_wiki_ft_best.pt",
            "weights_sha256": "d08b7fab78a8f5d1b8a4f5534d01acffad3a65cafad6a8d6a225dbeb634c589f",
            "license": "Apache-2.0",
            "params": 168_862_668,
            "theta": 1.8,
            "patch_max_len": 16,
            "loc_window": 32,
            "bit_temperature": 0.9,
            "note": "train-only Wiki fine-tuned NoTokenLM at compute-multiplier theta=1.8",
        },
        {
            "id": "notokenlm_ft16",
            "kind": "notokenlm",
            "model_id": "VeroLM/NoTokenLM-Gen-5.5",
            "weights_file": "notokenlm_wiki_ft_best.pt",
            "weights_sha256": "d08b7fab78a8f5d1b8a4f5534d01acffad3a65cafad6a8d6a225dbeb634c589f",
            "license": "Apache-2.0",
            "params": 168_862_668,
            "theta": 1.6,
            "patch_max_len": 16,
            "loc_window": 32,
            "bit_temperature": 0.9,
            "note": "second theta view sharing the same fine-tuned weights",
        },
        {
            "id": "bytelm48",
            "kind": "bytelm_local64",
            "repo_url": "https://github.com/AsadullahMaliyawala/bytelm-local64/archive/refs/heads/main.tar.gz",
            "checkpoint_url": "https://huggingface.co/Asadullah1569/bytelm-local64-350m/resolve/main/matched350m_local64.pt",
            "checkpoint_sha256": "5080ed9b27bf491465b335f8dff6ceea200ec52d1e7fe4bcbd08a9cb35d0bd0a",
            "license": "Apache-2.0",
            "params": 351_286_528,
            "local_window": 48,
            "bit_temperature": 1.25,
            "model_config": {
                "d_model": 1024,
                "n_heads": 16,
                "n_layers": 26,
                "ffn_mult": 4,
                "dropout": 0.0,
                "pool_factor": 4,
                "vocab_size": 256,
                "max_len": 2048,
                "pos_type": "rope",
                "local_window": 64,
            },
            "note": "window-48 local decoder view",
        },
    ],
    "canonical": {"bit_temperature": 0.6, "fusion_weight": 0.05},
    "fusion_experts": [
        {
            "name": "wb_ft18",
            "canonical_weight": 0.05,
            "external_weights": {"notokenlm_ft18": 1.15},
        },
        {
            "name": "wb_ft16",
            "canonical_weight": 0.05,
            "external_weights": {"notokenlm_ft16": 1.15},
        },
    ],
    "router": {
        "type": "bayes_tier_router",
        "experts": ["static_warm", "wb_ft18", "wb_ft18", "wb_ft18",
                    "bytelm48", "wb_ft16", "wb_ft16"],
        "alpha": 1.75,
        "gamma": 0.95,
        "priors": [32.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
}

# Earlier promoted external-byte v1 config retained for compatibility/report conversion.
LEGACY_EXTERNAL_HYBRID_CONFIG = {
    "version": 1,
    "name": "SSCF Unified External Byte Hybrid",
    "protocol": {
        "selection": "train_calib__0..3 only; panels evaluated once after selection",
        "calibration_span": [17_500_000, 17_508_192],
        "holdout_bytes": 2_000_000,
        "segment_bytes": 2048,
    },
    "experts": [
        {
            "id": "notokenlm",
            "kind": "notokenlm",
            "model_id": "VeroLM/NoTokenLM-Gen-5.5",
            "license": "Apache-2.0",
            "params": 168_862_668,
            "bit_temperature": 1.1,
            "fusion_weight": 0.9,
            "note": "custom RWKV-7 + gated-attention hybrid byte LM (tokenizer-free)",
        },
        {
            "id": "bytelm",
            "kind": "bytelm_local64",
            "repo_url": "https://github.com/AsadullahMaliyawala/bytelm-local64/archive/refs/heads/main.tar.gz",
            "checkpoint_url": "https://huggingface.co/Asadullah1569/bytelm-local64-350m/resolve/main/matched350m_local64.pt",
            "checkpoint_sha256": "5080ed9b27bf491465b335f8dff6ceea200ec52d1e7fe4bcbd08a9cb35d0bd0a",
            "license": "Apache-2.0",
            "params": 351_286_528,
            "bit_temperature": 1.2,
            "fusion_weight": 0.0,
            "model_config": {
                "d_model": 1024,
                "n_heads": 16,
                "n_layers": 26,
                "ffn_mult": 4,
                "dropout": 0.0,
                "pool_factor": 4,
                "vocab_size": 256,
                "max_len": 2048,
                "pos_type": "rope",
                "local_window": 64,
            },
            "note": "4-byte patch RoPE transformer + 64-byte sliding local byte decoder",
        },
    ],
    "canonical": {"bit_temperature": 0.6, "fusion_weight": 0.25},
    "fusion_expert": {
        "name": "wb",
        "canonical_weight": 0.25,
        "external_weights": {"notokenlm": 0.9},
    },
    "router": {
        "type": "bayes_tier_router",
        "experts": ["static_warm", "fusion", "fusion", "fusion", "bytelm"],
        "alpha": 1.75,
        "gamma": 0.95,
        "priors": [16.0, 0.0, 0.0, 0.0, 0.0],
    },
}


def _sha256_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _fusion_experts_from_config(cfg):
    """Return normalized fusion-expert definitions (old or multi-view schema)."""
    if cfg.get("fusion_experts"):
        return list(cfg["fusion_experts"])
    fe = dict(cfg.get("fusion_expert") or {})
    fe.setdefault("name", "wb")
    return [fe]


def _external_model_key_from_exp(exp):
    """Identify the underlying downloaded/fine-tuned external model for a view."""
    kind = exp.get("kind")
    if kind == "notokenlm":
        weights_key = exp.get("weights_sha256") or exp.get("weights_file") or exp.get("weights_url") or ""
        return (kind, exp.get("model_id"), weights_key)
    if kind == "bytelm_local64":
        base_key = exp.get("checkpoint_sha256") or exp.get("checkpoint_url") or ""
        overlay_key = exp.get("weights_sha256") or exp.get("weights_file") or exp.get("weights_url") or ""
        return (kind, base_key, overlay_key)
    return (kind, exp.get("id"))


def _is_unified_schema(cfg):
    return isinstance(cfg, dict) and isinstance(cfg.get("backbones"), list)


def _external_plan(cfg):
    """Return [(backbone_id, backbone_spec, [view_specs...])].

    Version 4 uses the unified ``backbones`` schema: each backbone is loaded
    once, and its nested ``views`` are lightweight inference overrides.  Older
    v1/v3 checkpoints use an ``experts`` list; they are grouped by underlying
    model key so the runtime still loads each distinct backbone only once.
    """
    if not isinstance(cfg, dict):
        return []
    if _is_unified_schema(cfg):
        plan = []
        for bb in cfg.get("backbones", []):
            shared = {k: v for k, v in bb.items() if k != "views"}
            views = []
            for v in bb.get("views", []):
                spec = dict(shared)
                spec.update(v)
                views.append(spec)
            plan.append((str(bb.get("id", "backbone")), shared, views))
        return plan
    plan = []
    index = {}
    used = set()
    for e in cfg.get("experts", []):
        key = _external_model_key_from_exp(e)
        if key not in index:
            base = str(e.get("kind", "backbone"))
            bid = base
            n = 2
            while bid in used:
                bid = f"{base}_{n}"
                n += 1
            used.add(bid)
            index[key] = len(plan)
            plan.append((bid, dict(e), []))
        plan[index[key]][2].append(dict(e))
    return plan


def external_backbone_specs(cfg):
    """Return flattened backbone specs (one entry per loaded model)."""
    return [dict(bspec, id=bid, views=[dict(v) for v in views])
            for bid, bspec, views in _external_plan(cfg)]


def external_view_specs(cfg):
    """Return all inference view specs with their backbone_id attached."""
    out = []
    for bid, _bspec, views in _external_plan(cfg):
        for v in views:
            spec = dict(v)
            spec["_backbone_id"] = bid
            out.append(spec)
    return out


def _apply_bytelm_weight_overlay(model, weights_path, exp=None):
    """Overlay fine-tuned bytelm decoder or full weights onto a loaded model."""
    exp = exp or {}
    wblob = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    default_scope = "full"
    if isinstance(wblob, dict) and "decoder_state_dict" in wblob:
        wsd = wblob["decoder_state_dict"]; default_scope = "decoder"
    elif isinstance(wblob, dict) and "model_state_dict" in wblob:
        wsd = wblob["model_state_dict"]; default_scope = "full"
    elif isinstance(wblob, dict) and "state_dict" in wblob:
        wsd = wblob["state_dict"]; default_scope = "full"
    else:
        wsd = wblob
    scope = exp.get("weights_scope") or default_scope
    wsd = _normalize_state_dict_keys(wsd)
    if scope == "decoder":
        model.byte_decoder.load_state_dict(wsd, strict=True)
    elif scope == "full":
        model.load_state_dict(wsd, strict=True)
    else:  # pragma: no cover - validated earlier
        raise ValueError(f"unsupported bytelm weights_scope: {scope}")
    return scope


def validate_external_hybrid_config(cfg):
    """Validate and return the external-hybrid configuration."""
    if not isinstance(cfg, dict):
        raise ValueError("external_hybrid config must be a dict")
    unified = _is_unified_schema(cfg)
    if unified:
        backbones = cfg.get("backbones")
        if not backbones:
            raise ValueError("external_hybrid.backbones must be a non-empty list")
        bb_ids = set()
        view_specs = []
        for bb in backbones:
            if not isinstance(bb, dict) or not bb.get("id") or not bb.get("kind"):
                raise ValueError("each backbone requires id and kind")
            if bb["id"] in bb_ids:
                raise ValueError(f"duplicate backbone id: {bb['id']}")
            bb_ids.add(bb["id"])
            if bb["kind"] not in ("notokenlm", "bytelm_local64"):
                raise ValueError(f"unsupported backbone kind: {bb['kind']}")
            if bb["kind"] == "bytelm_local64" and bb.get("weights_scope", "full") not in ("full", "decoder"):
                raise ValueError(f"backbone {bb['id']} weights_scope must be 'full' or 'decoder'")
            views = bb.get("views")
            if not isinstance(views, list) or not views:
                raise ValueError(f"backbone {bb['id']} must define a non-empty views list")
            for v in views:
                if not isinstance(v, dict) or not v.get("id"):
                    raise ValueError(f"backbone {bb['id']} has a view without id")
                merged = {k: val for k, val in bb.items() if k != "views"}
                merged.update(v)
                view_specs.append(merged)
        ids = set()
        for e in view_specs:
            if e["id"] in ids:
                raise ValueError(f"duplicate external view id: {e['id']}")
            ids.add(e["id"])
            if float(e.get("bit_temperature", 1.0)) <= 0:
                raise ValueError(f"view {e['id']} bit_temperature must be positive")
            if e["kind"] not in ("notokenlm", "bytelm_local64"):
                raise ValueError(f"unsupported external view kind: {e['kind']}")
            if e["kind"] == "bytelm_local64" and e.get("weights_scope", "full") not in ("full", "decoder"):
                raise ValueError(f"view {e['id']} weights_scope must be 'full' or 'decoder'")
    else:
        experts = cfg.get("experts")
        if not isinstance(experts, list) or not experts:
            raise ValueError("external_hybrid.experts must be a non-empty list")
        ids = set()
        for e in experts:
            if not isinstance(e, dict) or not e.get("id") or not e.get("kind"):
                raise ValueError("each external expert requires id and kind")
            if e["id"] in ids:
                raise ValueError(f"duplicate external expert id: {e['id']}")
            ids.add(e["id"])
            if float(e.get("bit_temperature", 1.0)) <= 0:
                raise ValueError(f"expert {e['id']} bit_temperature must be positive")
            if e["kind"] not in ("notokenlm", "bytelm_local64"):
                raise ValueError(f"unsupported external expert kind: {e['kind']}")
            if e["kind"] == "bytelm_local64" and e.get("weights_scope", "full") not in ("full", "decoder"):
                raise ValueError(f"expert {e['id']} weights_scope must be 'full' or 'decoder'")
    if float(cfg.get("canonical", {}).get("bit_temperature", 1.0)) <= 0:
        raise ValueError("canonical bit_temperature must be positive")
    fusions = _fusion_experts_from_config(cfg)
    fusion_names = set()
    for fe in fusions:
        if not isinstance(fe, dict) or not fe.get("name"):
            raise ValueError("each fusion expert requires a name")
        name = str(fe["name"])
        if name in fusion_names or name in ("static_warm", "st", "base", "online"):
            raise ValueError(f"invalid or duplicate fusion expert name: {name}")
        fusion_names.add(name)
        for eid in (fe.get("external_weights") or {}):
            if eid not in ids:
                raise ValueError(f"fusion expert {name} refers to missing external expert: {eid}")
    static_fusion_names = set()
    static_fusions = cfg.get("static_fusion_experts") or []
    if not isinstance(static_fusions, list):
        raise ValueError("static_fusion_experts must be a list")
    for sfe in static_fusions:
        if not isinstance(sfe, dict) or not sfe.get("name"):
            raise ValueError("each static fusion expert requires a name")
        sname = str(sfe["name"])
        if sname in static_fusion_names or sname in ("static_warm", "st", "fusion", "wb", "base", "online") or sname in fusion_names or sname in ids:
            raise ValueError(f"invalid or duplicate static fusion expert name: {sname}")
        static_fusion_names.add(sname)
        terms = sfe.get("terms") or {}
        if not isinstance(terms, dict):
            raise ValueError(f"static fusion expert {sname} terms must be a dict")
        for tname in terms:
            if tname not in fusion_names and tname not in ids:
                raise ValueError(f"static fusion expert {sname} refers to missing expert: {tname}")
    router = cfg.get("router") or {}
    experts_route = router.get("experts")
    if not isinstance(experts_route, list) or not experts_route:
        raise ValueError("router.experts must be a non-empty list")
    extra_ids = set()
    if cfg.get("extra_router_views"):
        from binarylm.sscf_unified import normalize_extra_router_views
        extra_ids = {v["id"] for v in normalize_extra_router_views(cfg.get("extra_router_views"))}
    allowed = {"static_warm", "st", "fusion", "wb", "base", "online", "corpus_memory", "corpus_memory_long", "corpus_memory_word_bigram"} | fusion_names | static_fusion_names | ids | extra_ids
    aliases = {"by": "bytelm", "byb": "bytelm"} if "bytelm" in ids else {}
    bad = [name for name in experts_route if aliases.get(name, name) not in allowed]
    if bad:
        raise ValueError(f"unknown router experts: {bad}")
    priors = router.get("priors")
    if priors is not None and len(priors) != len(experts_route):
        raise ValueError("router.priors length must match router.experts")
    if float(router.get("alpha", 0.0)) <= 0:
        raise ValueError("router.alpha must be positive")
    if not (0.0 < float(router.get("gamma", 1.0)) <= 1.0):
        raise ValueError("router.gamma must be in (0,1]")
    return cfg


def external_hybrid_config_from_report(report):
    """Build a v1/legacy config from an older single-view selected report.

    The current promoted default is ``DEFAULT_EXTERNAL_HYBRID_CONFIG`` (compute
    multiplier + train-only fine-tuned multi-view config).  This helper is kept
    for reproducing the earlier v1 checkpoint/report format.
    """
    sel = report.get("selected_on_train_calib", report)
    cfg = json.loads(json.dumps(LEGACY_EXTERNAL_HYBRID_CONFIG))
    can = cfg["canonical"]
    can["bit_temperature"] = float(sel.get("can_temp", can["bit_temperature"]))
    can["fusion_weight"] = float(sel.get("can_weight", can["fusion_weight"]))
    for e in cfg["experts"]:
        if e["id"] == "notokenlm":
            e["bit_temperature"] = float(sel.get("nt_temp", e["bit_temperature"]))
            e["fusion_weight"] = float(sel.get("nt_weight", e["fusion_weight"]))
        elif e["id"] == "bytelm":
            e["bit_temperature"] = float(sel.get("bytelm_temp", e["bit_temperature"]))
    fe = cfg["fusion_expert"]
    fe["canonical_weight"] = float(sel.get("can_weight", fe["canonical_weight"]))
    fe["external_weights"] = {"notokenlm": float(sel.get("nt_weight", fe["external_weights"]["notokenlm"]))}
    r = cfg["router"]
    alias = {"st": "static_warm", "wb": "fusion", "by": "bytelm", "byb": "bytelm"}
    r["experts"] = [alias.get(name, name) for name in sel.get("experts", r["experts"])]
    r["alpha"] = float(sel.get("router_alpha", r["alpha"]))
    r["gamma"] = float(sel.get("router_gamma", r["gamma"]))
    r["priors"] = [float(x) for x in sel.get("router_priors", r["priors"])]
    return validate_external_hybrid_config(cfg)


def _normalize_state_dict_keys(state):
    out = {}
    for k, v in state.items():
        name = str(k)
        while True:
            if name.startswith("_orig_mod."):
                name = name[len("_orig_mod."):]
                continue
            if name.startswith("module."):
                name = name[len("module."):]
                continue
            break
        out[name] = v
    return out


class BitFirstSymbioticHead:
    """Bit-first fusion and routing head fed by byte, NoTokenLM and bytelm feeders.

    The primary output is always conditional bit logits.  All byte feeders
    (canonical SSCF byte path, NoTokenLM views, bytelm-local64 views) are
    converted to exact conditional-bit logits first; fusion experts combine
    them (including the synthetic three-way canonical+NoTokenLM+bytelm expert),
    then the static M3 bit expert and Bayesian bit router produce the final
    conditional-bit prediction.
    """

    def __init__(self, cfg):
        self.cfg = cfg

    def feeder_bits(self, seg, canonical_logits, external_logits):
        T = len(seg)
        can_cfg = self.cfg["canonical"]
        can_logits = np.asarray(canonical_logits, dtype=np.float32)
        if can_logits.shape != (max(T - 1, 0), 256):
            raise ValueError(f"canonical_logits shape mismatch: {can_logits.shape}")
        canb = probs_to_bit_logits(
            torch.softmax(float(can_cfg["bit_temperature"]) * torch.from_numpy(can_logits), -1), seg)
        ext_bits = {}
        for exp in external_view_specs(self.cfg):
            eid = exp["id"]
            arr = np.asarray(external_logits[eid], dtype=np.float32)
            if arr.shape != (max(T - 1, 0), 256):
                raise ValueError(f"external logits shape mismatch for {eid}: {arr.shape}")
            ext_bits[eid] = probs_to_bit_logits(
                torch.softmax(float(exp["bit_temperature"]) * torch.from_numpy(arr), -1), seg)
        return canb, ext_bits

    def fuse(self, canb, ext_bits):
        can_cfg = self.cfg["canonical"]
        fusion_bits = {}
        for fe in _fusion_experts_from_config(self.cfg):
            fname = str(fe.get("name", "wb"))
            wb = float(fe.get("canonical_weight", can_cfg["fusion_weight"])) * canb
            for eid, weight in (fe.get("external_weights") or {}).items():
                if eid not in ext_bits:
                    raise ValueError(f"fusion expert {fname} refers to missing external expert: {eid}")
                wb = wb + float(weight) * ext_bits[eid]
            fusion_bits[fname] = np.ascontiguousarray(wb, dtype=np.float32)
        fusion_default = fusion_bits.get("wb", next(iter(fusion_bits.values())))
        return fusion_bits, fusion_default

    def route(self, st, fusion_bits, fusion_default, ext_bits, y,
              base_bits=None, online_bits=None, retrieval_bits=None):
        router = self.cfg["router"]
        static_fusion_bits = {}
        for sfe in (self.cfg.get("static_fusion_experts") or []):
            fb = float(sfe.get("static_weight", 0.0)) * st
            for tname, weight in (sfe.get("terms") or {}).items():
                if tname in ext_bits:
                    fb = fb + float(weight) * ext_bits[tname]
                elif tname in fusion_bits:
                    fb = fb + float(weight) * fusion_bits[tname]
                else:  # pragma: no cover - validated earlier
                    raise ValueError(f"static fusion expert {sfe['name']} refers to missing expert: {tname}")
            static_fusion_bits[str(sfe["name"])] = np.ascontiguousarray(fb, dtype=np.float32)
        zlist = []
        for name in router["experts"]:
            if name in ("static_warm", "st"):
                zlist.append(st)
            elif name in static_fusion_bits:
                zlist.append(static_fusion_bits[name])
            elif name in ("fusion", "wb"):
                if "fusion" in fusion_bits:
                    zlist.append(fusion_bits["fusion"])
                elif "wb" in fusion_bits:
                    zlist.append(fusion_bits["wb"])
                else:
                    zlist.append(fusion_default)
            elif name in fusion_bits:
                zlist.append(fusion_bits[name])
            elif name == "base":
                zlist.append(base_bits)
            elif str(name).startswith("corpus_memory"):
                if retrieval_bits is None:
                    raise ValueError(f"router expert {name} requested without retrieval_bits")
                if isinstance(retrieval_bits, dict):
                    if name not in retrieval_bits:
                        raise ValueError(f"router expert {name} missing from retrieval_bits")
                    zlist.append(retrieval_bits[name])
                elif name == "corpus_memory":
                    zlist.append(retrieval_bits)
                else:
                    raise ValueError(f"router expert {name} requires retrieval_bits dict")
            elif name == "online":
                if online_bits is None:
                    raise ValueError("online router row requested without online_bits")
                zlist.append(online_bits)
            elif name in ext_bits:
                zlist.append(ext_bits[name])
            elif name in ("by", "byb") and "bytelm" in ext_bits:
                zlist.append(ext_bits["bytelm"])
            else:  # pragma: no cover
                raise ValueError(f"unknown router expert: {name}")
        z = np.ascontiguousarray(np.stack(zlist, 0), dtype=np.float32)
        priors = router.get("priors")
        pr = np.asarray(priors, dtype=np.float32) if priors is not None else None
        et_cfg = router.get("online_expert_temperature")
        if et_cfg:
            from binarylm.sscf_unified import online_expert_temperature_numpy, normalize_expert_temperature_config
            et_norm = normalize_expert_temperature_config(et_cfg)
            if et_norm.get("enabled"):
                z = online_expert_temperature_numpy(z, y, et_norm)
        cr_cfg = router.get("context_buckets")
        if cr_cfg:
            from binarylm.sscf_unified import (bayes_tier_router_context,
                                               byte_context_classes_from_bits,
                                               normalize_context_router_config)
            cr_norm = normalize_context_router_config(cr_cfg)
            if cr_norm.get("enabled"):
                classes = byte_context_classes_from_bits(y)
                return bayes_tier_router_context(
                    z, y, float(router["alpha"]), float(router["gamma"]), pr, classes,
                    alpha_bucket=cr_norm["alpha_bucket"], gamma_bucket=cr_norm["gamma_bucket"],
                    beta=cr_norm["beta"], num_classes=cr_norm["num_classes"])
        if bool(router.get("per_bit_positions", False)):
            E, T = z.shape
            if T % 8 != 0:
                raise ValueError("per_bit_positions requires T divisible by 8")
            z4 = z.reshape(E, T // 8, 8)
            y4 = np.asarray(y, dtype=np.float32).reshape(T // 8, 8)
            outs = [bayes_tier_router(z4[:, :, b], y4[:, b],
                                      alpha=float(router["alpha"]), gamma=float(router["gamma"]),
                                      priors=pr) for b in range(8)]
            return np.stack(outs, -1).reshape(-1).astype(np.float32)
        return bayes_tier_router(
            z, y, alpha=float(router["alpha"]), gamma=float(router["gamma"]),
            priors=pr)


class SSCFUnifiedExternalByteSystem(SSCFUnifiedSystem):
    """Canonical unified SSCF + frozen external byte-level router experts."""

    FORMAT = "sscf-unified-external-byte-v1"

    def __init__(self, checkpoint, base_checkpoint=None, device="auto", verbose=False,
                 cache_dir=None, load_external=False, external_weights_dir=None,
                 carry_self_state=False):
        checkpoint_file = None if isinstance(checkpoint, dict) else Path(checkpoint)
        raw = checkpoint if checkpoint_file is None else torch.load(
            checkpoint_file, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict) or raw.get("format") != self.FORMAT:
            raise ValueError(
                f"Unsupported checkpoint format: {raw.get('format') if isinstance(raw, dict) else type(raw)}")
        cfg_full = json.loads(json.dumps(raw.get("config", {})))
        weights = raw.get("weights", {})
        ext_cfg = cfg_full.pop("external_hybrid", None)
        if ext_cfg is None:
            raise ValueError("external-byte checkpoint lacks config.external_hybrid")
        self.external_config = validate_external_hybrid_config(ext_cfg)
        self.bit_first_head = BitFirstSymbioticHead(self.external_config)
        self.corpus_memory = None
        cm_cfg = self.external_config.get("corpus_memory")
        env_cm = os.environ.get("SSCF_CORPUS_MEMORY_CONFIG")
        if env_cm:
            try:
                _cj = json.loads(env_cm)
                if isinstance(_cj, dict):
                    cm_cfg = dict(cm_cfg or {}); cm_cfg.update(_cj)
            except Exception:
                pass
        if isinstance(cm_cfg, dict) and cm_cfg.get("enabled", True):
            from binarylm.sscf_unified import CausalCorpusMemory
            excl = cm_cfg.get("exclude_span", [17_500_000, 17_508_192])
            self.corpus_memory = CausalCorpusMemory(
                cm_cfg.get("corpus_path", "/home/ubuntu/data/v3data/wiki.train.raw"),
                orders=cm_cfg.get("orders", (2, 4, 6, 8, 10, 12, 16)),
                alphas=cm_cfg.get("alphas", (0.5, 1.0, 2.0)),
                word_K=int(cm_cfg.get("word_K", 16)),
                word_betas=cm_cfg.get("word_betas", (0.001, 0.02, 0.1)),
                exclude_span=(int(excl[0]), int(excl[1])) if excl else (0, 0),
                holdout_bytes=int(cm_cfg.get("holdout_bytes", 2_000_000)),
                cache_dir=cm_cfg.get("cache_dir"),
                extra_corpus_paths=cm_cfg.get("extra_corpus_paths"),
                long_orders=cm_cfg.get("long_orders"),
                long_alpha=float(cm_cfg.get("long_alpha", 0.05)),
                word_bigram_betas=cm_cfg.get("word_bigram_betas"),
                adaptive_orders=cm_cfg.get("adaptive_orders"),
                adaptive_alphas=cm_cfg.get("adaptive_alphas"),
                v2_orders=cm_cfg.get("v2_orders"),
                v2_ctx_alphas=cm_cfg.get("v2_ctx_alphas"),
                v2_word_models=cm_cfg.get("v2_word_models"),
                retrieval_v2=bool(cm_cfg.get("retrieval_v2", cm_cfg.get("v2", False))),
                rag_chunk=int(cm_cfg.get("rag_chunk", 64)),
                rag_win=int(cm_cfg.get("rag_win", 512)),
                rag_topk=int(cm_cfg.get("rag_topk", 8)),
                rag_neg_word=float(cm_cfg.get("rag_neg_word", 4.0)),
                rag_group_rows=int(cm_cfg.get("rag_group_rows", 4)),
                rag_channels=int(cm_cfg.get("rag_channels", 0)))
        canonical = {
            "format": SSCFUnifiedSystem.FORMAT,
            "config": cfg_full,
            "weights": weights,
            "meta": raw.get("meta", {}),
        }
        super().__init__(canonical, base_checkpoint=base_checkpoint, device=device, verbose=False)
        self.checkpoint_path = str(checkpoint) if not isinstance(checkpoint, dict) else "<memory>"
        self.checkpoint_meta = raw.get("meta", {})
        self._checkpoint_file = checkpoint_file
        if cache_dir is None:
            cache_dir = os.environ.get("SSCF_EXTERNAL_CACHE") or (Path.home() / ".cache" / "sscf_external")
        self.external_cache_dir = Path(cache_dir)
        self.external_weights_dir = Path(external_weights_dir) if external_weights_dir else (
            Path(os.environ["SSCF_EXTERNAL_WEIGHTS_DIR"]) if os.environ.get("SSCF_EXTERNAL_WEIGHTS_DIR") else None)
        self._backbones = {}
        # Backward-compatible alias: now contains only backbone ids (one per loaded model).
        self._external_models = self._backbones
        self._embedded_external_weights = raw.get("weights", {}).get("external_state_dicts", {}) or {}
        self._bytelm_repo_root = None
        self.carry_self_state = bool(carry_self_state)
        self._self_extension_state = None
        self.self_extension = None
        se_payload = raw.get("weights", {}).get("self_extension")
        if se_payload:
            from binarylm.sscf_self_v6 import SelfExtension
            ext = SelfExtension.from_payload(se_payload)
            ext.to(self.device).eval()
            self.self_extension = ext
        self.portable_static = None
        self.portable_static_config = dict((raw.get("config") or {}).get("portable_static") or {})
        self.portable_static_view = (dict(self.portable_static_config)
                                     if self.portable_static_config.get("kind") == "bytelm_view" else None)
        ps_sd = raw.get("weights", {}).get("portable_static_state_dict")
        if ps_sd is not None:
            ps_kind = self.portable_static_config.get("kind", "canonical")
            if ps_kind == "bytelm_local64":
                from binarylm.bytelm_local64_native import ContinuousPool4LM
                mcfg = dict(self.portable_static_config.get("model_config") or {
                    "d_model": 1024, "n_heads": 16, "n_layers": 26, "ffn_mult": 4,
                    "dropout": 0.0, "pool_factor": 4, "vocab_size": 256, "max_len": 2048,
                    "pos_type": "rope", "local_window": 64})
                mcfg["local_window"] = int(self.portable_static_config.get(
                    "local_window", mcfg.get("local_window", 64)))
                ps_model = ContinuousPool4LM(mcfg)
            else:
                ps_model = HashContextStream50M_v3(chunk=int(self.portable_static_config.get("chunk", 64)))
            ps_model.load_state_dict(_normalize_state_dict_keys(ps_sd), strict=True)
            ps_model.to(self.device).eval()
            for p in ps_model.parameters():
                p.requires_grad_(False)
            self.portable_static = ps_model
        self.cached_fusion_head = None
        cf_sd = (raw.get("weights") or {}).get("cached_fusion_head")
        cf_cfg = self.external_config.get("cached_fusion_head") or {}
        if cf_sd is not None and cf_cfg.get("enabled", True):
            head_kind = str(cf_cfg.get("kind", "mlp")).strip().lower()
            if head_kind in ("bit_sequence_gru", "sequence_gru", "causal_sequence", "gru"):
                from binarylm.sscf_unified import CausalBitSequenceFusionHead
                cfh = CausalBitSequenceFusionHead(
                    int(cf_cfg.get("fin", 39)), int(cf_cfg.get("hid", 96)),
                    int(cf_cfg.get("num_layers", 1)), float(cf_cfg.get("dropout", 0.0)))
            else:
                from binarylm.sscf_unified import CausalRetrievalFusionHead
                cfh = CausalRetrievalFusionHead(int(cf_cfg.get("fin", 39)), int(cf_cfg.get("hid", 128)))
            cfh.load_state_dict(_normalize_state_dict_keys(cf_sd), strict=True)
            cfh.to(self.device).eval()
            for p in cfh.parameters():
                p.requires_grad_(False)
            self.cached_fusion_head = cfh
        oa_raw = self.external_config.get("online_adaptation")
        if oa_raw is None:
            oa_cfg = {"enabled": False}
        elif isinstance(oa_raw, dict):
            oa_cfg = dict(oa_raw)
            if "enabled" not in oa_cfg:
                oa_cfg["enabled"] = True
        else:
            oa_cfg = {"enabled": bool(oa_raw)}
        env_oa_cfg = os.environ.get("SSCF_ONLINE_ADAPT_CONFIG")
        if env_oa_cfg:
            try:
                _j = json.loads(env_oa_cfg)
                if isinstance(_j, dict):
                    oa_cfg.update(_j)
            except Exception:
                pass
        env_oa = os.environ.get("SSCF_ONLINE_ADAPT")
        if env_oa is not None:
            ev = env_oa.strip().lower()
            if ev in ("1", "true", "yes", "on"):
                oa_cfg["enabled"] = True
            elif ev in ("0", "false", "no", "off"):
                oa_cfg["enabled"] = False
        env_pbr = os.environ.get("SSCF_PER_BIT_ROUTER")
        if env_pbr is not None:
            ev = env_pbr.strip().lower()
            if ev in ("1", "true", "yes", "on"):
                self.external_config["router"]["per_bit_positions"] = True
            elif ev in ("0", "false", "no", "off"):
                self.external_config["router"]["per_bit_positions"] = False
        from binarylm.sscf_unified import (
            normalize_online_adaptation_config, normalize_context_router_config,
            normalize_expert_temperature_config, normalize_dynamic_eval_config,
            normalize_extra_router_views, normalize_backbone_stream_context_config)
        self.online_adaptation = normalize_online_adaptation_config(oa_cfg)
        rcfg = self.external_config.setdefault("router", {})
        # Context-bucket router (hierarchical per-bit + previous-byte-class)
        cr_raw = rcfg.get("context_buckets", False)
        env_cr = os.environ.get("SSCF_CONTEXT_ROUTER_CONFIG")
        if env_cr:
            try:
                j = json.loads(env_cr)
                if isinstance(j, dict):
                    cr_raw = dict(cr_raw, **j) if isinstance(cr_raw, dict) else dict(j)
            except Exception:
                pass
        env_cr_on = os.environ.get("SSCF_CONTEXT_ROUTER")
        if env_cr_on is not None:
            ev = env_cr_on.strip().lower()
            if ev in ("1", "true", "yes", "on"):
                cr_raw = dict(cr_raw, enabled=True) if isinstance(cr_raw, dict) else True
            elif ev in ("0", "false", "no", "off"):
                cr_raw = dict(cr_raw, enabled=False) if isinstance(cr_raw, dict) else False
        self.context_router = normalize_context_router_config(cr_raw)
        rcfg["context_buckets"] = self.context_router if self.context_router.get("enabled") else False
        # Online per-expert temperature/Platt calibration
        et_raw = rcfg.get("online_expert_temperature", False)
        env_et = os.environ.get("SSCF_EXPERT_TEMP_CONFIG")
        if env_et:
            try:
                j = json.loads(env_et)
                if isinstance(j, dict):
                    et_raw = dict(et_raw, **j) if isinstance(et_raw, dict) else dict(j)
            except Exception:
                pass
        env_et_on = os.environ.get("SSCF_EXPERT_TEMP")
        if env_et_on is not None:
            ev = env_et_on.strip().lower()
            if ev in ("1", "true", "yes", "on"):
                et_raw = dict(et_raw, enabled=True) if isinstance(et_raw, dict) else True
            elif ev in ("0", "false", "no", "off"):
                et_raw = dict(et_raw, enabled=False) if isinstance(et_raw, dict) else False
        self.expert_temperature = normalize_expert_temperature_config(et_raw)
        rcfg["online_expert_temperature"] = self.expert_temperature if self.expert_temperature.get("enabled") else False
        # Causal dynamic-evaluation of backbones (test-time SGD/AdamW)
        de_raw = self.external_config.get("dynamic_eval", False)
        env_de = os.environ.get("SSCF_DYNAMIC_EVAL_CONFIG")
        if env_de:
            try:
                j = json.loads(env_de)
                if isinstance(j, dict):
                    de_raw = dict(de_raw, **j) if isinstance(de_raw, dict) else dict(j)
            except Exception:
                pass
        env_de_on = os.environ.get("SSCF_DYNAMIC_EVAL")
        if env_de_on is not None:
            ev = env_de_on.strip().lower()
            if ev in ("1", "true", "yes", "on"):
                de_raw = dict(de_raw, enabled=True) if isinstance(de_raw, dict) else True
            elif ev in ("0", "false", "no", "off"):
                de_raw = dict(de_raw, enabled=False) if isinstance(de_raw, dict) else False
        self.dynamic_eval = normalize_dynamic_eval_config(de_raw)
        # Optional stream state carry across contiguous segments
        sc_raw = self.external_config.get("stream_state_carry", False)
        env_sc = os.environ.get("SSCF_STREAM_CARRY")
        if env_sc is not None:
            ev = env_sc.strip().lower()
            if ev in ("1", "true", "yes", "on"):
                sc_raw = True
            elif ev in ("0", "false", "no", "off"):
                sc_raw = False
        self.stream_state_carry = bool(sc_raw)
        # Optional extra inference-only router views (existing backbone weights)
        ev_raw = self.external_config.get("extra_router_views") or []
        env_ev = os.environ.get("SSCF_EXTRA_VIEWS")
        if env_ev:
            try:
                j = json.loads(env_ev)
                ev_raw = j
            except Exception:
                pass
        self.extra_router_views = normalize_extra_router_views(ev_raw)
        if self.extra_router_views:
            self.external_config["extra_router_views"] = self.extra_router_views
        bsc_raw = self.external_config.get("backbone_stream_context") or {}
        env_bsc = os.environ.get("SSCF_BACKBONE_CTX_CONFIG")
        if env_bsc:
            try:
                j = json.loads(env_bsc)
                if isinstance(j, dict):
                    bsc_raw = dict(bsc_raw, **j) if isinstance(bsc_raw, dict) else dict(j)
            except Exception:
                pass
        env_bsc_on = os.environ.get("SSCF_BACKBONE_CTX")
        if env_bsc_on is not None:
            ev = env_bsc_on.strip().lower()
            if ev in ("1", "true", "yes", "on"):
                bsc_raw = dict(bsc_raw, enabled=True) if isinstance(bsc_raw, dict) else True
            elif ev in ("0", "false", "no", "off"):
                bsc_raw = dict(bsc_raw, enabled=False) if isinstance(bsc_raw, dict) else False
        self.backbone_stream_context = normalize_backbone_stream_context_config(bsc_raw)
        self.external_config["backbone_stream_context"] = dict(self.backbone_stream_context)
        env_retr = os.environ.get("SSCF_EXTRA_RETRIEVAL_EXPERTS")
        extra_retr_names = [x.strip() for x in env_retr.split(",") if x.strip()] if env_retr else []
        if self.extra_router_views or extra_retr_names:
            experts_r = list(rcfg.get("experts") or [])
            priors_r = list(rcfg.get("priors") or []) if rcfg.get("priors") is not None else None
            for v in self.extra_router_views:
                vid = str(v["id"])
                if vid not in experts_r:
                    experts_r.append(vid)
                    if priors_r is not None:
                        priors_r.append(0.0)
            for vid in extra_retr_names:
                if vid not in experts_r:
                    experts_r.append(vid)
                    if priors_r is not None:
                        priors_r.append(0.0)
            rcfg["experts"] = experts_r
            if priors_r is not None:
                rcfg["priors"] = priors_r
        # Runtime self-extension plasticity/scratchpad overrides (existing params only)
        if self.self_extension is not None:
            se_rt = dict(self.external_config.get("self_extension_runtime") or {})
            env_se = os.environ.get("SSCF_EXT_OVERRIDE")
            if env_se:
                try:
                    j = json.loads(env_se)
                    if isinstance(j, dict):
                        se_rt.update(j)
                except Exception:
                    pass
            env_rs = os.environ.get("SSCF_EXT_REASONING_STEPS")
            if env_rs is not None:
                se_rt["reasoning_steps"] = int(env_rs)
            if "reasoning_steps" in se_rt:
                rs = max(0, min(8, int(se_rt["reasoning_steps"])))
                self.self_extension.reasoning_steps = rs
                self.self_extension.cfg["reasoning_steps"] = rs
            for k in ("fast_lr", "fast_decay", "fast_max_norm"):
                if k in se_rt:
                    val = float(se_rt[k])
                    setattr(self.self_extension.plasticity, k.replace("fast_", ""), val)
                    self.self_extension.cfg[k] = val
        if load_external:
            self.load_external_models()
        if verbose:
            print(f"SSCFUnifiedExternalByteSystem loaded on {self.device}; "
                  f"kernels={self._kernels[0]}; total_params={self.param_count()} "
                  f"(canonical={self.canonical_param_count()}, "
                  f"external={self.external_param_count()}); "
                  f"backbones_loaded={sorted(self._backbones)}", flush=True)

    # -------- parameter accounting --------
    def canonical_param_count(self):
        n = sum(p.numel() for p in self.base.parameters())
        n += sum(p.numel() for p in self.wiki_shared.parameters())
        n += sum(p.numel() for p in self.wiki_delta.parameters())
        n += int(self.m3_warm_w.size)
        return int(n)

    def external_param_count(self):
        total = 0
        backbones = getattr(self, "_backbones", {})
        for bid, bspec, views in _external_plan(self.external_config):
            loaded = backbones.get(bid)
            if loaded is not None:
                total += sum(p.numel() for p in loaded[1].parameters())
            else:
                total += int(bspec.get("params", views[0].get("params", 0) if views else 0))
        return int(total)

    def self_extension_param_count(self):
        return int(sum(p.numel() for p in self.self_extension.parameters())) if getattr(self, "self_extension", None) is not None else 0

    def portable_static_param_count(self):
        return int(sum(p.numel() for p in self.portable_static.parameters())) if getattr(self, "portable_static", None) is not None else 0

    def param_count(self):
        return int(self.canonical_param_count() + self.external_param_count() +
                   self.self_extension_param_count() + self.portable_static_param_count())

    def set_self_extension(self, ext):
        """Attach a SelfExtension (v6) to this unified system in memory."""
        if ext is None:
            self.self_extension = None
            self._self_extension_state = None
            return self
        ext.to(self.device).eval()
        self.self_extension = ext
        self._self_extension_state = None
        return self

    def reset_self_state(self):
        self._self_extension_state = None
        return self

    @torch.no_grad()
    def apply_self_extension(self, pred, extras, y, T_bytes):
        """Zero-init-safe v6 self-extension hook used by the unified bit-first path."""
        ext = getattr(self, "self_extension", None)
        if ext is None:
            return pred, {"self_enabled": False}
        from binarylm.sscf_self_v6 import pack_expert_bits_for_self
        rb, eb, yb = pack_expert_bits_for_self(extras, y, pred, int(T_bytes))
        rt = torch.from_numpy(rb).to(self.device)
        et = torch.from_numpy(eb).to(self.device)
        yt = torch.from_numpy(yb).to(self.device)
        st = self._self_extension_state if getattr(self, "carry_self_state", False) else None
        out, info = ext.forward_bits(rt, et, yt, state=st,
                                     use_persistent=not bool(getattr(self, "carry_self_state", False)))
        if getattr(self, "carry_self_state", False):
            self._self_extension_state = info["state"]
        pred_out = out[0].detach().cpu().numpy().reshape(-1).astype(np.float32)
        return pred_out, {
            "self_enabled": True,
            "gate": info["gate"],
            "self_model_loss": float(info["self_model_loss"].detach().cpu()),
            "meta_loss": float(info["meta_loss"].detach().cpu()),
        }

    # -------- causal contiguous-stream backbone context --------
    @staticmethod
    def _set_bytm_window_runtime(model, window):
        model.byte_decoder.window = int(window)
        for blk in model.byte_decoder.blocks:
            if hasattr(blk, "attn"):
                blk.attn.window = int(window)

    @torch.no_grad()
    def _bytelm_context_logits(self, model, windows, seq, P_bt, L_bt, full_align=False):
        """Bytelm logits with optional prefix patches and position-preserving local decode.

        Returns logits aligned to the T target bytes of the row (bytes 1..T-1 by
        default, or full bytes 0..T-1 with ``full_align=True`` using the causal
        prefix for byte 0 and the learned start-token prior when no prefix exists).
        """
        dev = seq.device
        p = int(getattr(model, "pool_factor", 4))
        bsz, length = seq.shape
        T = int(length) - int(P_bt)
        past = (length // p) * p
        if past > 0:
            emb = model.encode_patches(seq[:, :past])
            h_seq = model.patch_transformer(emb)
        else:
            h_seq = seq.new_zeros((bsz, 0, model.d_model), dtype=torch.float32)
        extra = 1 if length > past else 0
        cond_p = torch.zeros(bsz, past // p + extra, model.d_model, device=dev, dtype=h_seq.dtype)
        if extra:
            if h_seq.shape[1] > 0:
                cond_p[:, 1:1 + h_seq.shape[1], :] = h_seq
        elif cond_p.shape[1] > 1 and h_seq.shape[1] > 0:
            cond_p[:, 1:1 + h_seq.shape[1], :] = h_seq[:, :-1, :]
        cond_bytes = cond_p.repeat_interleave(p, dim=1)[:, :length]
        dec = model.byte_decoder
        out_map = {}
        for w in windows:
            self._set_bytm_window_runtime(model, w)
            if P_bt <= 0:
                out = dec.decode(cond_bytes, seq)
                if full_align:
                    out_map[int(w)] = out[:, :T, :].float().contiguous()
                else:
                    out_map[int(w)] = out[:, 1:T, :].float().contiguous()
                continue
            L = min(int(L_bt), int(P_bt))
            if L <= 0:
                out = dec.decode(cond_bytes, seq)
                if full_align:
                    out_map[int(w)] = out[:, P_bt:P_bt + T, :].float().contiguous()
                else:
                    out_map[int(w)] = out[:, P_bt + 1:P_bt + T, :].float().contiguous()
                continue
            dec_seq = seq[:, P_bt - L:]
            dec_cond = cond_bytes[:, P_bt - L:]
            old_pe = dec.pos.pe
            old_fwd = dec.pos.forward
            dloc = old_pe.shape[2]
            pos = torch.arange(-L, T, dtype=torch.float32, device=dev).unsqueeze(1)
            div = torch.exp(torch.arange(0, dloc, 2, dtype=torch.float32, device=dev) *
                            (-math.log(10000.0) / dloc))
            pe_new = torch.zeros(L + T, dloc, device=dev)
            pe_new[:, 0::2] = torch.sin(pos * div)
            pe_new[:, 1::2] = torch.cos(pos * div)
            dec.pos.pe = pe_new[None]
            dec.pos.forward = lambda x, start_pos=0, _p=dec.pos: x + _p.pe[:, start_pos:start_pos + x.size(1)]
            try:
                out = dec.decode(dec_cond, dec_seq.contiguous())
            finally:
                dec.pos.pe = old_pe
                dec.pos.forward = old_fwd
            if full_align:
                out_map[int(w)] = out[:, L:L + T, :].float().contiguous()
            else:
                out_map[int(w)] = out[:, L + 1:L + T, :].float().contiguous()
        return out_map

    @torch.no_grad()
    def stream_backbone_logits(self, segments, nt_views, bytm_views, static_window,
                               extra_views=None, prior_stream=None):
        """Strictly causal backbone logits with contiguous-stream prefix context.

        ``segments`` is [B,T] uint8 and represents B contiguous segments.  Row j
        may attend only to bytes from earlier rows (and optional ``prior_stream``
        bytes before row 0).  By default returns logits aligned to bytes
        ``seg[:, 1:]`` (length T-1).  With ``full_byte_alignment`` enabled it
        returns length-T logits aligned to all bytes ``seg[:, 0:]``: byte 0 of
        each row is predicted from the causal prefix when one exists (row 0 has
        no in-window prefix so its byte 0 uses the backbone prior/zero).
        """
        cfg = getattr(self, "backbone_stream_context", None) or {}
        full_align = bool(cfg.get("full_byte_alignment", False))
        if torch.is_tensor(segments):
            seg_np = segments.detach().cpu().numpy().astype(np.uint8)
        else:
            seg_np = np.asarray(segments, dtype=np.uint8)
        if seg_np.ndim != 2:
            raise ValueError("segments must be [B,T]")
        B, T = int(seg_np.shape[0]), int(seg_np.shape[1])
        prior = (np.asarray(prior_stream, dtype=np.uint8).reshape(-1)
                 if prior_stream is not None else np.zeros(0, dtype=np.uint8))
        flat = np.concatenate([prior, seg_np.reshape(-1)])
        base_off = int(prior.size)
        dev = self.device
        extra_views = list(extra_views or [])
        out_len = T if full_align else T - 1

        def prefix_for(j, P):
            if P <= 0:
                return None
            row_start = base_off + j * T
            return flat[row_start - P:row_start]

        def build_seq(j, P):
            pref = prefix_for(j, P)
            if pref is None:
                return seg_np[j]
            return np.concatenate([pref, seg_np[j]])

        def align_prefixed(logits, P, rows, T_rows):
            """Extract aligned logits from concatenated prefix+row forward output.

            ``logits`` has shape [K, P+T-1, 256] predicting concat bytes 1..P+T-1
            (teacher-forced next-byte logits for seq[:, :-1]).  Returns length
            T_rows (full align) or T_rows-1 logits per selected row.
            """
            out = [None] * len(rows)
            if full_align:
                if P > 0:
                    sl = logits[:, P - 1:P + T_rows - 1, :].float().contiguous()
                    for k, j in enumerate(rows):
                        out[k] = sl[k:k + 1]
                else:
                    sl = logits[:, :T_rows - 1, :].float().contiguous()
                    zero = torch.zeros((1, 1, 256), device=logits.device, dtype=torch.float32)
                    for k, j in enumerate(rows):
                        out[k] = torch.cat([zero, sl[k:k + 1]], dim=1)
            else:
                sl = logits[:, P:P + T_rows - 1, :].float().contiguous()
                for k, j in enumerate(rows):
                    out[k] = sl[k:k + 1]
            return out

        # canonical
        P_can_cfg = int(cfg.get("canonical", 0))
        if bool(cfg.get("canonical_state_carry", False)):
            state = None
            prefix_last = None
            if prior.size > 0:
                x_prior = torch.from_numpy(prior.astype(np.int64))[None].to(dev)
                if dev.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _bl, _hf, state = self.base.forward_hidden(x_prior, state=state, detach_state=True)
                        _lgp = _bl.float() + self.wiki_shared(_hf.float())[0] + self.wiki_delta(_hf.float())[0]
                else:
                    _bl, _hf, state = self.base.forward_hidden(x_prior, state=state, detach_state=True)
                    _lgp = _bl.float() + self.wiki_shared(_hf.float())[0] + self.wiki_delta(_hf.float())[0]
                prefix_last = _lgp[:, -1, :].float()
            can_rows = [None] * B
            for j in range(B):
                seq_t = torch.from_numpy(seg_np[j].astype(np.int64))[None].to(dev)
                if dev.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        bl, hf, state = self.base.forward_hidden(seq_t, state=state, detach_state=True)
                        lg = bl.float() + self.wiki_shared(hf.float())[0] + self.wiki_delta(hf.float())[0]
                else:
                    bl, hf, state = self.base.forward_hidden(seq_t, state=state, detach_state=True)
                    lg = bl.float() + self.wiki_shared(hf.float())[0] + self.wiki_delta(hf.float())[0]
                if full_align:
                    if j == 0:
                        first = prefix_last if prefix_last is not None else torch.zeros((1, 256), device=dev)
                    else:
                        first = prev_last
                    can_rows[j] = torch.cat([first[:, None, :], lg[:, :T - 1, :]], dim=1).float().contiguous()
                else:
                    can_rows[j] = lg[:, :T - 1, :].float().contiguous()
                prev_last = lg[:, -1, :].float()
        else:
            can_lens = [min(P_can_cfg, base_off + j * T) for j in range(B)]
            can_rows = [None] * B
            groups = {}
            for j, P in enumerate(can_lens):
                groups.setdefault(P, []).append(j)
            for P, rows in groups.items():
                seqs = np.stack([build_seq(j, P) for j in rows], 0)
                seq_t = torch.from_numpy(seqs.astype(np.int64)).to(dev)
                x_prev = seq_t[:, :-1]
                if dev.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        bl, hf, _ = self.base.forward_hidden(x_prev, detach_state=True)
                        lg = bl.float() + self.wiki_shared(hf.float())[0] + self.wiki_delta(hf.float())[0]
                else:
                    bl, hf, _ = self.base.forward_hidden(x_prev, detach_state=True)
                    lg = bl.float() + self.wiki_shared(hf.float())[0] + self.wiki_delta(hf.float())[0]
                aligned = align_prefixed(lg, P, rows, T)
                for k, j in enumerate(rows):
                    can_rows[j] = aligned[k]
        can_logits = torch.cat(can_rows, 0) if B > 0 else torch.zeros((0, out_len, 256), device=dev)

        # NoTokenLM views (configured + extra inference-only NT views)
        nt_model = self._backbones["notokenlm"][1]
        nt_view_list = [dict(v) for v in nt_views]
        extra_nt_views = [v for v in extra_views if str(v.get("kind")) == "notokenlm"]
        all_nt = nt_view_list + extra_nt_views
        P_nt_cfg = int(cfg.get("notokenlm", 0))
        nt_rows = {str(v["id"]): [None] * B for v in all_nt}
        mcfg = nt_model.config
        orig_theta = getattr(mcfg, "theta", None)
        orig_pml = getattr(mcfg, "patch_max_len", None)
        orig_lw = getattr(mcfg, "loc_window", None)
        nt_mods = list(nt_model.enc) + list(nt_model.dec)
        orig_wins = [getattr(m, "window", None) for m in nt_mods]
        full_nt = bool(cfg.get("notokenlm_full_stream", False))
        if full_nt:
            if flat.size < 2:
                raise ValueError("full NoTokenLM stream too short")
            x_full = torch.from_numpy(flat[:-1].astype(np.int64))[None].to(dev)
        else:
            nt_lens = [min(P_nt_cfg, base_off + j * T) for j in range(B)]
            groups = {}
            for j, P in enumerate(nt_lens):
                groups.setdefault(P, []).append(j)
            seqs_by_P = {}
            for P, rows in groups.items():
                seqs = np.stack([build_seq(j, P) for j in rows], 0)
                seqs_by_P[P] = torch.from_numpy(seqs.astype(np.int64)).to(dev)
        try:
            for v in all_nt:
                vid = str(v["id"])
                vv = dict(v)
                vv["kind"] = "notokenlm"
                self._apply_external_view(nt_model, vv)
                if full_nt:
                    if dev.type == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out = nt_model(input_ids=x_full).logits
                    else:
                        out = nt_model(input_ids=x_full).logits
                    full_logits = out.float()
                    for j in range(B):
                        rj = base_off + j * T
                        if full_align:
                            if rj > 0:
                                first = full_logits[:, rj - 1:rj, :]
                            else:
                                first = torch.zeros((1, 1, 256), device=dev, dtype=torch.float32)
                            rest = full_logits[:, rj:rj + T - 1, :]
                            nt_rows[vid][j] = torch.cat([first, rest], dim=1).contiguous()
                        else:
                            nt_rows[vid][j] = full_logits[:, rj:rj + T - 1, :].contiguous()
                else:
                    for P, rows in groups.items():
                        x_prev = seqs_by_P[P][:, :-1]
                        if dev.type == "cuda":
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                out = nt_model(input_ids=x_prev).logits
                        else:
                            out = nt_model(input_ids=x_prev).logits
                        aligned = align_prefixed(out.float(), P, rows, T)
                        for k, j in enumerate(rows):
                            nt_rows[vid][j] = aligned[k]
        finally:
            if orig_theta is not None:
                mcfg.theta = orig_theta
            if orig_pml is not None:
                mcfg.patch_max_len = orig_pml
            if orig_lw is not None:
                mcfg.loc_window = orig_lw
            for m, wv in zip(nt_mods, orig_wins):
                if wv is not None and hasattr(m, "window"):
                    m.window = wv
        all_nt_map = {vid: torch.cat(rows, 0) for vid, rows in nt_rows.items()}
        nt_lg_map = {str(v["id"]): all_nt_map[str(v["id"])] for v in nt_view_list}

        # bytelm views (configured + static + extra inference-only windows)
        by_model = self._backbones["bytelm"][1]
        extra_bt = [v for v in extra_views if str(v.get("kind")) == "bytelm_local64"]
        windows = set(int(v.get("local_window", static_window)) for v in bytm_views)
        windows.add(int(static_window))
        for v in extra_bt:
            windows.add(int(v.get("local_window", 64)))
        windows = sorted(windows)
        P_bt_cfg = int(cfg.get("bytelm", 0))
        L_bt_cfg = int(cfg.get("bytelm_local", 128))
        bt_lens = [min(P_bt_cfg, base_off + j * T) for j in range(B)]
        dual_rows = {int(w): [None] * B for w in windows}
        groups = {}
        for j, P in enumerate(bt_lens):
            groups.setdefault(P, []).append(j)
        for P, rows in groups.items():
            seqs = np.stack([build_seq(j, P) for j in rows], 0)
            seq_t = torch.from_numpy(seqs.astype(np.int64)).to(dev)
            if dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outs = self._bytelm_context_logits(by_model, windows, seq_t, P, min(L_bt_cfg, P), full_align=full_align)
            else:
                outs = self._bytelm_context_logits(by_model, windows, seq_t, P, min(L_bt_cfg, P), full_align=full_align)
            for w in windows:
                arr = outs[int(w)].float().contiguous()
                for k, j in enumerate(rows):
                    dual_rows[int(w)][j] = arr[k:k + 1]
        dual_all = {int(w): torch.cat(dual_rows[int(w)], 0) for w in windows}
        extra_lg_map = {str(v["id"]): all_nt_map[str(v["id"])] for v in extra_nt_views}
        for v in extra_bt:
            vid = str(v["id"])
            extra_lg_map[vid] = dual_all[int(v.get("local_window", 64))]
        return can_logits, nt_lg_map, dual_all, extra_lg_map

    # -------- canonical byte logits --------
    @torch.no_grad()
    def canonical_byte_logits_from_segment(self, segment_bytes):
        """Raw canonical base+wiki byte logits [T-1,256] aligned to seg[1:]."""
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        if T <= 1:
            return np.zeros((0, 256), dtype=np.float32)
        x = torch.from_numpy(seg.astype(np.int64))[None].to(self.device)
        if self.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                bl, hf, _ = self.base.forward_hidden(x[:, :-1])
        else:
            bl, hf, _ = self.base.forward_hidden(x[:, :-1])
        logits = (bl[0].float() + self.wiki_shared(hf.float())[0] + self.wiki_delta(hf.float())[0])
        return logits.detach().cpu().numpy().astype(np.float32)

    # -------- external model loading/download --------
    def _download(self, url, dest, label, min_size=1):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        if tmp.exists():
            tmp.unlink()
        print(f"EXTERNAL_DOWNLOAD_START {label} {url}", flush=True)
        t0 = time.monotonic()
        with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        if tmp.stat().st_size < min_size:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"downloaded {label} is unexpectedly small")
        os.replace(tmp, dest)
        print(f"EXTERNAL_DOWNLOAD_DONE {label} {dest.stat().st_size} sec={time.monotonic()-t0:.1f}",
              flush=True)
        return dest

    def _ensure_bytelm_repo(self, exp):
        repo = self.external_cache_dir / "bytelm_local64_repo"
        marker = repo / "src" / "lct" / "models" / "continuous_pool4.py"
        if marker.exists():
            return repo
        url = exp["repo_url"]
        tar_path = self.external_cache_dir / "bytelm_local64_main.tar.gz"
        self._download(url, tar_path, "bytelm_repo", min_size=1000)
        tmp_dir = self.external_cache_dir / "_bytelm_extract"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:*") as tf:
            tf.extractall(tmp_dir)
        candidates = [p for p in tmp_dir.iterdir() if p.is_dir()]
        if not candidates:
            raise RuntimeError("bytelm repo archive contained no directory")
        src_root = candidates[0]
        if repo.exists():
            shutil.rmtree(repo)
        shutil.move(str(src_root), str(repo))
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tar_path.unlink(missing_ok=True)
        if not marker.exists():
            raise RuntimeError("bytelm repo layout did not contain expected module")
        return repo

    def _ensure_bytelm_checkpoint(self, exp):
        path = self.external_cache_dir / "matched350m_local64.pt"
        want_sha = exp.get("checkpoint_sha256")
        if path.exists():
            if not want_sha or _sha256_file(path) == want_sha:
                return path
            raise ValueError(f"cached bytelm checkpoint SHA256 mismatch: {path}")
        self._download(exp["checkpoint_url"], path, "bytelm_checkpoint", min_size=4_000_000_000)
        if want_sha:
            got = _sha256_file(path)
            if got != want_sha:
                path.unlink(missing_ok=True)
                raise ValueError(f"bytelm checkpoint SHA256 mismatch: got {got}, want {want_sha}")
        return path

    def _resolve_weights_file(self, exp):
        name = exp.get("weights_file")
        if not name:
            return None
        p = Path(name)
        cands = [p] if p.is_absolute() else []
        if self.external_weights_dir is not None:
            cands.append(self.external_weights_dir / p)
        if self._checkpoint_file is not None:
            cands.append(self._checkpoint_file.parent / p)
        cands.append(self.external_cache_dir / p)
        for c in cands:
            if c.exists():
                if exp.get("weights_sha256"):
                    got = _sha256_file(c)
                    if got != exp["weights_sha256"]:
                        raise ValueError(f"external weights SHA256 mismatch for {c}: {got}")
                return c
        if exp.get("weights_url"):
            dest = self.external_cache_dir / p.name
            self._download(exp["weights_url"], dest, f"weights_{exp['id']}", min_size=1000)
            if exp.get("weights_sha256"):
                got = _sha256_file(dest)
                if got != exp["weights_sha256"]:
                    dest.unlink(missing_ok=True)
                    raise ValueError(f"external weights SHA256 mismatch for {dest}: {got}")
            return dest
        # bounded search under /kaggle/input (dataset mounts)
        root = Path("/kaggle/input")
        if root.is_dir():
            count = 0
            for dp, dns, fns in os.walk(root):
                if p.name in fns:
                    c = Path(dp) / p.name
                    if not exp.get("weights_sha256") or _sha256_file(c) == exp["weights_sha256"]:
                        return c
                count += 1
                if count > 512:
                    break
        raise FileNotFoundError(f"external weights file not found: {name}")

    def _load_notokenlm_model(self, exp):
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            exp["model_id"], trust_remote_code=True, torch_dtype=torch.float32)
        wpath = self._resolve_weights_file(exp)
        if wpath is not None:
            blob = torch.load(str(wpath), map_location="cpu", weights_only=False)
            sd = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
            model.load_state_dict(_normalize_state_dict_keys(sd), strict=True)
            print(f"EXTERNAL_WEIGHTS_LOADED notokenlm {wpath}", flush=True)
        model.to(self.device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def load_external_models(self):
        """Load each distinct external backbone once; views are internal overrides."""
        for bid, bspec, views in _external_plan(self.external_config):
            if bid in self._backbones:
                continue
            kind = bspec["kind"]
            if kind == "notokenlm":
                embedded = self._embedded_external_weights.get(bid)
                if embedded is not None:
                    try:
                        from binarylm.notokenlm_gen55_native import (
                            NoTokenGen55Config, NoTokenGen55ForCausalLM)
                    except ImportError:  # pragma: no cover
                        from notokenlm_gen55_native import (
                            NoTokenGen55Config, NoTokenGen55ForCausalLM)
                    mcfg = dict(bspec.get("model_config") or {})
                    model = NoTokenGen55ForCausalLM(NoTokenGen55Config(**mcfg))
                    model.load_state_dict(_normalize_state_dict_keys(embedded), strict=True)
                    model.to(self.device).eval()
                    for p in model.parameters():
                        p.requires_grad_(False)
                    print(f"BACKBONE_LOADED {bid} notokenlm (embedded single checkpoint)", flush=True)
                    loaded = ("notokenlm", model)
                else:
                    model = self._load_notokenlm_model(bspec)
                    loaded = ("notokenlm", model)
            elif kind == "bytelm_local64":
                try:
                    from binarylm.bytelm_local64_native import ContinuousPool4LM
                except ImportError:  # pragma: no cover
                    from bytelm_local64_native import ContinuousPool4LM
                model = ContinuousPool4LM(dict(bspec["model_config"]))
                embedded = self._embedded_external_weights.get(bid)
                if embedded is not None:
                    model.load_state_dict(_normalize_state_dict_keys(embedded), strict=True)
                    source = "embedded single checkpoint"
                else:
                    ckpt_path = self._ensure_bytelm_checkpoint(bspec)
                    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
                    sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
                    model.load_state_dict(_normalize_state_dict_keys(sd), strict=True)
                    del blob
                    if bspec.get("weights_file") or bspec.get("weights_url"):
                        wpath = self._resolve_weights_file(bspec)
                        scope = _apply_bytelm_weight_overlay(model, wpath, bspec)
                        print(f"EXTERNAL_WEIGHTS_LOADED bytelm {wpath} scope={scope}", flush=True)
                    source = "external base + overlay"
                print(f"BACKBONE_LOADED {bid} bytelm_local64 ({source})", flush=True)
                model.to(self.device).eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                loaded = ("bytelm_local64", model)
            else:  # pragma: no cover - validated earlier
                raise ValueError(f"unsupported external backbone kind: {kind}")
            self._backbones[bid] = loaded
        return self

    def _apply_external_view(self, model, exp):
        kind = exp["kind"]
        if kind == "notokenlm":
            cfg = model.config
            if "theta" in exp:
                cfg.theta = float(exp["theta"])
            if "patch_max_len" in exp:
                cfg.patch_max_len = int(exp["patch_max_len"])
            if "loc_window" in exp:
                lw = int(exp["loc_window"]); cfg.loc_window = lw
                for mod in list(model.enc) + list(model.dec):
                    if hasattr(mod, "window"):
                        mod.window = lw
        elif kind == "bytelm_local64":
            if "local_window" in exp:
                w = int(exp["local_window"])
                model.byte_decoder.window = w
                for blk in model.byte_decoder.blocks:
                    blk.attn.window = w

    # -------- external byte logits --------
    @torch.no_grad()
    def external_logits_for_segment(self, segment_bytes):
        """Return {view_id: [T-1,256] float32} aligned to seg[1:].

        Each underlying backbone is run once per view using its internal view
        override; no separate model object is instantiated per view.
        """
        if not self._backbones:
            self.load_external_models()
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        out = {}
        for bid, _bspec, views in _external_plan(self.external_config):
            kind, model = self._backbones[bid]
            for exp in views:
                vid = exp["id"]
                if T <= 1:
                    out[vid] = np.zeros((0, 256), dtype=np.float32)
                    continue
                self._apply_external_view(model, exp)
                if kind == "notokenlm":
                    ids = torch.from_numpy(seg[:-1].astype(np.int64))[None].to(self.device)
                    logits = model(input_ids=ids).logits[0].float()
                    out[vid] = logits.detach().cpu().numpy().astype(np.float32)
                elif kind == "bytelm_local64":
                    x = torch.from_numpy(seg.astype(np.int64))[None].to(self.device)
                    logits = model._byte_logits(x)[0].float()
                    # model logits[t] predicts seg[t]; canonical alignment starts at seg[1:].
                    out[vid] = logits[1:].detach().cpu().numpy().astype(np.float32)
                else:  # pragma: no cover
                    raise ValueError(kind)
        return out

    @torch.no_grad()
    def extra_router_logits_for_segment(self, segment_bytes):
        """Raw byte logits [T-1,256] for optional extra inference-only router views."""
        extra_views = getattr(self, "extra_router_views", None) or []
        if not extra_views:
            return {}
        if not self._backbones:
            self.load_external_models()
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        if T <= 1:
            return {str(v["id"]): np.zeros((0, 256), dtype=np.float32) for v in extra_views}
        out = {}
        for exp in extra_views:
            kind = exp["kind"]
            bid = "notokenlm" if kind == "notokenlm" else "bytelm"
            if bid not in self._backbones:
                self.load_external_models()
            bkind, model = self._backbones[bid]
            self._apply_external_view(model, exp)
            try:
                if kind == "notokenlm":
                    ids = torch.from_numpy(seg[:-1].astype(np.int64))[None].to(self.device)
                    logits = model(input_ids=ids).logits[0].float()
                else:
                    x = torch.from_numpy(seg.astype(np.int64))[None].to(self.device)
                    logits = model._byte_logits(x)[0].float()[1:]
            finally:
                self._restore_external_view(bid, bkind, model)
            out[str(exp["id"])] = logits.detach().cpu().numpy().astype(np.float32)
        return out

    # -------- bit fusion + router --------
    def compute_bits_and_pred(self, segment_bytes, X, y, zbase, rawn=None,
                              canonical_logits=None, external_logits=None):
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        y = np.ascontiguousarray(np.asarray(y, dtype=np.float32))
        if len(y) != T * 8:
            raise ValueError(f"expected {T * 8} bit labels for segment, got {len(y)}")
        if canonical_logits is None:
            canonical_logits = self.canonical_byte_logits_from_segment(seg)
        if external_logits is None:
            external_logits = self.external_logits_for_segment(seg)
        head = getattr(self, "bit_first_head", None)
        if head is None or head.cfg is not self.external_config:
            head = BitFirstSymbioticHead(self.external_config)
        # Bit-first pipeline: byte feeders -> conditional bit logits -> bit fusion -> bit router.
        canb, ext_bits = head.feeder_bits(seg, canonical_logits, external_logits)
        fusion_bits, fusion_default = head.fuse(canb, ext_bits)
        Xf = self._feature_matrix(X, rawn)
        if Xf.shape[0] != T * 8:
            raise ValueError(f"expected {T * 8} feature rows, got {Xf.shape[0]}")
        zbase = np.ascontiguousarray(np.asarray(zbase, dtype=np.float32))
        if zbase.shape != (T * 8,):
            raise ValueError(f"zbase shape mismatch: {zbase.shape}")
        st = (zbase + Xf @ self.m3_warm_w).astype(np.float32)
        router_names = self.external_config["router"]["experts"]
        online_bits = None
        if "online" in router_names:
            mask = np.ones(T * 8, dtype=np.float32)
            from binarylm.sscf_unified import online_mix_adapt
            online_bits = online_mix_adapt(Xf, y, zbase, mask, self.m3_warm_w, lr=self.online_lr)
        pred = head.route(st, fusion_bits, fusion_default, ext_bits, y,
                          base_bits=zbase, online_bits=online_bits)
        extras = {"static_warm": st, "fusion": fusion_default,
                  "fusion_experts": fusion_bits, "external_bits": ext_bits,
                  "canonical_bits": canb}
        if getattr(self, "self_extension", None) is not None:
            pred, self_info = self.apply_self_extension(pred, extras, y, T)
            extras["self_v6"] = self_info
        return pred, extras

    def _has_portable_static(self):
        return (getattr(self, "portable_static", None) is not None or
                getattr(self, "portable_static_view", None) is not None)

    def _restore_external_view(self, bid, kind, model):
        exp = next((dict(v) for v in external_view_specs(self.external_config)
                    if v.get("_backbone_id") == bid), None)
        if exp is not None:
            exp["kind"] = kind
            self._apply_external_view(model, exp)

    @torch.no_grad()
    def _portable_static_view_logits(self, seg_plus):
        """Raw byte logits for the next byte from a shared-backbone inference view."""
        cfg = self.portable_static_view
        bid = str(cfg.get("backbone_id", "bytelm"))
        if bid not in getattr(self, "_backbones", {}):
            self.load_external_models()
        kind, model = self._backbones[bid]
        if kind != "bytelm_local64":
            raise ValueError(f"portable_static bytelm_view requires bytelm_local64 backbone, got {kind}")
        self._apply_external_view(model, {"kind": kind, "local_window": int(cfg.get("local_window", 64))})
        try:
            x = torch.from_numpy(np.asarray(seg_plus, dtype=np.uint8).astype(np.int64))[None].to(self.device)
            logits = model._byte_logits(x)[0].float()
        finally:
            self._restore_external_view(bid, kind, model)
        return logits

    @torch.no_grad()
    def portable_static_bits_for_segment(self, segment_bytes, bit_temperature=None):
        """Conditional bit logits from the embedded/shared portable static expert, or None."""
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        if T <= 1:
            return np.zeros(T * 8, dtype=np.float32)
        temp = float(self.portable_static_config.get("bit_temperature", 1.0) if bit_temperature is None else bit_temperature)
        if getattr(self, "portable_static_view", None) is not None:
            logits = self._portable_static_view_logits(seg)[1:]
            probs = torch.softmax(temp * logits, dim=-1).cpu()
            return np.asarray(probs_to_bit_logits(probs, seg), dtype=np.float32).reshape(-1)
        if getattr(self, "portable_static", None) is None:
            return None
        x = torch.from_numpy(seg.astype(np.int64))[None].to(self.device)
        ps_kind = self.portable_static_config.get("kind", "canonical")
        if ps_kind == "bytelm_local64":
            logits = self.portable_static._byte_logits(x)[0].float()[1:]
            probs = torch.softmax(temp * logits, dim=-1).cpu()
        else:
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, _, _ = self.portable_static.forward_hidden(x[:, :-1])
            else:
                logits, _, _ = self.portable_static.forward_hidden(x[:, :-1])
            probs = torch.softmax(temp * logits[0].float(), dim=-1).cpu()
        return np.asarray(probs_to_bit_logits(probs, seg), dtype=np.float32).reshape(-1)

    @torch.no_grad()
    def apply_cached_fusion_head_torch(self, router_bits, slots_full, retrieval_pack, y_full,
                                       stream_carry=False, full_alignment=False):
        """Apply checkpointed cached-feature fusion head to router bits [B,T,8]."""
        if self.cached_fusion_head is None:
            return router_bits
        from binarylm.sscf_unified import CausalRetrievalFusionHead
        dev = router_bits.device
        ctx_bits_np, ctx_meta_np, word_bits_np, word_meta_np = retrieval_pack
        ctx_bits = [torch.as_tensor(ctx_bits_np[i], device=dev, dtype=torch.float32) for i in range(ctx_bits_np.shape[0])]
        word_bits = [torch.as_tensor(word_bits_np[i], device=dev, dtype=torch.float32) for i in range(word_bits_np.shape[0])]
        ctx_meta = torch.as_tensor(ctx_meta_np, device=dev, dtype=torch.int64)
        word_meta = torch.as_tensor(word_meta_np, device=dev, dtype=torch.int64)
        X = CausalRetrievalFusionHead.build_features(
            router_bits.float(), slots_full.float().to(dev), ctx_bits, ctx_meta,
            word_bits, word_meta, y_full.float().to(dev))
        B, T, _ = router_bits.shape
        if getattr(self.cached_fusion_head, "is_sequence_head", False):
            out_full = self.cached_fusion_head(
                X, router_bits.float(), y_full.float().to(dev), stream_carry=stream_carry)
            pred = router_bits.clone()
            if full_alignment:
                pred[:, :, :] = out_full.to(dtype=router_bits.dtype)
            else:
                pred[:, 1:, :] = out_full[:, 1:, :].to(dtype=router_bits.dtype)
            if getattr(self, "online_adaptation", {}).get("enabled", False):
                # Optional causal post-adaptation over raw features (zero-initialized residual).
                pass
            return pred
        pred = router_bits.clone()
        if getattr(self, "online_adaptation", {}).get("enabled", False):
            if stream_carry and B > 1:
                Xs = X.reshape(1, B * T, 8, X.shape[-1])
                rs = router_bits.float().reshape(1, B * T, 8)
                ys = y_full.float().to(dev).reshape(1, B * T, 8)
                out_full = self.cached_fusion_head.forward_online(
                    Xs, rs, ys, self.online_adaptation).reshape(B, T, 8)
            else:
                out_full = self.cached_fusion_head.forward_online(
                    X, router_bits.float(), y_full.float().to(dev), self.online_adaptation)
            if full_alignment:
                pred[:, :, :] = out_full.to(dtype=router_bits.dtype)
            else:
                pred[:, 1:, :] = out_full[:, 1:, :].to(dtype=router_bits.dtype)
        else:
            fin = self.cached_fusion_head.fin
            if full_alignment:
                xflat = X.reshape(-1, fin)
                rflat = router_bits.reshape(-1).float()
                out = self.cached_fusion_head(xflat, rflat).reshape(B, T, 8)
                pred[:, :, :] = out.to(dtype=router_bits.dtype)
            else:
                xflat = X[:, 1:, :, :].reshape(-1, fin)
                rflat = router_bits[:, 1:, :].reshape(-1).float()
                out = self.cached_fusion_head(xflat, rflat).reshape(B, T - 1, 8)
                pred[:, 1:, :] = out.to(dtype=router_bits.dtype)
        return pred

    def corpus_memory_bits_for_segments(self, segments):
        if self.corpus_memory is None:
            return None
        return self.corpus_memory.bits_for_segments(segments)

    def compute_portable_bits_and_pred(self, segment_bytes, y, canonical_logits=None,
                                       external_logits=None, static_warm_proxy="syn20",
                                       retrieval_bits=None):
        """M3-free portable v5/v6 inference path.

        Replaces the cached M3 ``static_warm`` expert with a reproducible fusion
        proxy (``syn20`` by default) in both the 15-expert set and the Bayesian
        tier router.  This matches the deployment-aligned bit-shard training
        representation and works on arbitrary byte chunks.
        """
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        y = np.ascontiguousarray(np.asarray(y, dtype=np.float32))
        if len(y) != T * 8:
            raise ValueError(f"expected {T * 8} bit labels for segment, got {len(y)}")
        if canonical_logits is None:
            canonical_logits = self.canonical_byte_logits_from_segment(seg)
        if external_logits is None:
            external_logits = self.external_logits_for_segment(seg)
        head = getattr(self, "bit_first_head", None)
        if head is None or head.cfg is not self.external_config:
            head = BitFirstSymbioticHead(self.external_config)
        canb, ext_bits = head.feeder_bits(seg, canonical_logits, external_logits)
        fusion_bits, fusion_default = head.fuse(canb, ext_bits)
        ps_bits = self.portable_static_bits_for_segment(seg)
        if ps_bits is not None:
            sw = ps_bits
            sw_source = "portable_static_backbone"
        elif static_warm_proxy in fusion_bits:
            sw = fusion_bits[static_warm_proxy]
            sw_source = "fusion_proxy:" + static_warm_proxy
        elif "syn20" in fusion_bits:
            sw = fusion_bits["syn20"]
            sw_source = "fusion_proxy:syn20"
        else:
            sw = fusion_default
            sw_source = "fusion_default"
        retrieval_pack = None
        router_experts = self.external_config.get("router", {}).get("experts", [])
        retr_names = [str(n) for n in router_experts if str(n).startswith("corpus_memory")]
        retrieval_arg = retrieval_bits
        if self.corpus_memory is not None:
            need_primary = ("corpus_memory" in retr_names) or (self.cached_fusion_head is not None)
            if need_primary:
                retrieval_pack = self.corpus_memory.scan([seg])
            if retr_names:
                if len(retr_names) == 1 and retr_names[0] == "corpus_memory" and retrieval_pack is None and retrieval_bits is not None:
                    retrieval_arg = retrieval_bits
                else:
                    rd = {}
                    for nm in retr_names:
                        if nm == "corpus_memory" and retrieval_pack is not None:
                            idx_a = self.corpus_memory.alphas.index(1.0) if 1.0 in self.corpus_memory.alphas else 0
                            arr = retrieval_pack[0][idx_a][0]
                        elif nm == "corpus_memory" and retrieval_bits is not None:
                            rd[nm] = np.ascontiguousarray(retrieval_bits, dtype=np.float32).reshape(-1)
                            continue
                        else:
                            arr = self.corpus_memory.router_expert_bits([seg], nm)[0]
                        rd[nm] = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
                    retrieval_arg = rd
        route_ext_bits = ext_bits
        if getattr(self, "extra_router_views", None):
            extra_logits = self.extra_router_logits_for_segment(seg)
            route_ext_bits = dict(ext_bits)
            for v in self.extra_router_views:
                vid = str(v["id"])
                arr = extra_logits.get(vid)
                if arr is None or len(arr) == 0:
                    continue
                temp = float(v.get("bit_temperature", 1.0))
                probs = torch.softmax(temp * torch.from_numpy(np.asarray(arr, dtype=np.float32)), -1)
                bits = probs_to_bit_logits(probs, seg)
                route_ext_bits[vid] = np.asarray(bits, dtype=np.float32).reshape(-1)
        pred = head.route(sw, fusion_bits, fusion_default, route_ext_bits, y,
                          base_bits=None, online_bits=None, retrieval_bits=retrieval_arg)
        extras = {"static_warm": sw, "fusion": fusion_default,
                  "fusion_experts": fusion_bits, "external_bits": ext_bits,
                  "canonical_bits": canb, "portable_static_warm_proxy": static_warm_proxy,
                  "portable_static_source": sw_source}
        if self.cached_fusion_head is not None and retrieval_pack is not None:
            T = len(seg)
            slots_np = [sw, canb] + [ext_bits[k] for k in sorted(ext_bits.keys())] + [fusion_bits[k] for k in sorted(fusion_bits.keys())]
            slots_full = np.stack([np.asarray(x, dtype=np.float32).reshape(T, 8) for x in slots_np], 0)[None]
            y_full = np.unpackbits(seg.astype(np.uint8)).astype(np.float32).reshape(1, T, 8)
            r_full = torch.from_numpy(pred.reshape(1, T, 8)).to(self.device)
            pred_t = self.apply_cached_fusion_head_torch(
                r_full, torch.from_numpy(slots_full).to(self.device), retrieval_pack,
                torch.from_numpy(y_full).to(self.device))
            pred = pred_t.detach().cpu().numpy().reshape(-1)
            extras["cached_fusion_applied"] = True
        if getattr(self, "self_extension", None) is not None:
            pred, self_info = self.apply_self_extension(pred, extras, y, T)
            extras["self_v6"] = self_info
        return pred, extras

    def score_segment_portable(self, segment_bytes, y, canonical_logits=None,
                               external_logits=None, static_warm_proxy="syn20",
                               retrieval_bits=None):
        pred, extras = self.compute_portable_bits_and_pred(
            segment_bytes, y, canonical_logits=canonical_logits,
            external_logits=external_logits, static_warm_proxy=static_warm_proxy,
            retrieval_bits=retrieval_bits)
        return {"bit_logits": pred, "bpb": bpb(pred, np.asarray(y, dtype=np.float32)),
                "extras": extras}

    @torch.no_grad()
    def _portable_base_next_probs(self, seq_bytes):
        """Next-byte probability distributions from all portable base experts."""
        seq = np.asarray(seq_bytes, dtype=np.uint8).reshape(-1)
        T = len(seq)
        if T < 1:
            raise ValueError("generation prompt must be non-empty")
        dev = self.device
        # Canonical base + wiki adapters: logits[t] predicts byte t+1.
        x = torch.from_numpy(seq.astype(np.int64))[None].to(dev)
        if dev.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                bl, hf, _ = self.base.forward_hidden(x)
                lg = (bl[0].float() + self.wiki_shared(hf.float())[0] + self.wiki_delta(hf.float())[0])
        else:
            bl, hf, _ = self.base.forward_hidden(x)
            lg = (bl[0].float() + self.wiki_shared(hf.float())[0] + self.wiki_delta(hf.float())[0])
        temp_can = float(self.external_config.get("canonical", {}).get("bit_temperature", 1.0))
        probs = {"canonical": torch.softmax(temp_can * lg[-1], dim=-1).cpu().numpy().astype(np.float64)}
        # External views: append a placeholder byte so the final logit row is the next-byte distribution.
        seq_plus = np.concatenate([seq, np.zeros(1, dtype=np.uint8)])
        view_temps = {e["id"]: float(e.get("bit_temperature", 1.0)) for e in external_view_specs(self.external_config)}
        ext_raw = self.external_logits_for_segment(seq_plus)
        for vid, arr in ext_raw.items():
            logits = torch.from_numpy(np.asarray(arr[-1], dtype=np.float32))
            probs[vid] = torch.softmax(view_temps.get(vid, 1.0) * logits, dim=-1).numpy().astype(np.float64)
        if self._has_portable_static():
            temp_ps = float(self.portable_static_config.get("bit_temperature", 1.0))
            if getattr(self, "portable_static_view", None) is not None:
                seq_plus_ps = np.concatenate([seq, np.zeros(1, dtype=np.uint8)])
                lg_last = self._portable_static_view_logits(seq_plus_ps)[-1]
                probs["__portable_static__"] = torch.softmax(temp_ps * lg_last, dim=-1).cpu().numpy().astype(np.float64)
            else:
                ps_kind = self.portable_static_config.get("kind", "canonical")
                if ps_kind == "bytelm_local64":
                    x_plus_ps = torch.from_numpy(np.concatenate([seq, np.zeros(1, dtype=np.uint8)]).astype(np.int64))[None].to(dev)
                    lg_last = self.portable_static._byte_logits(x_plus_ps)[0].float()[-1]
                    probs["__portable_static__"] = torch.softmax(temp_ps * lg_last, dim=-1).cpu().numpy().astype(np.float64)
                else:
                    if dev.type == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            lg_ps, _, _ = self.portable_static.forward_hidden(x)
                    else:
                        lg_ps, _, _ = self.portable_static.forward_hidden(x)
                    probs["__portable_static__"] = torch.softmax(temp_ps * lg_ps[0].float()[-1], dim=-1).cpu().numpy().astype(np.float64)
        return probs

    @staticmethod
    def _cond_bit_logit(probs_arr, prefix, bit):
        width = 1 << (8 - bit)
        lo = int(prefix) * width
        mid = lo + (width >> 1)
        hi = lo + width
        p = np.asarray(probs_arr, dtype=np.float64)
        m0 = float(p[lo:mid].sum()); m1 = float(p[mid:hi].sum())
        p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9)
        p1 = min(1.0 - 1e-7, max(1e-7, p1))
        return float(np.clip(math.log(p1 / (1.0 - p1)), -12.0, 12.0))

    @staticmethod
    def _norm_logweights(lw):
        lw = np.asarray(lw, dtype=np.float64)
        lw = lw - lw.max()
        lw = lw - math.log2(float(np.exp2(lw).sum()))
        return lw

    @torch.no_grad()
    def generate_portable(self, prompt, max_new_bytes=32, temperature=0.8, greedy=False,
                          seed=0, static_warm_proxy="syn20"):
        """Causal byte generation through the portable unified bit-fusion/router path.

        Uses all embedded backbones plus the embedded portable static expert (when
        present) or the configured fusion surrogate, with the same fusion,
        static-fusion and Bayesian bit-router configuration as scoring.
        """
        if isinstance(prompt, str):
            seq = bytearray(prompt.encode("utf-8"))
        else:
            seq = bytearray(bytes(prompt))
        if len(seq) == 0:
            raise ValueError("generation prompt must be non-empty")
        rng = np.random.default_rng(seed)
        cfg = self.external_config
        router = cfg["router"]
        route_names = list(router["experts"])
        E = len(route_names)
        priors = router.get("priors")
        lw = np.zeros(E, dtype=np.float64) if priors is None else np.asarray(priors, dtype=np.float64).copy()
        lw = self._norm_logweights(lw)
        alpha = float(router["alpha"]); gamma = float(router["gamma"])
        fusion_specs = _fusion_experts_from_config(cfg)
        static_fusion_specs = cfg.get("static_fusion_experts") or []
        for _ in range(int(max_new_bytes)):
            base_probs = self._portable_base_next_probs(np.frombuffer(bytes(seq), dtype=np.uint8))
            p_can = base_probs["canonical"]
            p_views = {k: v for k, v in base_probs.items() if k not in ("canonical", "__portable_static__")}
            p_ps = base_probs.get("__portable_static__")
            prefix = 0
            for b in range(8):
                canb = self._cond_bit_logit(p_can, prefix, b)
                ext_bits = {vid: self._cond_bit_logit(p, prefix, b) for vid, p in p_views.items()}
                fusion_bits = {}
                for fe in fusion_specs:
                    fb = float(fe.get("canonical_weight", 0.0)) * canb
                    for vid, w in (fe.get("external_weights") or {}).items():
                        if vid not in ext_bits:
                            raise ValueError(f"fusion expert {fe.get('name')} refers to missing view {vid}")
                        fb += float(w) * ext_bits[vid]
                    fusion_bits[str(fe.get("name", "wb"))] = fb
                fusion_default = fusion_bits.get("wb", next(iter(fusion_bits.values()), canb))
                if p_ps is not None:
                    sw = self._cond_bit_logit(p_ps, prefix, b)
                elif static_warm_proxy in fusion_bits:
                    sw = fusion_bits[static_warm_proxy]
                elif "syn20" in fusion_bits:
                    sw = fusion_bits["syn20"]
                else:
                    sw = fusion_default
                static_fusion_bits = {}
                for sfe in static_fusion_specs:
                    fb = float(sfe.get("static_weight", 0.0)) * sw
                    for tname, w in (sfe.get("terms") or {}).items():
                        if tname in ext_bits:
                            fb += float(w) * ext_bits[tname]
                        elif tname in fusion_bits:
                            fb += float(w) * fusion_bits[tname]
                        else:
                            raise ValueError(f"static fusion expert {sfe['name']} refers to missing expert {tname}")
                    static_fusion_bits[str(sfe["name"])] = fb
                zvals = []
                for name in route_names:
                    if name in ("static_warm", "st"):
                        zvals.append(sw)
                    elif name in static_fusion_bits:
                        zvals.append(static_fusion_bits[name])
                    elif name in ("fusion", "wb"):
                        zvals.append(fusion_bits.get("fusion", fusion_bits.get("wb", fusion_default)))
                    elif name in fusion_bits:
                        zvals.append(fusion_bits[name])
                    elif name in ext_bits:
                        zvals.append(ext_bits[name])
                    elif name == "base":
                        zvals.append(canb)
                    elif name in ("by", "byb") and "bytelm" in ext_bits:
                        zvals.append(ext_bits["bytelm"])
                    else:
                        raise ValueError(f"generation router expert unsupported: {name}")
                zvals = np.asarray(zvals, dtype=np.float64)
                pe = 1.0 / (1.0 + np.exp(-np.clip(zvals, -30.0, 30.0)))
                w = np.exp2(lw)
                pmix = float(np.dot(w, pe))
                pmix = min(1.0 - 1e-9, max(1e-9, pmix))
                bit_logit = math.log(pmix / (1.0 - pmix))
                if greedy or temperature <= 0:
                    bit = 1 if bit_logit > 0 else 0
                else:
                    p1 = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, bit_logit / float(temperature)))))
                    bit = 1 if rng.random() < p1 else 0
                lw = lw + alpha * np.log2(np.maximum(np.where(bit > 0, pe, 1.0 - pe), 1e-12))
                lw = self._norm_logweights(lw)
                if gamma < 1.0:
                    lw = self._norm_logweights(lw * gamma)
                prefix = (prefix << 1) | bit
            seq.append(int(prefix))
        return bytes(seq)

    def generate(self, prompt, **kwargs):
        """Portable generation entry point (single self-contained checkpoint)."""
        return self.generate_portable(prompt, **kwargs)

    def score_segment(self, segment_bytes, X, y, zbase, rawn=None, ex=None, rss=None,
                      canonical_logits=None, external_logits=None):
        pred, extras = self.compute_bits_and_pred(
            segment_bytes, X, y, zbase, rawn=rawn,
            canonical_logits=canonical_logits, external_logits=external_logits)
        return {"bit_logits": pred, "bpb": bpb(pred, np.asarray(y, dtype=np.float32)), "extras": extras}

    @torch.no_grad()
    def wiki_bit_logits_from_segment(self, segment_bytes, clip=12.0):
        """Canonical temp-scaled conditional-bit wiki expert (legacy-compatible hook)."""
        can_logits = self.canonical_byte_logits_from_segment(segment_bytes)
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        temp = float(self.external_config["canonical"]["bit_temperature"])
        bits = probs_to_bit_logits(
            torch.softmax(temp * torch.from_numpy(can_logits), -1), seg)
        return np.clip(bits, -clip, clip)

    def score_m2_bundle(self, m2_path, segment_bytes=None, prefixes=None,
                        canonical_logits_bundle=None, external_logits_bundle=None):
        """Score cached M3 features; use supplied logit bundles or run external models."""
        Z = np.load(m2_path, allow_pickle=False)
        if prefixes is None:
            prefixes = [k[:-len("__y")] for k in Z.files if k.endswith("__y")]
        out = {}
        for pref in prefixes:
            seg = segment_bytes[pref] if segment_bytes is not None and pref in segment_bytes else None
            if seg is None:
                raise ValueError(f"segment bytes required for prefix {pref}")
            X = np.asarray(Z[pref + "__X"], dtype=np.float32)
            rawn = np.asarray(Z[pref + "__rawn"], dtype=np.float32)
            y = np.asarray(Z[pref + "__y"], dtype=np.float32)
            zb = np.asarray(Z[pref + "__zbase"], dtype=np.float32)
            can_log = canonical_logits_bundle[pref] if canonical_logits_bundle is not None else None
            ext_log = external_logits_bundle[pref] if external_logits_bundle is not None else None
            res = self.score_segment(seg, X, y, zb, rawn=rawn,
                                     canonical_logits=can_log, external_logits=ext_log)
            out[pref] = float(res["bpb"])
        return out


def make_unified_external_checkpoint(source_unified_checkpoint, out_path,
                                     external_config=None, metrics=None, meta=None,
                                     base_checkpoint=None, embedded_external_state_dicts=None,
                                     self_extension_payload=None):
    """Pack canonical sscf-unified-v1 plus selected external-byte hybrid config.

    When ``base_checkpoint`` is given, its state dict is embedded in the
    checkpoint (single self-contained file).  When ``embedded_external_state_dicts``
    is given ({backbone_id: state_dict}), those weights are embedded under
    ``weights.external_state_dicts`` and loaded directly without external files.
    """
    base_ck = torch.load(source_unified_checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(base_ck, dict) or base_ck.get("format") != SSCFUnifiedSystem.FORMAT:
        raise ValueError("source_unified_checkpoint must be canonical sscf-unified-v1")
    cfg = json.loads(json.dumps(base_ck["config"]))
    ext_cfg = validate_external_hybrid_config(
        json.loads(json.dumps(external_config or DEFAULT_EXTERNAL_HYBRID_CONFIG)))
    cfg["name"] = ext_cfg.get("name", DEFAULT_EXTERNAL_HYBRID_CONFIG["name"])
    cfg["external_hybrid"] = ext_cfg
    weights = {}
    for k, v in base_ck["weights"].items():
        if torch.is_tensor(v):
            weights[k] = v.detach().cpu().clone()
        elif isinstance(v, dict):
            weights[k] = {kk: (vv.detach().cpu().clone() if torch.is_tensor(vv) else vv)
                          for kk, vv in v.items()}
        else:
            weights[k] = v
    if base_checkpoint is not None:
        payload = torch.load(str(base_checkpoint), map_location="cpu", weights_only=False)
        base_sd = payload["weights"] if isinstance(payload, dict) and "weights" in payload else payload
        weights["base_state_dict"] = {
            k: (v.detach().cpu().clone() if torch.is_tensor(v) else v)
            for k, v in base_sd.items()}
    if embedded_external_state_dicts:
        weights["external_state_dicts"] = {
            str(bid): {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v)
                       for k, v in sd.items()}
            for bid, sd in embedded_external_state_dicts.items()}
    se_params = 0
    if self_extension_payload is not None:
        weights["self_extension"] = self_extension_payload
        cfg["self_extension"] = json.loads(json.dumps(self_extension_payload.get("config", {})))
        sd = self_extension_payload.get("state_dict") or {}
        se_params = int(sum(v.numel() for k, v in sd.items()
                            if torch.is_tensor(v) and not str(k).startswith("persistent_")))
    canonical_params = 50_673_080
    external_params = 0
    for _bid, bspec, views in _external_plan(ext_cfg):
        external_params += int(bspec.get("params", views[0].get("params", 0) if views else 0))
    embedded = base_checkpoint is not None or bool(embedded_external_state_dicts)
    if embedded:
        note = ("single self-contained checkpoint: canonical base and fine-tuned external "
                "backbone state dicts are embedded; no external weights/repos/Hugging Face downloads at inference")
    else:
        note = "external weights are frozen upstream artifacts downloaded lazily, not stored in this checkpoint"
    ckpt = {
        "format": SSCFUnifiedExternalByteSystem.FORMAT,
        "config": cfg,
        "weights": weights,
        "meta": {
            "created_unix": int(time.time()),
            "source_unified_checkpoint": str(source_unified_checkpoint),
            "external_hybrid": ext_cfg,
            "parameter_accounting": {
                "canonical_unified": canonical_params,
                "external_byte_backbones": external_params,
                "self_extension_v6": int(se_params),
                "combined": canonical_params + external_params + int(se_params),
                "embedded_in_checkpoint": bool(embedded or self_extension_payload is not None),
                "note": note,
            },
            "metrics": metrics or {},
            **(meta or {}),
        },
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_path)
    return ckpt
