"""Unified Field-100M system: canonical M3/wiki stack + OctoField dense experts.

Checkpoint format ``sscf-unified-field100m-v1`` embeds the canonical unified
config/weights verbatim plus a list of warm-started dense field expert states.
The canonical 50M base and wiki experts remain frozen; each field expert
produces its own byte distribution from frozen lexical embeddings, and the
canonical frozen wiki experts are applied to that field's hidden state.  The
field byte probabilities are combined (probability or geometric mean selected
on train-only holdout) and converted to causal conditional-bit logits, which
replace the canonical wiki-bit expert inside the unchanged M3 Bayesian router.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

try:
    from binarylm.sscf_field100m import (
        DenseFieldExpert,
        extract_frozen_embeddings,
    )
    from binarylm.sscf_unified import (
        SSCFUnifiedSystem,
        byte_dist_to_bit_logits,
    )
except ImportError:  # pragma: no cover
    from sscf_field100m import DenseFieldExpert, extract_frozen_embeddings
    from sscf_unified import SSCFUnifiedSystem, byte_dist_to_bit_logits


class SSCFUnifiedField100MSystem(SSCFUnifiedSystem):
    FORMAT = "sscf-unified-field100m-v1"

    def __init__(self, checkpoint, base_checkpoint=None, device="auto", verbose=False):
        raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict) or raw.get("format") != self.FORMAT:
            raise ValueError(f"Unsupported checkpoint format: {raw.get('format') if isinstance(raw, dict) else type(raw)}")
        cfg_full = raw.get("config", {})
        weights_full = raw.get("weights", {})
        field_cfg = cfg_full.get("field")
        field_weights = weights_full.get("field_experts")
        if not field_cfg or not field_weights:
            raise ValueError("field 100m checkpoint requires config.field and weights.field_experts")
        canonical_cfg = {k: v for k, v in cfg_full.items() if k != "field"}
        canonical_weights = {k: v for k, v in weights_full.items() if k != "field_experts"}
        canonical = {
            "format": SSCFUnifiedSystem.FORMAT,
            "config": canonical_cfg,
            "weights": canonical_weights,
            "meta": raw.get("meta", {}),
        }
        super().__init__(canonical, base_checkpoint=base_checkpoint, device=device, verbose=False)
        self.field_config = dict(field_cfg)
        self.field_mode = str(self.field_config.get("ensemble_mode", "geom"))
        n = int(self.field_config.get("experts", len(field_weights)))
        chunk = int(self.field_config.get("chunk", 64))
        if len(field_weights) != n:
            raise ValueError("field expert count mismatch")
        experts = []
        for sd in field_weights:
            exp = DenseFieldExpert(chunk=chunk).to(self.device)
            exp.load_state_dict(sd, strict=True)
            exp.eval()
            for p in exp.parameters():
                p.requires_grad_(False)
            experts.append(exp)
        self.field_experts = torch.nn.ModuleList(experts)
        self.checkpoint_path = str(checkpoint)
        self.checkpoint_meta = raw.get("meta", {})
        if verbose:
            print(f"SSCFUnifiedField100MSystem loaded on {self.device}; total_params={self.param_count()} "
                  f"field_experts={len(self.field_experts)} mode={self.field_mode}", flush=True)

    def param_count(self):
        n = sum(p.numel() for p in self.base.parameters())
        n += sum(p.numel() for p in self.wiki_shared.parameters())
        n += sum(p.numel() for p in self.wiki_delta.parameters())
        n += int(self.m3_warm_w.size)
        n += sum(p.numel() for p in self.field_experts.parameters())
        return int(n)

    @torch.no_grad()
    def field_byte_probs(self, segment_bytes):
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        if T <= 1:
            return np.zeros((0, 256), dtype=np.float32)
        x = torch.from_numpy(seg.astype(np.int64))[None].to(self.device)
        inp = extract_frozen_embeddings(self.base, x[:, :-1])
        logits_list = []
        for exp in self.field_experts:
            logits, hf, _ = exp(inp)
            logits = logits + self.wiki_shared(hf) + self.wiki_delta(hf)
            logits_list.append(logits[0].float())
        if self.field_mode == "geom":
            logp = torch.stack([F.log_softmax(lg, dim=-1) for lg in logits_list], 0).mean(0)
            probs = F.softmax(logp, dim=-1)
        else:
            probs = torch.stack([F.softmax(lg, dim=-1) for lg in logits_list], 0).mean(0)
        return probs.cpu().numpy()

    @torch.no_grad()
    def wiki_bit_logits_from_segment(self, segment_bytes, clip=12.0, state=None):
        seg = np.asarray(segment_bytes, dtype=np.uint8).reshape(-1)
        T = len(seg)
        out = np.zeros(T * 8, dtype=np.float32)
        if T <= 1:
            return out
        probs = self.field_byte_probs(seg)
        for t in range(1, T):
            out[t * 8:(t + 1) * 8] = byte_dist_to_bit_logits(probs[t - 1], int(seg[t]), clip=8.0)
        return np.clip(out, -clip, clip)


def make_unified_field100m_checkpoint(
    field_experts_checkpoint,
    source_unified_checkpoint,
    out_path,
    ensemble_mode="geom",
    metrics=None,
    meta=None,
):
    """Combine canonical sscf-unified-v1 weights with OctoField expert states."""
    base_ck = torch.load(source_unified_checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(base_ck, dict) or base_ck.get("format") != SSCFUnifiedSystem.FORMAT:
        raise ValueError("source_unified_checkpoint must be a canonical sscf-unified-v1 checkpoint")
    fck = torch.load(field_experts_checkpoint, map_location="cpu", weights_only=False)
    states = fck.get("expert_states") if isinstance(fck, dict) else None
    if not isinstance(states, list) or not states:
        raise ValueError("field checkpoint lacks non-empty expert_states")
    cfg = json.loads(json.dumps(base_ck["config"]))
    cfg["name"] = "SSCF Unified Field-100M (canonical 50M + 9 warm dense field experts)"
    cfg["field"] = {
        "experts": len(states),
        "chunk": int(fck.get("config", {}).get("chunk", 64)),
        "ensemble_mode": str(ensemble_mode),
    }
    weights = {}
    for k, v in base_ck["weights"].items():
        if torch.is_tensor(v):
            weights[k] = v.detach().cpu().clone()
        elif isinstance(v, dict):
            weights[k] = {kk: vv.detach().cpu().clone() for kk, vv in v.items()}
        else:
            weights[k] = v
    weights["field_experts"] = [
        {k: v.detach().cpu().clone() for k, v in sd.items()} for sd in states
    ]
    expert_params = int(sum(v.numel() for sd in states for v in sd.values()))
    ckpt = {
        "format": SSCFUnifiedField100MSystem.FORMAT,
        "config": cfg,
        "weights": weights,
        "meta": {
            "created_unix": int(time.time()),
            "source_unified_checkpoint": str(source_unified_checkpoint),
            "field_experts_checkpoint": str(field_experts_checkpoint),
            "field_expert_parameters": expert_params,
            "field_experts": len(states),
            "ensemble_mode": str(ensemble_mode),
            "metrics": metrics or {},
            **(meta or {}),
        },
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_path)
    return ckpt
