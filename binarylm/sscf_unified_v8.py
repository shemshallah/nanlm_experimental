"""SSCF v8: budget-safe strong NoTokenLM expert + fast shared-bytelm views.

Reallocates the freed ~168.9M parameter budget back to the strong pretrained
NoTokenLM-Gen-5.5 backbone, while keeping the fast full-bytelm backbone with
shared memory-efficient multi-window views.  Experts:
    [notokenlm_ft24, notokenlm_ft20, bytwin56, static64]
Total params 570,919,317 <= original 570,927,620 budget.

Training can alternate the two NT theta views (one live NT view per step,
shared weights; inactive NT slot filled detached from active logits) to nearly
halve NT forward/backward cost without losing the second-view head slot.
Inference evaluates both NT views and both bytelm windows.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from binarylm.sscf_joint_diff import bytes_to_bits, torch_logits_to_bit_logits
from binarylm.sscf_v7 import (
    StreamingSubwordTokenizer,
    TokenizerFusionHead,
    default_v7_head_config,
)
from binarylm.sscf_unified_v7 import (
    DEFAULT_BYTM_MODEL_CONFIG,
    DEFAULT_NT_MODEL_CONFIG,
    bytm_dual_view_logits,
    norm_sd,
    set_nt_view,
)

V8_FORMAT = "sscf-unified-external-byte-v8"
LN2 = math.log(2.0)

DEFAULT_NT_VIEWS = [
    {"id": "notokenlm_ft24", "theta": 2.4163, "patch_max_len": 16, "loc_window": 32},
    {"id": "notokenlm_ft20", "theta": 2.0, "patch_max_len": 16, "loc_window": 32},
]


def default_v8_config(nt_model_config: Optional[Dict[str, Any]] = None,
                      byt_model_config: Optional[Dict[str, Any]] = None,
                      nt_views: Optional[List[Dict[str, Any]]] = None,
                      tokenizer_dict: Optional[Dict[str, Any]] = None,
                      head_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    nt_cfg = copy.deepcopy(nt_model_config or DEFAULT_NT_MODEL_CONFIG)
    by_cfg = copy.deepcopy(byt_model_config or DEFAULT_BYTM_MODEL_CONFIG)
    views = copy.deepcopy(nt_views or DEFAULT_NT_VIEWS)
    for i, v in enumerate(views):
        v.setdefault("id", f"notokenlm_{i}")
    hcfg = default_v7_head_config(4)
    if head_cfg:
        hcfg.update(head_cfg)
        hcfg["n_experts"] = 4
    return {
        "format": V8_FORMAT,
        "version": 8,
        "name": "SSCF Unified v8 strong NT + fast shared-bytelm views",
        "backbones": {
            "notokenlm": {"model_config": nt_cfg, "views": views, "kind": "notokenlm"},
            "bytelm": {"model_config": by_cfg, "windows": {"bytwin56": 56, "static64": 64},
                       "kind": "bytelm_local64"},
        },
        "experts": [
            {"id": str(views[0]["id"]), "backbone": "notokenlm", "view_index": 0},
            {"id": str(views[1]["id"]), "backbone": "notokenlm", "view_index": 1},
            {"id": "bytwin56", "backbone": "bytelm", "local_window": 56},
            {"id": "static64", "backbone": "bytelm", "local_window": 64},
        ],
        "expert_order": [str(v["id"]) for v in views[:2]] + ["bytwin56", "static64"],
        "head": hcfg,
        "tokenizer": tokenizer_dict,
    }


def build_v8_models_from_config(config: Dict[str, Any], device: str = "cuda"):
    from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
    from binarylm.bytelm_local64_native import ContinuousPool4LM
    bb = config["backbones"]
    nt_cfg = NoTokenGen55Config(**bb["notokenlm"]["model_config"])
    nt_model = NoTokenGen55ForCausalLM(nt_cfg)
    byt_cfg = dict(bb["bytelm"]["model_config"])
    byt_model = ContinuousPool4LM(byt_cfg)
    head = TokenizerFusionHead(config.get("head") or default_v7_head_config(4))
    tok = StreamingSubwordTokenizer.from_dict(config["tokenizer"])
    nt_model.to(device); byt_model.to(device); head.to(device)
    return nt_model, byt_model, head, tok


class V8UnifiedSystem:
    """Single-file v8 checkpoint loader and portable scorer."""

    FORMAT = V8_FORMAT

    def __init__(self, checkpoint: Any, device: str = "auto", verbose: bool = False):
        raw = checkpoint if isinstance(checkpoint, dict) else torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict) or raw.get("format") != self.FORMAT:
            raise ValueError(f"unsupported v8 checkpoint: {raw.get('format') if isinstance(raw, dict) else type(raw)}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.raw = raw
        self.config = raw["config"]
        self.meta = raw.get("meta", {})
        self.nt_model, self.byt_model, self.head, self.tokenizer = build_v8_models_from_config(self.config, str(self.device))
        w = raw["weights"]
        self.nt_model.load_state_dict(norm_sd(w["notokenlm"]), strict=True)
        self.byt_model.load_state_dict(norm_sd(w["bytelm"]), strict=True)
        missing, unexpected = self.head.load_state_dict(norm_sd(w["head"]), strict=False)
        if unexpected or (set(missing) - {"first_byte_logits"}):
            raise RuntimeError(f"v8 head state mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        self.nt_model.eval(); self.byt_model.eval(); self.head.eval()
        self.nt_views = [dict(v) for v in (self.config["backbones"]["notokenlm"].get("views") or DEFAULT_NT_VIEWS)]
        self.windows = {"bytwin56": 56, "static64": 64}
        if verbose:
            print(f"V8UnifiedSystem loaded on {self.device}; total_params={self.param_count()} "
                  f"(nt={sum(p.numel() for p in self.nt_model.parameters())}, "
                  f"bytelm={sum(p.numel() for p in self.byt_model.parameters())}, "
                  f"head={sum(p.numel() for p in self.head.parameters())})", flush=True)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.nt_model.parameters()) +
                   sum(p.numel() for p in self.byt_model.parameters()) +
                   sum(p.numel() for p in self.head.parameters()))

    def _expert_bits(self, seg: torch.Tensor) -> torch.Tensor:
        target = seg[:, 1:]
        bits = []
        for idx, view in enumerate(self.nt_views):
            set_nt_view(self.nt_model, view)
            if seg.is_cuda:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    nt_lg = self.nt_model(input_ids=seg[:, :-1]).logits
            else:
                nt_lg = self.nt_model(input_ids=seg[:, :-1]).logits
            bits.append(torch_logits_to_bit_logits(nt_lg, target, self.head.expert_temp(idx)))
        w56 = int(self.windows["bytwin56"]); w64 = int(self.windows["static64"])
        if seg.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dbyt = bytm_dual_view_logits(self.byt_model, seg, [w56, w64])
        else:
            dbyt = bytm_dual_view_logits(self.byt_model, seg, [w56, w64])
        bits.append(torch_logits_to_bit_logits(dbyt[w56][:, 1:], target, self.head.expert_temp(2)))
        bits.append(torch_logits_to_bit_logits(dbyt[w64][:, 1:], target, self.head.expert_temp(3)))
        return torch.stack(bits, dim=1)

    @torch.no_grad()
    def score_segments_np(self, segs_np: np.ndarray) -> Dict[str, Any]:
        segs_np = np.asarray(segs_np, dtype=np.uint8)
        if segs_np.ndim != 2:
            raise ValueError("segs_np must be [B,T]")
        feats_np = self.tokenizer.encode_features(segs_np)
        feats = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.int64)).to(self.device)
                 for k, v in feats_np.items()}
        seg = torch.from_numpy(segs_np.astype(np.int64)).to(self.device)
        expert_bits = self._expert_bits(seg)
        out = self.head(expert_bits, feats).float()
        B, T = seg.shape
        first_lg = self.head.first_byte_logits.view(1, 1, 256).expand(B, 1, 256)
        first_bits = torch_logits_to_bit_logits(first_lg, seg[:, :1], 1.0)
        full_out = torch.cat([first_bits, out], dim=1)
        y_full = bytes_to_bits(seg)
        y = y_full[:, 1:]
        per = [float(F.binary_cross_entropy_with_logits(full_out[j], y_full[j]).item() / LN2 * 8.0)
               for j in range(B)]
        ex_per = [float(F.binary_cross_entropy_with_logits(expert_bits[:, e].float(), y).item() / LN2 * 8.0)
                  for e in range(expert_bits.shape[1])]
        return {"bpb": float(np.mean(per)), "segments": per, "expert_bpb": ex_per,
                "first_byte_bpb": float(F.binary_cross_entropy_with_logits(first_bits, y_full[:, :1]).item() / LN2 * 8.0)}

    @torch.no_grad()
    def score_segment_np(self, seg_np: np.ndarray) -> Dict[str, Any]:
        return self.score_segments_np(np.asarray(seg_np, dtype=np.uint8)[None, :])


def save_v8_checkpoint(path: str, config: Dict[str, Any], nt_model: nn.Module,
                       byt_model: nn.Module, head: nn.Module,
                       meta: Optional[Dict[str, Any]] = None) -> None:
    def sd_fp32(mod: nn.Module):
        return {k: v.detach().float().cpu().clone() for k, v in mod.state_dict().items()}
    cfg = copy.deepcopy(config)
    hcfg = cfg.setdefault("head", {})
    hcfg.update(head.cfg)
    hcfg["gradient_checkpointing"] = False
    ck = {
        "format": V8_FORMAT,
        "config": cfg,
        "weights": {"notokenlm": sd_fp32(nt_model), "bytelm": sd_fp32(byt_model), "head": sd_fp32(head)},
        "meta": dict(meta or {}),
    }
    out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, out)
