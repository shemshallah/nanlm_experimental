"""SSCF v8: fast backbone replacement for NoTokenLM.

Replaces the slow NoTokenLM-Gen-5.5 expert (168.9M, ~1 s/step) with a fast
11-layer bytelm-style byte-patch transformer backbone (~162.4M) initialized by
layer-subsampling the existing pretrained 26-layer bytelm backbone.  Both the
fast and full bytelm backbones expose dual local-decoder views (window 56 and
64), so v8 keeps four expert slots:
    [fast56, fast64, bytelm56, static64]
and reuses the same tokenizer-aware causal fusion head + EMA KD objective.

Total params are ~564.4M, below the original 570.93M budget.
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    bytm_dual_view_logits,
    norm_sd,
    set_bytm_window,
)

V8_FORMAT = "sscf-unified-external-byte-v8"
LN2 = math.log(2.0)

# evenly spaced 11 of the 26 pretrained bytelm transformer layers
FAST_SRC_LAYERS_11 = [0, 3, 5, 8, 10, 13, 15, 18, 20, 23, 25]
FAST_N_LAYERS = 11


def default_fast_backbone_config(byt_model_config: Dict[str, Any], n_layers: int = FAST_N_LAYERS) -> Dict[str, Any]:
    cfg = copy.deepcopy(byt_model_config)
    cfg["n_layers"] = int(n_layers)
    return cfg


def slice_bytelm_state_to_fast(byt_sd: Dict[str, torch.Tensor], fast_cfg: Dict[str, Any],
                              src_layers: Optional[Sequence[int]] = None) -> Dict[str, torch.Tensor]:
    """Initialize a smaller n_layers bytelm-style model from a pretrained larger one.

    Non-block tensors (patch encoder, input/final norms, byte decoder) are copied
    directly; block stacks are populated with evenly spaced source layers.
    """
    n_layers = int(fast_cfg["n_layers"])
    if src_layers is None:
        import numpy as _np
        src_layers = [int(round(i * (25.0 / max(1, n_layers - 1)))) for i in range(n_layers)]
    src_layers = [int(x) for x in src_layers]
    if len(src_layers) != n_layers:
        raise ValueError(f"expected {n_layers} source layer indices, got {len(src_layers)}")
    out: Dict[str, torch.Tensor] = {}
    # infer expected keys from a tiny model instantiated by caller? caller validates keys later
    for k, v in byt_sd.items():
        if k.startswith("blocks."):
            parts = k.split(".", 2)
            if len(parts) < 3 or not parts[1].isdigit():
                continue
            dst_i = None
            # We need destination index mapping: caller passes source list in destination order,
            # so source layer -> destination index list. Handle in caller via helper below.
        else:
            out[k] = v
    # build block keys via explicit loop over source order
    # collect available block indices from source state dict
    block_indices = sorted({int(k.split(".")[1]) for k in byt_sd
                            if k.startswith("blocks.") and k.split(".")[1].isdigit()})
    if not block_indices:
        raise ValueError("bytm state_dict has no blocks.* keys")
    for dst_i, src_i in enumerate(src_layers):
        if src_i not in block_indices:
            raise ValueError(f"source block layer {src_i} missing from bytm state")
        prefix = f"blocks.{src_i}."
        for k, v in byt_sd.items():
            if k.startswith(prefix):
                out[f"blocks.{dst_i}." + k[len(prefix):]] = v
    return out


def load_fast_from_bytelm(byt_model: nn.Module, byt_sd: Dict[str, torch.Tensor],
                          fast_cfg: Dict[str, Any],
                          src_layers: Optional[Sequence[int]] = None):
    from binarylm.bytelm_local64_native import ContinuousPool4LM
    fast = ContinuousPool4LM(fast_cfg)
    sd = slice_bytelm_state_to_fast(norm_sd(byt_sd), fast_cfg, src_layers=src_layers)
    # filter to expected keys and verify shapes
    exp = fast.state_dict()
    missing = [k for k in exp if k not in sd]
    if missing:
        raise KeyError(f"fast backbone missing initialized keys: {missing[:8]}")
    load_sd = {}
    for k, v in exp.items():
        if k in sd:
            if tuple(sd[k].shape) != tuple(v.shape):
                raise ValueError(f"shape mismatch for {k}: src {tuple(sd[k].shape)} vs dst {tuple(v.shape)}")
            load_sd[k] = sd[k]
        else:
            # non-persistent buffer may be absent; keep initialized value
            load_sd[k] = v
    fast.load_state_dict(load_sd, strict=True)
    return fast


def default_v8_config(byt_model_config: Dict[str, Any],
                      fast_cfg: Optional[Dict[str, Any]] = None,
                      tokenizer_dict: Optional[Dict[str, Any]] = None,
                      head_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    byt_cfg = copy.deepcopy(byt_model_config)
    fast = copy.deepcopy(fast_cfg) if fast_cfg else default_fast_backbone_config(byt_cfg)
    hcfg = default_v7_head_config(4)
    if head_cfg:
        hcfg.update(head_cfg)
        hcfg["n_experts"] = 4
    return {
        "format": V8_FORMAT,
        "version": 8,
        "name": "SSCF Unified v8 fast-backbone replacement",
        "backbones": {
            "fast": {"model_config": fast, "src_layers": list(FAST_SRC_LAYERS_11),
                     "kind": "bytelm_local64"},
            "bytelm": {"model_config": byt_cfg, "kind": "bytelm_local64"},
        },
        "experts": [
            {"id": "fast56", "backbone": "fast", "local_window": 56},
            {"id": "fast64", "backbone": "fast", "local_window": 64},
            {"id": "bytelm56", "backbone": "bytelm", "local_window": 56},
            {"id": "static64", "backbone": "bytelm", "local_window": 64},
        ],
        "expert_order": ["fast56", "fast64", "bytelm56", "static64"],
        "head": hcfg,
        "tokenizer": tokenizer_dict,
    }


def build_v8_models_from_config(config: Dict[str, Any], device: str = "cuda"):
    from binarylm.bytelm_local64_native import ContinuousPool4LM
    fast_cfg = dict(config["backbones"]["fast"]["model_config"])
    byt_cfg = dict(config["backbones"]["bytelm"]["model_config"])
    fast = ContinuousPool4LM(fast_cfg)
    byt = ContinuousPool4LM(byt_cfg)
    head = TokenizerFusionHead(config.get("head") or default_v7_head_config(4))
    tok = StreamingSubwordTokenizer.from_dict(config["tokenizer"])
    fast.to(device); byt.to(device); head.to(device)
    return fast, byt, head, tok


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
        self.fast_model, self.byt_model, self.head, self.tokenizer = build_v8_models_from_config(self.config, str(self.device))
        w = raw["weights"]
        self.fast_model.load_state_dict(norm_sd(w["fast"]), strict=True)
        self.byt_model.load_state_dict(norm_sd(w["bytelm"]), strict=True)
        missing, unexpected = self.head.load_state_dict(norm_sd(w["head"]), strict=False)
        if unexpected or (set(missing) - {"first_byte_logits"}):
            raise RuntimeError(f"v8 head state mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        self.fast_model.eval(); self.byt_model.eval(); self.head.eval()
        self.windows = {"fast56": 56, "fast64": 64, "bytelm56": 56, "static64": 64}
        if verbose:
            print(f"V8UnifiedSystem loaded on {self.device}; total_params={self.param_count()} "
                  f"(fast={sum(p.numel() for p in self.fast_model.parameters())}, "
                  f"bytelm={sum(p.numel() for p in self.byt_model.parameters())}, "
                  f"head={sum(p.numel() for p in self.head.parameters())})", flush=True)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.fast_model.parameters()) +
                   sum(p.numel() for p in self.byt_model.parameters()) +
                   sum(p.numel() for p in self.head.parameters()))

    def _expert_bits(self, seg: torch.Tensor) -> torch.Tensor:
        target = seg[:, 1:]
        windows = sorted(set([int(w) for w in self.windows.values()]))
        if seg.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dfast = bytm_dual_view_logits(self.fast_model, seg, windows)
                dbyt = bytm_dual_view_logits(self.byt_model, seg, windows)
        else:
            dfast = bytm_dual_view_logits(self.fast_model, seg, windows)
            dbyt = bytm_dual_view_logits(self.byt_model, seg, windows)
        bits = [
            torch_logits_to_bit_logits(dfast[56][:, 1:], target, self.head.expert_temp(0)),
            torch_logits_to_bit_logits(dfast[64][:, 1:], target, self.head.expert_temp(1)),
            torch_logits_to_bit_logits(dbyt[56][:, 1:], target, self.head.expert_temp(2)),
            torch_logits_to_bit_logits(dbyt[64][:, 1:], target, self.head.expert_temp(3)),
        ]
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


def save_v8_checkpoint(path: str, config: Dict[str, Any], fast_model: nn.Module,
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
        "weights": {"fast": sd_fp32(fast_model), "bytelm": sd_fp32(byt_model), "head": sd_fp32(head)},
        "meta": dict(meta or {}),
    }
    out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, out)
