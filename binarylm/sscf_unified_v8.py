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
    """v8 config: one shared full bytelm backbone exposed through 4 fast window views.

    ``fast_cfg`` is accepted for API compatibility but not used; the slow
    NoTokenLM backbone is replaced by shared-weight bytelm decoder windows,
    avoiding both the slow NT cost and layer-pruning quality collapse.
    """
    byt_cfg = copy.deepcopy(byt_model_config)
    hcfg = default_v7_head_config(4)
    if head_cfg:
        hcfg.update(head_cfg)
        hcfg["n_experts"] = 4
    windows = [32, 44, 56, 64]
    return {
        "format": V8_FORMAT,
        "version": 8,
        "name": "SSCF Unified v8 fast shared-bytelm multi-view replacement",
        "backbones": {
            "bytelm": {"model_config": byt_cfg, "kind": "bytelm_local64"},
        },
        "experts": [
            {"id": f"bytwin{w}", "backbone": "bytelm", "local_window": w}
            for w in windows
        ],
        "expert_order": [f"bytwin{w}" for w in windows],
        "windows": windows,
        "head": hcfg,
        "tokenizer": tokenizer_dict,
    }


def build_v8_models_from_config(config: Dict[str, Any], device: str = "cuda"):
    from binarylm.bytelm_local64_native import ContinuousPool4LM
    byt_cfg = dict(config["backbones"]["bytelm"]["model_config"])
    byt = ContinuousPool4LM(byt_cfg)
    head = TokenizerFusionHead(config.get("head") or default_v7_head_config(4))
    tok = StreamingSubwordTokenizer.from_dict(config["tokenizer"])
    byt.to(device); head.to(device)
    return byt, head, tok


class V8UnifiedSystem:
    """Single-file v8 checkpoint loader and portable scorer (shared bytelm views)."""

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
        self.byt_model, self.head, self.tokenizer = build_v8_models_from_config(self.config, str(self.device))
        w = raw["weights"]
        self.byt_model.load_state_dict(norm_sd(w["bytelm"]), strict=True)
        missing, unexpected = self.head.load_state_dict(norm_sd(w["head"]), strict=False)
        if unexpected or (set(missing) - {"first_byte_logits"}):
            raise RuntimeError(f"v8 head state mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        self.byt_model.eval(); self.head.eval()
        self.windows = [int(x) for x in (self.config.get("windows") or [32, 44, 56, 64])]
        # Backward compatibility with first v8 fast-sliced checkpoint
        self.fast_model = None
        if "fast" in w:
            from binarylm.bytelm_local64_native import ContinuousPool4LM
            fcfg = dict(self.config["backbones"]["fast"]["model_config"])
            self.fast_model = ContinuousPool4LM(fcfg)
            self.fast_model.load_state_dict(norm_sd(w["fast"]), strict=True)
            self.fast_model.to(self.device).eval()
        if verbose:
            fparams = sum(p.numel() for p in self.fast_model.parameters()) if self.fast_model is not None else 0
            print(f"V8UnifiedSystem loaded on {self.device}; total_params={self.param_count()} "
                  f"(bytelm={sum(p.numel() for p in self.byt_model.parameters())}, "
                  f"fast={fparams}, head={sum(p.numel() for p in self.head.parameters())})", flush=True)

    def param_count(self) -> int:
        n = sum(p.numel() for p in self.byt_model.parameters()) + sum(p.numel() for p in self.head.parameters())
        if getattr(self, "fast_model", None) is not None:
            n += sum(p.numel() for p in self.fast_model.parameters())
        return int(n)

    def _expert_bits(self, seg: torch.Tensor) -> torch.Tensor:
        target = seg[:, 1:]
        ws = sorted(set(self.windows))
        if seg.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dview = bytm_dual_view_logits(self.byt_model, seg, ws)
        else:
            dview = bytm_dual_view_logits(self.byt_model, seg, ws)
        bits = [torch_logits_to_bit_logits(dview[w][:, 1:], target, self.head.expert_temp(i))
                for i, w in enumerate(self.windows)]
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


def save_v8_checkpoint(path: str, config: Dict[str, Any], fast_model: Optional[nn.Module],
                       byt_model: nn.Module, head: nn.Module,
                       meta: Optional[Dict[str, Any]] = None) -> None:
    def sd_fp32(mod: nn.Module):
        return {k: v.detach().float().cpu().clone() for k, v in mod.state_dict().items()}
    cfg = copy.deepcopy(config)
    hcfg = cfg.setdefault("head", {})
    hcfg.update(head.cfg)
    hcfg["gradient_checkpointing"] = False
    weights = {"bytelm": sd_fp32(byt_model), "head": sd_fp32(head)}
    if fast_model is not None:
        weights["fast"] = sd_fp32(fast_model)
    ck = {"format": V8_FORMAT, "config": cfg, "weights": weights, "meta": dict(meta or {})}
    out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, out)
