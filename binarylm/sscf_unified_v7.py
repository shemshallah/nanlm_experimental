"""Self-contained v7 unified checkpoint loader, exporter and portable scorer."""
from __future__ import annotations

import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


V7_FORMAT = "sscf-unified-external-byte-v7"
LN2 = math.log(2.0)

DEFAULT_NT_MODEL_CONFIG = {
    "d": 768, "n_block": 5, "pattern": ["R", "A", "R", "R"], "ffn": 1792,
    "head_dim": 64, "lora_decay": 64, "lora_a": 64, "lora_v": 64, "lora_g": 128,
    "attn_gate": True, "qk_norm": True, "attn_block": 192, "ln_scale": True,
    "d_loc": 256, "enc_blocks": ["conv", "conv", "attn"], "n_dec": 4,
    "loc_heads": 4, "loc_window": 32, "loc_block": 0, "conv_k": 4,
    "loc_ffn": 704, "pool_heads": 8, "dec_cross": False, "cross_k": 8,
    "hash_orders": [3, 4, 5, 6, 7, 8],
    "hash_rows": [103424] * 6, "hash_dim": 32, "seq_len": 4096,
    "max_patches": 1536, "patch_target": 6.0, "patch_max_len": 16,
    "patch_stride": 6, "chunk": 16, "ent_d": 256, "ent_layers": 8,
    "ent_ffn": 704, "ent_k": 4, "ent_precision": "high", "vocab": 257,
    "rosa": True, "deepembed": "byte", "de_rows": 65536, "de_dim": 64,
    "z_loss": 1e-5, "theta": 2.4163, "training_step": 95367,
}

DEFAULT_BYTM_MODEL_CONFIG = {
    "d_model": 1024, "n_heads": 16, "n_layers": 26, "ffn_mult": 4,
    "dropout": 0.0, "pool_factor": 4, "vocab_size": 256, "max_len": 2048,
    "pos_type": "rope", "local_window": 64,
}


def norm_sd(sd: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in sd.items():
        name = str(k)
        while True:
            if name.startswith("_orig_mod."):
                name = name[len("_orig_mod."):]; continue
            if name.startswith("module."):
                name = name[len("module."):]; continue
            break
        out[name] = v
    return out


def set_nt_view(model: nn.Module, view: Dict[str, Any]) -> None:
    cfg = model.config
    if "theta" in view:
        cfg.theta = float(view["theta"])
    if "patch_max_len" in view:
        cfg.patch_max_len = int(view["patch_max_len"])
    if "loc_window" in view:
        lw = int(view["loc_window"])
        cfg.loc_window = lw
        for mod in list(model.enc) + list(model.dec):
            if hasattr(mod, "window"):
                mod.window = lw


def set_bytm_window(model: nn.Module, window: int) -> None:
    model.byte_decoder.window = int(window)
    for blk in model.byte_decoder.blocks:
        if hasattr(blk, "attn"):
            blk.attn.window = int(window)


def bytm_dual_view_logits(model: nn.Module, x: torch.Tensor, windows: List[int]) -> Dict[int, torch.Tensor]:
    p = int(model.pool_factor)
    bsz, length = x.shape
    past = (length // p) * p
    emb = model.encode_patches(x[:, :past])
    h_seq = model.patch_transformer(emb)
    extra = 1 if length > past else 0
    cond_p = torch.zeros(bsz, past // p + extra, model.d_model, device=x.device, dtype=h_seq.dtype)
    if extra:
        cond_p[:, 1:, :] = h_seq
    elif cond_p.shape[1] > 1:
        cond_p[:, 1:, :] = h_seq[:, :-1, :]
    cond_bytes = cond_p.repeat_interleave(p, dim=1)[:, :length]
    outs: Dict[int, torch.Tensor] = {}
    for w in sorted(set(int(z) for z in windows)):
        set_bytm_window(model, w)
        outs[w] = model.byte_decoder.decode(cond_bytes, x)
    return outs


def default_v7_config(nt_model_config: Optional[Dict[str, Any]] = None,
                      bytm_model_config: Optional[Dict[str, Any]] = None,
                      tokenizer_dict: Optional[Dict[str, Any]] = None,
                      head_cfg: Optional[Dict[str, Any]] = None,
                      nt_views: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    nt_cfg = dict(nt_model_config or DEFAULT_NT_MODEL_CONFIG)
    by_cfg = dict(bytm_model_config or DEFAULT_BYTM_MODEL_CONFIG)
    if not nt_views:
        nt_views = [{"id": "notokenlm_ft24",
                     "theta": float(nt_cfg.get("theta", 2.4163)),
                     "patch_max_len": int(nt_cfg.get("patch_max_len", 16)),
                     "loc_window": int(nt_cfg.get("loc_window", 32))}]
    nt_views = [dict(v) for v in nt_views]
    for i, v in enumerate(nt_views):
        v.setdefault("id", f"notokenlm_{i}")
    n_exp = len(nt_views) + 2
    hcfg = default_v7_head_config(n_exp)
    if head_cfg:
        hcfg.update(head_cfg)
        hcfg["n_experts"] = n_exp
    return {
        "format": V7_FORMAT,
        "version": 7,
        "name": "SSCF Unified v7 tokenizer-aware causal fusion/router",
        "backbones": {
            "notokenlm": {
                "model_config": nt_cfg,
                "view": nt_views[0],
                "views": nt_views,
            },
            "bytelm": {
                "model_config": by_cfg,
                "views": {"bytelm56": 56, "static64": 64},
            },
        },
        "expert_order": [str(v["id"]) for v in nt_views] + ["bytelm56", "static64"],
        "head": hcfg,
        "tokenizer": tokenizer_dict,
    }


def build_v7_models_from_config(config: Dict[str, Any], device: str = "cuda"):
    from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
    from binarylm.bytelm_local64_native import ContinuousPool4LM
    bb = config["backbones"]
    nt_cfg = NoTokenGen55Config(**bb["notokenlm"]["model_config"])
    nt_model = NoTokenGen55ForCausalLM(nt_cfg)
    by_cfg = dict(bb["bytelm"]["model_config"])
    by_model = ContinuousPool4LM(by_cfg)
    head = TokenizerFusionHead(config.get("head") or default_v7_head_config(3))
    tok = StreamingSubwordTokenizer.from_dict(config["tokenizer"])
    nt_model.to(device); by_model.to(device); head.to(device)
    return nt_model, by_model, head, tok


class V7UnifiedSystem:
    """Unified v7 checkpoint container / portable scorer (single file)."""

    FORMAT = V7_FORMAT

    def __init__(self, checkpoint: Any, device: str = "auto", verbose: bool = False):
        raw = checkpoint if isinstance(checkpoint, dict) else torch.load(checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(raw, dict) or raw.get("format") != self.FORMAT:
            raise ValueError(f"unsupported v7 checkpoint: {raw.get('format') if isinstance(raw, dict) else type(raw)}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.raw = raw
        self.config = raw["config"]
        self.meta = raw.get("meta", {})
        self.checkpoint_path = str(checkpoint) if not isinstance(checkpoint, dict) else "<memory>"
        self.nt_model, self.byt_model, self.head, self.tokenizer = build_v7_models_from_config(self.config, str(self.device))
        w = raw["weights"]
        self.nt_model.load_state_dict(norm_sd(w["notokenlm"]), strict=True)
        self.byt_model.load_state_dict(norm_sd(w["bytelm"]), strict=True)
        missing, unexpected = self.head.load_state_dict(norm_sd(w["head"]), strict=False)
        if unexpected or (set(missing) - {"first_byte_logits"}):
            raise RuntimeError(f"v7 head state mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        self.head.set_gradient_checkpointing(False)
        self.nt_model.eval(); self.byt_model.eval(); self.head.eval()
        self.windows = self.config["backbones"]["bytelm"].get("views") or {"bytelm56": 56, "static64": 64}
        bb_nt = self.config["backbones"]["notokenlm"]
        raw_views = bb_nt.get("views")
        if raw_views:
            self.nt_views = [dict(v) for v in raw_views]
        elif bb_nt.get("view"):
            self.nt_views = [dict(bb_nt["view"])]
        else:
            self.nt_views = [{"theta": float(bb_nt.get("model_config", {}).get("theta", 2.4163))}]
        self.nt_view = dict(self.nt_views[0])
        self.expert_order = self.config.get("expert_order") or (
            [str(v.get("id", f"notokenlm_{i}")) for i, v in enumerate(self.nt_views)] + ["bytelm56", "static64"])
        if verbose:
            print(f"V7UnifiedSystem loaded on {self.device}; total_params={self.param_count()} "
                  f"(nt={sum(p.numel() for p in self.nt_model.parameters())}, "
                  f"bytelm={sum(p.numel() for p in self.byt_model.parameters())}, "
                  f"head={sum(p.numel() for p in self.head.parameters())})", flush=True)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.nt_model.parameters()) +
                   sum(p.numel() for p in self.byt_model.parameters()) +
                   sum(p.numel() for p in self.head.parameters()))

    def _expert_bits(self, seg: torch.Tensor) -> torch.Tensor:
        """Compute [B,E,L,8] expert bit logits for target bytes seg[:,1:]."""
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
        w56 = int(self.windows.get("bytelm56", 56))
        w64 = int(self.windows.get("static64", 64))
        windows = sorted(set([w56, w64]))
        if seg.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                dual = bytm_dual_view_logits(self.byt_model, seg, windows)
        else:
            dual = bytm_dual_view_logits(self.byt_model, seg, windows)
        n_nt = len(self.nt_views)
        bits.append(torch_logits_to_bit_logits(dual[w56][:, 1:], target, self.head.expert_temp(n_nt)))
        bits.append(torch_logits_to_bit_logits(dual[w64][:, 1:], target, self.head.expert_temp(n_nt + 1)))
        return torch.stack(bits, dim=1)

    def features_to_device(self, feats_np: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        return {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.int64)).to(self.device) for k, v in feats_np.items()}

    @torch.no_grad()
    def score_segments_np(self, segs_np: np.ndarray) -> Dict[str, Any]:
        """Score [B,T] uint8 segments; BPB excludes the first byte (no context)."""
        segs_np = np.asarray(segs_np, dtype=np.uint8)
        if segs_np.ndim != 2:
            raise ValueError("segs_np must be [B,T]")
        feats_np = self.tokenizer.encode_features(segs_np)
        feats = self.features_to_device(feats_np)
        seg = torch.from_numpy(segs_np.astype(np.int64)).to(self.device)
        expert_bits = self._expert_bits(seg)
        out = self.head(expert_bits, feats).float()
        B, T = seg.shape
        first_lg = self.head.first_byte_logits.view(1, 1, 256).expand(B, 1, 256)
        first_bits = torch_logits_to_bit_logits(first_lg, seg[:, :1], 1.0)
        full_out = torch.cat([first_bits, out], dim=1)              # [B,T,8]
        y_full = bytes_to_bits(seg)
        y = y_full[:, 1:]
        per = []
        for j in range(B):
            per.append(float(F.binary_cross_entropy_with_logits(full_out[j], y_full[j]).item() / LN2 * 8.0))
        return {"bpb": float(np.mean(per)), "segments": per,
                "expert_bpb": [float(F.binary_cross_entropy_with_logits(expert_bits[:, e], y).item() / LN2 * 8.0)
                               for e in range(expert_bits.shape[1])],
                "first_byte_bpb": float(F.binary_cross_entropy_with_logits(first_bits, y_full[:, :1]).item() / LN2 * 8.0)}

    @torch.no_grad()
    def score_segment_np(self, seg_np: np.ndarray) -> Dict[str, Any]:
        return self.score_segments_np(np.asarray(seg_np, dtype=np.uint8)[None, :])


def save_v7_checkpoint(path: str, config: Dict[str, Any], nt_model: nn.Module,
                       byt_model: nn.Module, head: nn.Module,
                       meta: Optional[Dict[str, Any]] = None) -> None:
    def sd_fp32(mod: nn.Module):
        return {k: v.detach().float().cpu().clone() for k, v in mod.state_dict().items()}
    # keep inference-ready config (gradient checkpointing off)
    cfg = copy.deepcopy(config)
    hcfg = cfg.setdefault("head", {})
    hcfg.update(head.cfg)
    hcfg["gradient_checkpointing"] = False
    ck = {
        "format": V7_FORMAT,
        "config": cfg,
        "weights": {
            "notokenlm": sd_fp32(nt_model),
            "bytelm": sd_fp32(byt_model),
            "head": sd_fp32(head),
        },
        "meta": dict(meta or {}),
    }
    out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, out)
