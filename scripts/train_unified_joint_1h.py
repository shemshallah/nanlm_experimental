#!/usr/bin/env python3
"""Unified symbiotic joint trainer for the single SSCF checkpoint.

One train-only pipeline, one final unified BPB objective, all layers trained
together in the single unified architecture (no transformer):

  * canonical HashContextStream50M_v3 (hash-context embeddings + GRU +
    causal delta-rule memory) + wiki shared/delta adapters
  * NoTokenLM-Gen-5.5 backbone (sampled theta view per step; shared weights)
  * bytelm-local64 backbone (shared patch transformer + local byte decoder)
  * causal corpus-memory retrieval features (non-parametric, frozen)
  * bit conversion / fusion / Bayesian router (JointBitHead)
  * cached retrieval fusion head (CausalRetrievalFusionHead)

Every step runs the same causal full-byte stream path used by evaluation,
builds causally pooled train-only retrieval features from the unified corpus
memory, computes one final bit BPB loss through the cached fusion head, and
backpropagates jointly into canonical/NoTokenLM/bytelm/JointBitHead/cached-head.
No separate backbone-only or head-only training runs are used.
Joint all-at-once GPU trainer for the single unified SSCF checkpoint.

One forward / backward / optimizer step updates every differentiable part of
one unified checkpoint together:

  * canonical SSCF base + wiki shared/delta adapters
  * NoTokenLM-Gen-5.5 backbone (sampled theta view per step; shared weights)
  * bytelm-local64 backbone (shared transformer, dual window-56/64 decoder views)
  * bit conversion + fusion + static fusion + Bayesian router (trainable head)
  * causal v6 self-extension (CUDA-graphed 256-byte window, full autograd link)

The resulting best/latest checkpoint is written in the original single-file
``sscf-unified-external-byte-v1`` format with the trained bit-head values
folded into config, so the existing portable inference/generation path uses
the trained architecture immediately after reload.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from binarylm.sscf_external_unified import (
    SSCFUnifiedExternalByteSystem,
    _fusion_experts_from_config,
    external_view_specs,
    validate_external_hybrid_config,
)
from binarylm.sscf_joint_diff import (
    JointBitHead,
    bayes_router_configured_torch,
    bayes_router_context_torch,
    bayes_router_torch,
    bytes_to_bits,
    online_expert_temperature_torch,
    torch_logits_to_bit_logits,
)
from binarylm.sscf_self_v6 import SelfExtension
from binarylm.sscf_unified import CausalCorpusMemory, CausalRetrievalFusionHead

LN2 = math.log(2.0)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def atomic_save(obj: Any, path: Path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj: Any, path: Path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Model forward helpers
# ---------------------------------------------------------------------------
def set_bytm_window(model: nn.Module, window: int) -> None:
    model.byte_decoder.window = int(window)
    for blk in model.byte_decoder.blocks:
        if hasattr(blk, "attn"):
            blk.attn.window = int(window)


def bytm_dual_view_logits(model: nn.Module, x: torch.Tensor, windows: List[int]) -> Dict[int, torch.Tensor]:
    """Run shared patch-transformer once, then decode once per local window."""
    p = int(model.pool_factor)
    bsz, length = x.shape
    past = (length // p) * p
    emb = model.encode_patches(x[:, :past])
    h_seq = model.patch_transformer(emb)
    extra = 1 if length > past else 0
    cond_p = torch.zeros(bsz, past // p + extra, model.d_model, device=x.device, dtype=h_seq.dtype)
    if extra:
        cond_p[:, 1:, :] = h_seq
    else:
        if cond_p.shape[1] > 1:
            cond_p[:, 1:, :] = h_seq[:, :-1, :]
    cond_bytes = cond_p.repeat_interleave(p, dim=1)[:, :length]
    outs: Dict[int, torch.Tensor] = {}
    for w in sorted(set(int(z) for z in windows)):
        set_bytm_window(model, w)
        outs[w] = model.byte_decoder.decode(cond_bytes, x)
    return outs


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


def canonical_logits(system: SSCFUnifiedExternalByteSystem, seg: torch.Tensor,
                     use_autocast: bool = True) -> torch.Tensor:
    x_prev = seg[:, :-1]
    ac = use_autocast and seg.is_cuda
    if ac:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bl, hf, _ = system.base.forward_hidden(x_prev, detach_state=True)
    else:
        bl, hf, _ = system.base.forward_hidden(x_prev, detach_state=True)
    hf32 = hf.float()
    with torch.amp.autocast("cuda", enabled=False):
        logits = bl.float() + system.wiki_shared(hf32)[0] + system.wiki_delta(hf32)[0]
    return logits


def nt_logits(model: nn.Module, view: Dict[str, Any], seg: torch.Tensor,
              use_autocast: bool = True) -> torch.Tensor:
    set_nt_view(model, view)
    x = seg[:, :-1]
    if use_autocast and seg.is_cuda:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x)
    else:
        out = model(input_ids=x)
    return out.logits


# ---------------------------------------------------------------------------
# CUDA-graphed self-extension helpers
# ---------------------------------------------------------------------------
class ExtTrainWrapper(nn.Module):
    def __init__(self, ext: SelfExtension):
        super().__init__()
        self.ext = ext
        self.aux_weight = float(ext.cfg.get("self_model_weight", 0.05))

    def forward(self, rb: torch.Tensor, eb: torch.Tensor, yb: torch.Tensor):
        out, info = self.ext.forward_bits(
            rb, eb, yb, use_persistent=False, materialize_scalars=False)
        aux = self.aux_weight * (info["self_model_loss"] + info["meta_loss"])
        return out, aux


class ExtEvalStatefulGraph:
    """Forward-only CUDA graph for stateful chunked extension evaluation."""

    def __init__(self, ext: SelfExtension, batch: int, n_experts: int,
                 chunk: int = 256, device: str = "cuda"):
        self.ext = ext
        self._was_training = bool(ext.training)
        self.batch = int(batch)
        self.n_experts = int(n_experts)
        self.chunk = int(chunk)
        self.device = torch.device(device)
        self.dtype = torch.float32
        self.rb = torch.zeros(batch, chunk, 8, device=self.device, dtype=self.dtype)
        self.eb = torch.zeros(batch, n_experts, chunk, 8, device=self.device, dtype=self.dtype)
        self.yb = torch.zeros(batch, chunk, 8, device=self.device, dtype=self.dtype)
        ext.eval()
        init = ext.initial_state(batch, self.device, self.dtype, use_persistent=True)
        self.state_in = {k: v.detach().clone() for k, v in init.items()}
        self.graph = None
        self.out = None
        self.state_out = None
        try:
            self._capture()
        finally:
            ext.train(self._was_training)

    def _run_eager(self):
        with torch.no_grad():
            return self.ext.forward_bits(
                self.rb, self.eb, self.yb, state=self.state_in,
                use_persistent=False, materialize_scalars=False)

    def _capture(self):
        # Warm up one eager pass on a side stream, then capture forward-only graph.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._run_eager()
            torch.cuda.synchronize()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad():
            with torch.cuda.graph(self.graph):
                out, info = self.ext.forward_bits(
                    self.rb, self.eb, self.yb, state=self.state_in,
                    use_persistent=False, materialize_scalars=False)
                self.out = out
                self.state_out = info["state"]

    @torch.no_grad()
    def run_full(self, rb_full: torch.Tensor, eb_full: torch.Tensor, y_full: torch.Tensor) -> torch.Tensor:
        """rb/eb/y shapes [B, ..., T_full, 8]; chunked stateful causal eval."""
        total_t = rb_full.shape[1]
        if eb_full.ndim != 4 or eb_full.shape[1] != self.n_experts:
            raise ValueError("expert bit shape mismatch for eval graph")
        init = self.ext.initial_state(self.batch, self.device, self.dtype, use_persistent=True)
        state = {k: v.detach().clone() for k, v in init.items()}
        outs = []
        pos = 0
        while pos < total_t:
            end = min(pos + self.chunk, total_t)
            n = end - pos
            self.rb[:, :n].copy_(rb_full[:, pos:end])
            self.eb[:, :, :n].copy_(eb_full[:, :, pos:end])
            self.yb[:, :n].copy_(y_full[:, pos:end])
            if n < self.chunk:
                self.rb[:, n:].zero_()
                self.eb[:, :, n:].zero_()
                self.yb[:, n:].zero_()
            for k in self.state_in:
                if k in state:
                    self.state_in[k].copy_(state[k])
            self.graph.replay()
            outs.append(self.out[:, :n].detach().clone())
            state = {k: v.detach().clone() for k, v in self.state_out.items()}
            pos = end
        return torch.cat(outs, dim=1)


    @torch.no_grad()
    def run_full_stream(self, rb_full: torch.Tensor, eb_full: torch.Tensor,
                        y_full: torch.Tensor) -> torch.Tensor:
        """Causal state carry across segments treated as one ordered stream.

        Segments are processed sequentially using row 0 of the fixed-batch
        extension graph; all extension state (self-state, episodic memory,
        associative memory, reliability, fast plasticity) carries across
        segment boundaries. Input shapes: [B_segments, ...], output [B_segments,T,8].
        """
        Bs, total_t, _ = rb_full.shape
        if eb_full.ndim != 4 or eb_full.shape[1] != self.n_experts:
            raise ValueError("expert bit shape mismatch for stream eval graph")
        if total_t % self.chunk != 0:
            raise ValueError("run_full_stream requires T divisible by extension graph chunk for exact state carry")
        init = self.ext.initial_state(self.batch, self.device, self.dtype, use_persistent=True)
        state = {k: v[0].detach().clone() for k, v in init.items()}
        seg_outs = []
        for j in range(Bs):
            outs = []
            pos = 0
            while pos < total_t:
                end = min(pos + self.chunk, total_t)
                n = end - pos
                self.rb.zero_(); self.eb.zero_(); self.yb.zero_()
                self.rb[0, :n].copy_(rb_full[j, pos:end])
                self.eb[0, :, :n].copy_(eb_full[j, :, pos:end])
                self.yb[0, :n].copy_(y_full[j, pos:end])
                for k in self.state_in:
                    if k in state:
                        self.state_in[k].copy_(state[k].unsqueeze(0).expand_as(self.state_in[k]))
                self.graph.replay()
                outs.append(self.out[0, :n].detach().clone())
                state = {k: v[0].detach().clone() for k, v in self.state_out.items()}
                pos = end
            seg_outs.append(torch.cat(outs, dim=0))
        return torch.stack(seg_outs, dim=0)


# ---------------------------------------------------------------------------
# Full unified eval (train-calib only, exact portable architecture)
# ---------------------------------------------------------------------------
def _byte_context_classes_seg_torch(seg_bytes: torch.Tensor) -> torch.Tensor:
    """Causal previous-byte class tensor [B,T] from segment byte ids [B,T]."""
    b = seg_bytes.long()
    cls = torch.full_like(b, 4)
    cls[(b == 32) | (b == 10) | (b == 13) | (b == 9)] = 0
    cls[(b >= 97) & (b <= 122)] = 1
    cls[(b >= 65) & (b <= 90)] = 2
    cls[(b >= 48) & (b <= 57)] = 3
    cls[b >= 128] = 5
    out = torch.zeros_like(b)
    if b.shape[1] > 1:
        out[:, 1:] = cls[:, :-1]
    return out


def _route_expert_bits_torch(system, head, z_bits_full, y_bits, seg_bits):
    """Apply optional online expert temperature + context/per-bit router."""
    N, E, T, _ = z_bits_full.shape
    et_cfg = getattr(system, "expert_temperature", None)
    if et_cfg and et_cfg.get("enabled"):
        z_bits_full = online_expert_temperature_torch(z_bits_full, y_bits, et_cfg)
    z_flat = z_bits_full.reshape(N, E, T * 8)
    y_flat = y_bits.reshape(N, T * 8).float()
    cr_cfg = getattr(system, "context_router", None)
    if cr_cfg and cr_cfg.get("enabled"):
        cc = _byte_context_classes_seg_torch(seg_bits)
        return bayes_router_context_torch(
            z_flat, y_flat, head.alpha(), head.gamma(), head.router_priors, cc, cr_cfg)
    per_bit = bool(system.external_config.get("router", {}).get("per_bit_positions", False))
    return bayes_router_configured_torch(
        z_flat, y_flat, head.alpha(), head.gamma(), head.router_priors,
        per_bit_positions=per_bit)


def _collect_dynamic_backbone_logits(system, seg_all, nt_views, bytm_views,
                                     static_window, cfg):
    """Causal blockwise test-time dynamic evaluation of selected backbones.

    Weights are reset to the checkpoint state for every segment, updated only
    after predicting each block from already-observed bytes, and optionally
    restored after evaluation. Returns full expert byte logits [B,T-1,256].
    """
    dev = seg_all.device
    seg_np = seg_all.detach().cpu().numpy()
    B, T = seg_np.shape
    windows = sorted(set([int(v.get("local_window", static_window)) for v in bytm_views] + [int(static_window)]))
    nt_model = system._backbones["notokenlm"][1]
    by_model = system._backbones["bytelm"][1]
    sel = set(cfg.get("modules") or ())
    param_groups = {}
    if "canonical" in sel:
        param_groups["canonical"] = (list(system.base.parameters()) +
                                     list(system.wiki_shared.parameters()) +
                                     list(system.wiki_delta.parameters()))
    if "notokenlm" in sel:
        ps = []
        for pn, p in nt_model.named_parameters():
            if cfg.get("freeze_patcher", True) and pn.startswith("patcher."):
                continue
            ps.append(p)
        param_groups["notokenlm"] = ps
    if "bytelm" in sel:
        param_groups["bytelm"] = list(by_model.parameters())
    selected = []
    seen = set()
    for ps in param_groups.values():
        for p in ps:
            if id(p) not in seen:
                seen.add(id(p)); selected.append(p)
    if not selected:
        return None
    modules_to_manage = [system.base, system.wiki_shared, system.wiki_delta, nt_model, by_model]
    prev_modes = {id(m): (m, m.training) for m in modules_to_manage}
    for m in modules_to_manage:
        m.train()
    orig_rg = {}
    for mod in modules_to_manage:
        for p in mod.parameters():
            orig_rg[p] = bool(p.requires_grad)
            p.requires_grad_(False)
    sel_ids = {id(p) for p in selected}
    for p in selected:
        p.requires_grad_(True)
    base_cpu = {id(p): p.detach().cpu().clone() for p in selected}
    lr = float(cfg.get("lr", 1e-4))
    wd = float(cfg.get("weight_decay", 0.0))
    block = max(2, int(cfg.get("block", 256)))
    steps = max(1, int(cfg.get("steps", 1)))
    max_gn = float(cfg.get("max_grad_norm", 1.0))
    loss_scale = float(cfg.get("loss_scale", 1.0))
    nt_sel = cfg.get("nt_views", "all")
    if isinstance(nt_sel, str):
        nt_sel_set = {str(v["id"]) for v in nt_views} if nt_sel.lower() == "all" else {nt_sel}
    else:
        nt_sel_set = {str(x) for x in nt_sel}
    can_list = []
    nt_lists = {str(v["id"]): [] for v in nt_views}
    dual_lists = {w: [] for w in windows}
    try:
        with torch.enable_grad():
            for j in range(B):
                with torch.no_grad():
                    for p in selected:
                        p.copy_(base_cpu[id(p)])
                params_opt = [p for p in selected if p.requires_grad]
                if cfg.get("optimizer", "sgd") == "adamw":
                    opt = torch.optim.AdamW(params_opt, lr=lr, weight_decay=wd, betas=(0.9, 0.95))
                else:
                    opt = torch.optim.SGD(params_opt, lr=lr, weight_decay=wd)
                full_can = torch.zeros((T - 1, 256), device=dev, dtype=torch.float32)
                full_nt = {str(v["id"]): torch.zeros((T - 1, 256), device=dev, dtype=torch.float32) for v in nt_views}
                full_dual = {w: torch.zeros((T - 1, 256), device=dev, dtype=torch.float32) for w in windows}
                a = 1
                while a < T:
                    b = min(T, a + block)
                    seg_batch = torch.from_numpy(seg_np[j:j + 1, :b].astype(np.int64)).to(dev)
                    sl = slice(a - 1, b - 1)
                    tgt_block = seg_batch[:, a:b].reshape(-1)
                    for step_i in range(steps):
                        opt.zero_grad(set_to_none=True)
                        can_lg = canonical_logits(system, seg_batch) if b > 1 else None
                        nt_lg_map = {str(v["id"]): nt_logits(nt_model, v, seg_batch) for v in nt_views}
                        if dev.type == "cuda":
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                dual_blk = bytm_dual_view_logits(by_model, seg_batch, windows)
                        else:
                            dual_blk = bytm_dual_view_logits(by_model, seg_batch, windows)
                        can_sl = can_lg[:, sl, :].float()
                        nt_sl = {k: lg[:, sl, :].float() for k, lg in nt_lg_map.items()}
                        dual_sl = {w: dual_blk[w][:, a:b, :].float() for w in windows}
                        if step_i == 0:
                            with torch.no_grad():
                                full_can[sl].copy_(can_sl[0].detach())
                                for k, lg in nt_sl.items():
                                    full_nt[k][sl].copy_(lg[0].detach())
                                for w, lg in dual_sl.items():
                                    full_dual[w][sl].copy_(lg[0].detach())
                        terms = []
                        if "canonical" in sel:
                            terms.append(F.cross_entropy(can_sl[0].reshape(-1, 256), tgt_block))
                        if "notokenlm" in sel:
                            for v in nt_views:
                                vid = str(v["id"])
                                if vid in nt_sel_set:
                                    terms.append(F.cross_entropy(nt_sl[vid][0].reshape(-1, 256), tgt_block))
                        if "bytelm" in sel:
                            for w in windows:
                                terms.append(F.cross_entropy(dual_sl[w][0].reshape(-1, 256), tgt_block))
                        if not terms:
                            break
                        loss = sum(terms) / float(len(terms)) * loss_scale
                        loss.backward()
                        if max_gn > 0:
                            torch.nn.utils.clip_grad_norm_(params_opt, max_gn)
                        opt.step()
                    a = b
                can_list.append(full_can)
                for k in nt_lists:
                    nt_lists[k].append(full_nt[k])
                for w in dual_lists:
                    dual_lists[w].append(full_dual[w])
    finally:
        with torch.no_grad():
            if cfg.get("restore_after", True):
                for p in selected:
                    p.copy_(base_cpu[id(p)])
        for p, rg in orig_rg.items():
            p.requires_grad_(rg)
        for _id, (m, mode) in prev_modes.items():
            m.train(mode)
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    can_all = torch.stack(can_list, 0)
    nt_all = {k: torch.stack(v, 0) for k, v in nt_lists.items()}
    dual_all = {w: torch.stack(v, 0) for w, v in dual_lists.items()}
    return can_all, nt_all, dual_all


@torch.no_grad()
def evaluate_unified(system: SSCFUnifiedExternalByteSystem, head: JointBitHead,
                     ext_eval: ExtEvalStatefulGraph, calib_seg: torch.Tensor,
                     nt_views: List[Dict[str, Any]], bytm_views: List[Dict[str, Any]],
                     static_window: int, ext_slots: int) -> Dict[str, Any]:
    was_training = {id(m): m.training for m in (system.base, system.wiki_shared, system.wiki_delta,
                     system._backbones["notokenlm"][1], system._backbones["bytelm"][1], system.self_extension)}
    for m in (system.base, system.wiki_shared, system.wiki_delta,
              system._backbones["notokenlm"][1], system._backbones["bytelm"][1], system.self_extension):
        m.eval()
    try:
        seg = calib_seg
        B, T = seg.shape
        L = T - 1
        y_full = bytes_to_bits(seg)

        dyn_cfg = getattr(system, "dynamic_eval", None)
        nt_model = system._backbones["notokenlm"][1]
        bytm_model = system._backbones["bytelm"][1]
        windows = sorted(set([int(v.get("local_window", static_window)) for v in bytm_views] + [int(static_window)]))
        extra_views = getattr(system, "extra_router_views", None) or []
        stream_cfg = getattr(system, "backbone_stream_context", None) or {}
        stream_enabled = bool(stream_cfg.get("enabled", False))
        stream_align = bool(stream_enabled and stream_cfg.get("full_byte_alignment", False))
        tgt = seg if stream_align else seg[:, 1:]
        dyn_out = None
        if dyn_cfg and dyn_cfg.get("enabled") and dyn_cfg.get("modules"):
            dyn_out = _collect_dynamic_backbone_logits(system, seg, nt_views, bytm_views, static_window, dyn_cfg)
        dual_aligned = False
        extra_stream_lgs = None
        if dyn_out is not None:
            can_logits, nt_lg_map, dual_all = dyn_out
            dual_aligned = True
        elif stream_enabled:
            can_logits, nt_lg_map, dual_all, extra_stream_lgs = system.stream_backbone_logits(
                seg, nt_views, bytm_views, static_window, extra_views=extra_views)
            dual_aligned = True
        else:
            can_logits = canonical_logits(system, seg)
            nt_lg_map = {str(v["id"]): nt_logits(nt_model, v, seg) for v in nt_views}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if seg.is_cuda else torch.no_grad():
                dual_all = bytm_dual_view_logits(bytm_model, seg, windows)

        canb = torch_logits_to_bit_logits(can_logits, tgt, float(head.temp("canonical")))
        ext_bits: Dict[str, torch.Tensor] = {}
        for v in nt_views:
            vid = str(v["id"])
            ext_bits[vid] = torch_logits_to_bit_logits(nt_lg_map[vid], tgt, float(head.temp(vid)))
        for v in bytm_views:
            vid = str(v["id"])
            w = int(v.get("local_window", static_window))
            lg_dual = dual_all[w] if dual_aligned else dual_all[w][:, 1:]
            ext_bits[vid] = torch_logits_to_bit_logits(lg_dual, tgt, float(head.temp(vid)))
        lg_static_dual = dual_all[int(static_window)] if dual_aligned else dual_all[int(static_window)][:, 1:]
        static_bits = torch_logits_to_bit_logits(lg_static_dual, tgt, float(head.temp("static")))

        router_ext_bits = dict(ext_bits)
        if extra_views:
            eo_rows = None
            if extra_stream_lgs is None:
                eo_rows = [system.extra_router_logits_for_segment(seg[j].detach().cpu().numpy()) for j in range(B)]
            for v in extra_views:
                vid = str(v["id"])
                if extra_stream_lgs is not None:
                    lg = extra_stream_lgs.get(vid)
                    if lg is None:
                        lg = torch.zeros((B, tgt.shape[1], 256), dtype=torch.float32, device=seg.device)
                    else:
                        lg = lg.to(seg.device)
                else:
                    rows_j = []
                    for j in range(B):
                        arr = eo_rows[j].get(vid)
                        if arr is None or len(arr) == 0:
                            rows_j.append(torch.zeros((tgt.shape[1], 256), dtype=torch.float32))
                        else:
                            rows_j.append(torch.from_numpy(np.asarray(arr, dtype=np.float32)))
                    lg = torch.stack(rows_j, 0).to(seg.device)
                temp = float(v.get("bit_temperature", 1.0))
                router_ext_bits[vid] = torch_logits_to_bit_logits(lg, tgt, temp)

        fusion_bits, fusion_default, static_fusion_bits = head.fusion_from_bits(canb, ext_bits, static_bits)
        retrieval_arg = None
        retrieval_pack = None
        cm_experts = system.external_config.get("router", {}).get("experts") or []
        retr_names = [str(n) for n in cm_experts if str(n).startswith("corpus_memory")]
        if system.corpus_memory is not None and (retr_names or system.cached_fusion_head is not None):
            calib_np = calib_seg.detach().cpu().numpy()
            stream_retr = bool(stream_cfg.get("full_stream_retrieval", False)) and stream_enabled and B > 1
            if stream_retr:
                retrieval_pack = system.corpus_memory.scan_stream(calib_np)
            else:
                retrieval_pack = system.corpus_memory.scan(calib_np)
            retr_slice = slice(None) if stream_align else slice(1, None)
            if retr_names:
                def _expert_bits_stream(nm):
                    if nm == "corpus_memory":
                        idx_a = system.corpus_memory.alphas.index(1.0) if 1.0 in system.corpus_memory.alphas else 0
                        return retrieval_pack[0][idx_a]
                    if stream_retr and nm == "corpus_memory_long":
                        bits, _ = system.corpus_memory.scan_long_stream(calib_np)
                        return bits
                    if stream_retr and nm == "corpus_memory_word_bigram":
                        bits, _ = system.corpus_memory.scan_word_bigram_stream(calib_np)
                        return bits[0]
                    return system.corpus_memory.router_expert_bits(calib_np, nm)
                if len(retr_names) == 1 and retr_names[0] == "corpus_memory":
                    rb_np = _expert_bits_stream("corpus_memory")
                    retrieval_arg = torch.from_numpy(np.asarray(rb_np[:, retr_slice, :], dtype=np.float32)).to(seg.device)
                else:
                    rd = {}
                    for nm in retr_names:
                        rb_np = _expert_bits_stream(nm)
                        rd[nm] = torch.from_numpy(np.asarray(rb_np[:, retr_slice, :], dtype=np.float32)).to(seg.device)
                    retrieval_arg = rd
        elif retr_names:
            raise RuntimeError("router uses corpus_memory but checkpoint has no enabled corpus_memory config")

        z = head.router_expert_stack(static_bits, fusion_bits, fusion_default,
                                     static_fusion_bits, router_ext_bits, canb,
                                     retrieval_bits=retrieval_arg)  # [B,E,T-1 or T,8]
        E = z.shape[1]
        z_bits_full = z if stream_align else F.pad(z, (0, 0, 1, 0))  # [B,E,T,8]
        if bool(getattr(system, "stream_state_carry", False)) and B > 1:
            z_stream = z_bits_full.permute(1, 0, 2, 3).reshape(1, E, B * T, 8)
            y_stream = y_full.reshape(1, B * T, 8)
            seg_stream = seg.reshape(1, B * T)
            r_stream = _route_expert_bits_torch(system, head, z_stream, y_stream, seg_stream)
            router_bits = r_stream.reshape(B, T, 8)
        else:
            r_flat = _route_expert_bits_torch(system, head, z_bits_full, y_full, seg)
            router_bits = r_flat.reshape(B, T, 8)

        slots = head.expert_slots_for_extension(static_bits, canb, ext_bits, fusion_bits)
        slots_full = slots if stream_align else F.pad(slots, (0, 0, 1, 0))  # [B,E_slot,T,8]

        def bpb_bits(pred: torch.Tensor, y: torch.Tensor) -> Tuple[float, List[float]]:
            per = []
            for j in range(pred.shape[0]):
                val = float(F.binary_cross_entropy_with_logits(pred[j].reshape(-1), y[j].reshape(-1)).item() / LN2 * 8.0)
                per.append(val)
            return float(np.mean(per)), per

        base_router_bpb = base_router_seg = None
        if system.cached_fusion_head is not None and retrieval_pack is not None:
            base_router_bpb, base_router_seg = bpb_bits(router_bits, y_full)
            router_bits = system.apply_cached_fusion_head_torch(
                router_bits, slots_full, retrieval_pack, y_full,
                stream_carry=bool(getattr(system, "stream_state_carry", False)),
                full_alignment=stream_align)
        if bool(getattr(system, "stream_state_carry", False)) and hasattr(ext_eval, "run_full_stream"):
            ext_pred = ext_eval.run_full_stream(router_bits.contiguous(), slots_full.contiguous(), y_full.contiguous())
        else:
            ext_pred = ext_eval.run_full(router_bits.contiguous(), slots_full.contiguous(), y_full.contiguous())

        r_mean, r_seg = bpb_bits(router_bits, y_full)
        e_mean, e_seg = bpb_bits(ext_pred, y_full)
        out = {
            "router_bpb": r_mean, "router_segments": r_seg,
            "extension_bpb": e_mean, "extension_segments": e_seg,
            "n_experts_router": int(E), "n_slots_ext": int(slots_full.shape[1]),
        }
        if base_router_bpb is not None:
            out["base_router_bpb"] = base_router_bpb
            out["base_router_segments"] = base_router_seg
        if dyn_cfg and dyn_cfg.get("enabled"):
            out["dynamic_eval_modules"] = list(dyn_cfg.get("modules") or ())
        if bool(getattr(system, "stream_state_carry", False)):
            out["stream_state_carry"] = True
        return out
    finally:
        for m in (system.base, system.wiki_shared, system.wiki_delta,
                  system._backbones["notokenlm"][1], system._backbones["bytelm"][1], system.self_extension):
            m.train()


# ---------------------------------------------------------------------------
# Checkpoint serialization (single unified file)
# ---------------------------------------------------------------------------
def build_updated_checkpoint(raw_template: Dict[str, Any],
                             system: SSCFUnifiedExternalByteSystem,
                             head: JointBitHead,
                             report_meta: Dict[str, Any]) -> Dict[str, Any]:
    ck = {
        "format": raw_template.get("format", "sscf-unified-external-byte-v1"),
        "config": copy.deepcopy(raw_template.get("config", {})),
        "weights": dict(raw_template.get("weights", {})),
        "meta": copy.deepcopy(raw_template.get("meta", {})),
    }
    patch = head.export_config_patch()
    ck["config"]["external_hybrid"] = validate_external_hybrid_config(patch["external_hybrid"])
    ps = dict(ck["config"].get("portable_static") or {})
    ps["bit_temperature"] = float(patch["portable_static"]["bit_temperature"])
    ck["config"]["portable_static"] = ps
    if system.self_extension is not None:
        ck["config"]["self_extension"] = copy.deepcopy(system.self_extension.cfg)

    w = dict(ck["weights"])
    def sd_fp32(mod: nn.Module):
        return {k: v.detach().float().cpu().clone() for k, v in mod.state_dict().items()}
    w["base_state_dict"] = sd_fp32(system.base)
    w["wiki_shared"] = sd_fp32(system.wiki_shared)
    w["wiki_delta_wiki"] = sd_fp32(system.wiki_delta)
    ext_sd = dict(w.get("external_state_dicts") or {})
    ext_sd["notokenlm"] = sd_fp32(system._backbones["notokenlm"][1])
    ext_sd["bytelm"] = sd_fp32(system._backbones["bytelm"][1])
    w["external_state_dicts"] = ext_sd
    if system.self_extension is not None:
        w["self_extension"] = system.self_extension.extension_payload()
    if getattr(system, "cached_fusion_head", None) is not None:
        w["cached_fusion_head"] = sd_fp32(system.cached_fusion_head)
        ext_cfg = dict(ck["config"].get("external_hybrid") or {})
        ext_cfg["cached_fusion_head"] = {"enabled": True, "fin": int(system.cached_fusion_head.fin),
                                          "hid": int(system.cached_fusion_head.hid)}
        ck["config"]["external_hybrid"] = ext_cfg
    ck["weights"] = w

    meta = dict(ck.get("meta", {}))
    meta["joint_training"] = report_meta
    meta["bit_head_trained"] = True
    meta["single_checkpoint"] = True
    ck["meta"] = meta
    return ck


# ---------------------------------------------------------------------------
# Data sampling
# ---------------------------------------------------------------------------
class CorpusSampler:
    def __init__(self, args):
        self.args = args
        self.wiki = np.memmap(args.wiki_train, mode="r", dtype=np.uint8)
        self.wiki_len = len(self.wiki)
        self.general = []
        weights = {"code_extra": 0.14, "code": 0.10, "openwebmath": 0.11, "finemath": 0.11,
                   "ultrachat": 0.07, "fineweb_edu": 0.07, "fineweb": 0.05}
        dw = str(getattr(args, "domain_weights", "") or "").strip()
        if dw:
            weights = {}
            for part in dw.split(","):
                if not part.strip():
                    continue
                name, val = part.split(":")
                weights[name.strip()] = float(val)
        for name, wt in weights.items():
            fp = Path(args.general_dir) / f"train_{name}.raw"
            if fp.exists():
                arr = np.memmap(fp, mode="r", dtype=np.uint8)
                if len(arr) >= args.seq + 1:
                    self.general.append((name, wt, arr))
        total_w = sum(x[1] for x in self.general)
        if total_w > 0 and args.wiki_weight < 1.0:
            scale = (1.0 - args.wiki_weight) / total_w
            self.general = [(n, wt * scale, a) for n, wt, a in self.general]
        else:
            self.general = [(n, 0.0, a) for n, _, a in self.general]
        self.cal_lo = int(args.cal_lo)
        self.cal_hi = int(args.cal_hi)
        self.holdout = int(args.holdout_bytes)
        self.rng = np.random.default_rng(int(args.seed))
        # pre-load calib segments only (from wiki train raw, protocol cal span)
        self.calib = np.stack([
            np.asarray(self.wiki[self.cal_lo + j * args.seq:self.cal_lo + (j + 1) * args.seq], dtype=np.uint8).copy()
            for j in range(4)
        ])

    def sample_one(self) -> Tuple[np.ndarray, int]:
        a = self.args
        use_gen = bool(self.general) and float(a.wiki_weight) < 1.0 and self.rng.random() >= float(a.wiki_weight)
        if use_gen:
            u = float(self.rng.random()); acc = 0.0; chosen = self.general[-1][2]
            for _, wt, arr in self.general:
                acc += wt
                if u <= acc:
                    chosen = arr; break
            off = int(self.rng.integers(0, max(1, len(chosen) - a.seq - 1)))
            return np.asarray(chosen[off:off + a.seq], dtype=np.uint8).copy(), 0
        while True:
            upper = self.wiki_len - self.holdout - a.seq - 1
            off = int(self.rng.integers(0, max(1, upper)))
            if off + a.seq <= self.cal_lo or off >= self.cal_hi:
                return np.asarray(self.wiki[off:off + a.seq], dtype=np.uint8).copy(), 1

    def sample_batch(self, batch: int) -> Tuple[torch.Tensor, List[int]]:
        rows = [self.sample_one() for _ in range(batch)]
        arr = np.stack([r[0] for r in rows]).astype(np.int64)
        return torch.from_numpy(arr), [r[1] for r in rows]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

CKPT = "/home/ubuntu/data/ckpt/sscf_unified_symbiotic_best/sscf_unified_external_byte_joint_best.pt"
WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"
GEN_DIR = "/home/ubuntu/data/general_train"
CAL_LO, CAL_HI = 17_500_000, 17_508_192
T = 2048
B = 4
HOLDOUT = 2_000_000



def nt_stream_active_logits(nt_model, view, seg_np, P_nt=1024, use_ckpt=True):
    """Differentiable full-byte aligned causal stream logits for one active NT view."""
    set_nt_view(nt_model, view)
    Bn, Tn = seg_np.shape
    flat = np.ascontiguousarray(seg_np.reshape(-1))
    out_rows = [None] * Bn
    groups = {}
    for j in range(Bn):
        P = min(int(P_nt), j * Tn)
        groups.setdefault(P, []).append(j)
    for P, rows in groups.items():
        seqs = []
        for j in rows:
            row = seg_np[j]
            if P > 0:
                pref = flat[j * Tn - P:j * Tn]
                seqs.append(np.concatenate([pref, row]))
            else:
                seqs.append(row)
        seq_t = torch.from_numpy(np.stack(seqs, 0).astype(np.int64)).cuda()
        x_prev = seq_t[:, :-1]
        if use_ckpt:
            def _f(inp):
                return nt_model(input_ids=inp).logits.float()
            out = torch.utils.checkpoint.checkpoint(_f, x_prev, use_reentrant=False)
        else:
            out = nt_model(input_ids=x_prev).logits.float()
        if P > 0:
            sl = out[:, P - 1:P + Tn - 1, :]
        else:
            zero = torch.zeros((len(rows), 1, 256), device=out.device, dtype=out.dtype)
            sl = torch.cat([zero, out[:, :Tn - 1, :]], dim=1)
        for k, j in enumerate(rows):
            out_rows[j] = sl[k:k + 1]
    return torch.cat(out_rows, 0)


def bytm_stream_active_logits(by_model, seg_np, window, P_bt=256, L_bt=128):
    """Differentiable full-byte aligned causal stream logits for one bytelm window."""
    set_bytm_window(by_model, window)
    p = int(by_model.pool_factor)
    Bn, Tn = seg_np.shape
    flat = np.ascontiguousarray(seg_np.reshape(-1))
    out_rows = [None] * Bn
    groups = {}
    for j in range(Bn):
        P = min(int(P_bt), j * Tn)
        groups.setdefault(P, []).append(j)
    dec = by_model.byte_decoder
    for P, rows in groups.items():
        seqs = []
        for j in rows:
            row = seg_np[j]
            if P > 0:
                pref = flat[j * Tn - P:j * Tn]
                seqs.append(np.concatenate([pref, row]))
            else:
                seqs.append(row)
        seq_t = torch.from_numpy(np.stack(seqs, 0).astype(np.int64)).cuda()
        bsz, length = seq_t.shape
        past = (length // p) * p
        emb = by_model.encode_patches(seq_t[:, :past])
        h_seq = by_model.patch_transformer(emb)
        extra = 1 if length > past else 0
        cond_p = torch.zeros(bsz, past // p + extra, by_model.d_model, device=seq_t.device, dtype=h_seq.dtype)
        if extra:
            if h_seq.shape[1] > 0:
                cond_p[:, 1:1 + h_seq.shape[1], :] = h_seq
        elif cond_p.shape[1] > 1 and h_seq.shape[1] > 0:
            cond_p[:, 1:1 + h_seq.shape[1], :] = h_seq[:, :-1, :]
        cond_bytes = cond_p.repeat_interleave(p, dim=1)[:, :length]
        L = min(int(L_bt), int(P))
        if P <= 0:
            out = dec.decode(cond_bytes, seq_t)  # [k,T,256] start-token prior at pos0
            aligned = out[:, :Tn, :].float()
        elif L <= 0:
            out = dec.decode(cond_bytes, seq_t)
            aligned = out[:, P:P + Tn, :].float()
        else:
            dec_seq = seq_t[:, P - L:]
            dec_cond = cond_bytes[:, P - L:]
            old_pe = dec.pos.pe
            old_fwd = dec.pos.forward
            dloc = old_pe.shape[2]
            pos = torch.arange(-L, Tn, dtype=torch.float32, device=seq_t.device).unsqueeze(1)
            div = torch.exp(torch.arange(0, dloc, 2, dtype=torch.float32, device=seq_t.device) *
                            (-math.log(10000.0) / dloc))
            pe_new = torch.zeros(L + Tn, dloc, device=seq_t.device)
            pe_new[:, 0::2] = torch.sin(pos * div)
            pe_new[:, 1::2] = torch.cos(pos * div)
            dec.pos.pe = pe_new[None]
            dec.pos.forward = lambda x, start_pos=0, _p=dec.pos: x + _p.pe[:, start_pos:start_pos + x.size(1)]
            try:
                out = dec.decode(dec_cond, dec_seq.contiguous())
            finally:
                dec.pos.pe = old_pe
                dec.pos.forward = old_fwd
            aligned = out[:, L:L + Tn, :].float()
        for k, j in enumerate(rows):
            out_rows[j] = aligned[k:k + 1]
    return torch.cat(out_rows, 0)


def canonical_stream_logits(system, seg):
    """Differentiable full-byte aligned causal stream logits for canonical."""
    Bn, Tn = seg.shape
    flat = seg.reshape(-1)
    x_prev = flat[:-1].unsqueeze(0)  # [1, B*T-1]
    bl, hf, _ = system.base.forward_hidden(x_prev, detach_state=True)
    hf32 = hf.float()
    with torch.amp.autocast("cuda", enabled=False):
        lg = bl.float() + system.wiki_shared(hf32)[0] + system.wiki_delta(hf32)[0]  # [1, B*T-1, 256]
    rows = [torch.cat([torch.zeros((1, 1, 256), device=lg.device, dtype=lg.dtype), lg[:, 0:Tn - 1, :]], dim=1)]
    for j in range(1, Bn):
        rows.append(lg[:, j * Tn - 1:j * Tn + Tn - 1, :])
    return torch.cat(rows, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=CKPT)
    ap.add_argument("--out-dir", default="/home/ubuntu/data/symbiotic_joint")
    ap.add_argument("--pool-groups", type=int, default=24)
    ap.add_argument("--wiki-groups", type=int, default=16)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--lr-canonical", type=float, default=2e-6)
    ap.add_argument("--lr-nt", type=float, default=1e-6)
    ap.add_argument("--lr-bytelm", type=float, default=1e-6)
    ap.add_argument("--lr-head", type=float, default=2e-5)
    ap.add_argument("--lr-cached", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=9401)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--nt-no-ckpt", action="store_true")
    ap.add_argument("--zeroed-corpus", default="/home/ubuntu/data/wiki_zeroed_symbiotic.raw")
    ap.add_argument("--skip-init-eval", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    raw_ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    system = SSCFUnifiedExternalByteSystem(raw_ck, device="cuda", verbose=True, load_external=True)
    cfg = system.external_config
    portable = dict(system.portable_static_config or {})
    head = JointBitHead(cfg, portable).cuda().train()
    cfh = system.cached_fusion_head
    if cfh is None:
        raise RuntimeError("checkpoint lacks cached fusion head")
    cfh.train()
    for p in cfh.parameters():
        p.requires_grad_(True)

    nt_model = system._backbones["notokenlm"][1]
    by_model = system._backbones["bytelm"][1]
    nts = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "notokenlm"]
    bytms = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "bytelm_local64"]
    extra_views = getattr(system, "extra_router_views", None) or []
    static_window = int(portable.get("local_window", 64))
    windows = sorted(set([int(v.get("local_window", static_window)) for v in bytms] + [int(static_window)]))

    # Trainable layers (self-extension gate stays 0; not part of final score path)
    for mod in (system.base, system.wiki_shared, system.wiki_delta, nt_model, by_model, head, cfh):
        mod.train()
        for p in mod.parameters():
            p.requires_grad_(True)
    for p in nt_model.patcher.parameters():
        p.requires_grad_(False); p.grad = None
    try:
        by_model.gradient_checkpointing = True
    except Exception:
        pass
    print("SYMBIOTIC_SETUP", json.dumps({
        "params_canonical": sum(p.numel() for p in list(system.base.parameters()) + list(system.wiki_shared.parameters()) + list(system.wiki_delta.parameters())),
        "params_nt": sum(p.numel() for p in nt_model.parameters() if p.requires_grad),
        "params_bytelm": sum(p.numel() for p in by_model.parameters() if p.requires_grad),
        "params_jointbithead": sum(p.numel() for p in head.parameters()),
        "params_cached_head": sum(p.numel() for p in cfh.parameters()),
        "nt_views": [v["id"] for v in nts],
        "windows": windows,
        "stream_ctx": getattr(system, "backbone_stream_context", {}),
    }), flush=True)

    # ---------------- build train-only pool + causal retrieval features ----------------
    raw_mm = np.memmap(WIKI, mode="r", dtype=np.uint8)
    rng = np.random.default_rng(a.seed)
    n_wiki = min(a.wiki_groups, a.pool_groups)
    n_gen = max(0, a.pool_groups - n_wiki)
    train_end = len(raw_mm) - HOLDOUT
    wiki_offsets = []
    while len(wiki_offsets) < n_wiki:
        s = int(rng.integers(0, max(1, train_end - B * T)))
        if s < CAL_HI and s + B * T > CAL_LO:
            continue
        if any(abs(s - o) < B * T for o in wiki_offsets):
            continue
        wiki_offsets.append(s)
    gen_files = sorted(Path(GEN_DIR).glob("*.raw"))
    gen_maps = [np.memmap(p, mode="r", dtype=np.uint8) for p in gen_files if p.stat().st_size > B * T]
    group_meta = []
    pool_groups = []
    for s in wiki_offsets:
        seg = np.stack([np.asarray(raw_mm[s + j * T:s + (j + 1) * T], dtype=np.uint8).copy() for j in range(B)])
        pool_groups.append(seg)
        group_meta.append({"kind": "wiki", "offset": s})
    for gi in range(n_gen):
        gm = gen_maps[int(rng.integers(0, len(gen_maps)))]
        s = int(rng.integers(0, max(1, len(gm) - B * T)))
        seg = np.stack([np.asarray(gm[s + j * T:s + (j + 1) * T], dtype=np.uint8).copy() for j in range(B)])
        pool_groups.append(seg)
        group_meta.append({"kind": "general", "offset": s})
    print("POOL_GROUPS", len(pool_groups), "wiki", n_wiki, "general", n_gen, flush=True)

    zp = Path(a.zeroed_corpus)
    if not zp.exists():
        print("COPY_ZEROED_CORPUS", zp, flush=True)
        shutil.copyfile(WIKI, zp)
    with open(zp, "r+b") as f:
        f.seek(CAL_LO); f.write(b"\x00" * (CAL_HI - CAL_LO))
        for g in group_meta:
            if g["kind"] == "wiki":
                f.seek(g["offset"]); f.write(b"\x00" * (B * T))
        f.flush()
    # Build causal retrieval pack for all pool groups in one clean-copy scan
    cmcfg = copy.deepcopy(cfg.get("corpus_memory") or {})
    cm_pool = CausalCorpusMemory(
        str(zp), orders=tuple(cmcfg.get("orders", (2, 4, 6, 8, 10, 12, 16))),
        alphas=tuple(cmcfg.get("alphas", (0.5, 1.0, 2.0))), word_K=int(cmcfg.get("word_K", 16)),
        word_betas=tuple(cmcfg.get("word_betas", (0.001, 0.02, 0.1))),
        exclude_span=(0, 0), holdout_bytes=HOLDOUT, cache_dir=None,
        extra_corpus_paths=None, long_orders=cmcfg.get("long_orders"),
        long_alpha=float(cmcfg.get("long_alpha", 0.05)),
        word_bigram_betas=cmcfg.get("word_bigram_betas"),
        adaptive_orders=cmcfg.get("adaptive_orders"), adaptive_alphas=cmcfg.get("adaptive_alphas"),
        v2_orders=cmcfg.get("v2_orders"), v2_ctx_alphas=cmcfg.get("v2_ctx_alphas"),
        v2_word_models=cmcfg.get("v2_word_models"),
        retrieval_v2=bool(cmcfg.get("retrieval_v2", cmcfg.get("v2", False))),
        rag_channels=int(cmcfg.get("rag_channels", 0)), rag_chunk=int(cmcfg.get("rag_chunk", 64)),
        rag_win=int(cmcfg.get("rag_win", 512)), rag_topk=int(cmcfg.get("rag_topk", 8)),
        rag_neg_word=float(cmcfg.get("rag_neg_word", 4.0)),
        rag_group_rows=int(cmcfg.get("rag_group_rows", 4)))
    all_rows = np.concatenate(pool_groups, axis=0)  # [G*B, T]
    t_pool = time.monotonic()
    pack_all = cm_pool.scan(all_rows, use_cache=False)
    print("POOL_RETRIEVAL_READY", "sec", round(time.monotonic() - t_pool, 1),
          "ctx", pack_all[0].shape, "word", pack_all[2].shape, flush=True)
    pool_packs = []
    for gi in range(len(pool_groups)):
        idx = list(range(gi * B, (gi + 1) * B))
        pool_packs.append((
            torch.from_numpy(np.asarray(pack_all[0][:, idx], dtype=np.float32)).cuda(),
            torch.from_numpy(np.asarray(pack_all[1][idx], dtype=np.int64)).cuda(),
            torch.from_numpy(np.asarray(pack_all[2][:, idx], dtype=np.float32)).cuda(),
            torch.from_numpy(np.asarray(pack_all[3][idx], dtype=np.int64)).cuda(),
        ))
    pool_segs = [torch.from_numpy(g.astype(np.int64)).cuda() for g in pool_groups]
    ctx_ch = pack_all[0].shape[0]
    word_ch = pack_all[2].shape[0]
    print("POOL_READY", "sec", round(time.monotonic() - t0, 1), "ctx_ch", ctx_ch, "word_ch", word_ch, flush=True)

    # ---------------- optimizer over all unified layers ----------------
    param_groups = [
        {"name": "canonical", "params": list(system.base.parameters()) + list(system.wiki_shared.parameters()) + list(system.wiki_delta.parameters()), "lr": a.lr_canonical, "weight_decay": a.weight_decay},
        {"name": "notokenlm", "params": [p for p in nt_model.parameters() if p.requires_grad], "lr": a.lr_nt, "weight_decay": a.weight_decay},
        {"name": "bytelm", "params": [p for p in by_model.parameters() if p.requires_grad], "lr": a.lr_bytelm, "weight_decay": a.weight_decay},
        {"name": "joint_bit_head", "params": [p for p in head.parameters() if p.requires_grad], "lr": a.lr_head, "weight_decay": 0.0},
        {"name": "cached_fusion_head", "params": [p for p in cfh.parameters() if p.requires_grad], "lr": a.lr_cached, "weight_decay": 0.0},
    ]
    base_lrs = {g["name"]: float(g["lr"]) for g in param_groups}
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8, fused=True)
    print("TRAINABLE", sum(p.numel() for g in param_groups for p in g["params"]), {g["name"]: sum(p.numel() for p in g["params"]) for g in param_groups}, flush=True)

    # calibration eval graph and initial eval
    calib_np = np.stack([np.asarray(raw_mm[CAL_LO + j * T:CAL_LO + (j + 1) * T], dtype=np.uint8).copy() for j in range(B)])
    calib_seg = torch.from_numpy(calib_np.astype(np.int64)).cuda()
    n_slots = 2 + len(sorted([str(v["id"]) for v in external_view_specs(cfg)])) + len(sorted([str(fe.get("name", "wb")) for fe in (cfg.get("fusion_experts") or [])]))
    ext_eval_graph = ExtEvalStatefulGraph(system.self_extension, batch=4, n_experts=n_slots, chunk=256)

    def lr_scale(step):
        if step < a.warmup:
            return float(step + 1) / max(1, a.warmup)
        prog = (time.monotonic() - t0) / max(1.0, a.time_limit) if a.time_limit > 0 else min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))
        prog = min(1.0, max(0.0, prog))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    best_path = out_dir / "sscf_unified_external_byte_joint_best.pt"
    latest_path = out_dir / "sscf_unified_external_byte_joint_latest.pt"
    report_path = out_dir / "symbiotic_report.json"
    history = []
    best_score = None; best_step = -1

    def evaluate():
        return evaluate_unified(system, head, ext_eval_graph, calib_seg, nts, bytms, static_window, n_slots)

    if not a.skip_init_eval:
        ev0 = evaluate()
        best_score = float(ev0["extension_bpb"]); best_step = 0
        print("INIT_EVAL", json.dumps(ev0), flush=True)
        history.append({"step": 0, "eval": ev0})

    def save_ckpt(path, step, score, tag):
        meta = {
            "step": step, "tag": tag, "score_train_calib_bpb": score,
            "pipeline": "unified_symbiotic_joint_single_bpb",
            "source_checkpoint": a.checkpoint, "elapsed_sec": time.monotonic() - t0,
            "params_total": system.param_count(),
        }
        ck = build_updated_checkpoint(raw_ck, system, head, meta)
        atomic_save(ck, path)
        print("SAVED", tag, str(path), "step", step, "sec", round(time.monotonic() - t0, 1), flush=True)

    def write_report(status):
        rep = {
            "status": status, "checkpoint": a.checkpoint, "out_dir": str(out_dir),
            "best_score": best_score, "best_step": best_step,
            "steps": steps_done, "lrs": base_lrs, "pool_groups": len(pool_groups),
            "history": history[-200:], "elapsed": time.monotonic() - t0,
            "best_checkpoint": str(best_path) if best_path.exists() else None,
        }
        tmp = report_path.with_name(report_path.name + ".tmp")
        tmp.write_text(json.dumps(rep, indent=2) + "\n"); os.replace(tmp, report_path)

    steps_done = 0
    for step in range(a.steps):
        if a.time_limit > 0 and time.monotonic() - t0 > a.time_limit:
            print("TIME_LIMIT", step, flush=True); break
        ts = time.monotonic()
        if a.profile: torch.cuda.synchronize()
        gi = int(rng.integers(0, len(pool_groups)))
        seg = pool_segs[gi]
        seg_np = pool_groups[gi]
        pack = pool_packs[gi]
        y_full = bytes_to_bits(seg)
        y_f = y_full.float()
        active_nt = nts[step % len(nts)]
        active_vid = str(active_nt["id"])
        active_w = windows[step % len(windows)]

        # -------- joint unified forward (differentiable stream context) --------
        can_lg = canonical_stream_logits(system, seg)  # [B,T,256]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            nt_lg = nt_stream_active_logits(nt_model, active_nt, seg_np, P_nt=1024, use_ckpt=not a.nt_no_ckpt)
            by_lg_active = bytm_stream_active_logits(by_model, seg_np, active_w, P_bt=256, L_bt=128)
        if a.profile:
            torch.cuda.synchronize(); t_fwd = time.monotonic()
        canb = torch_logits_to_bit_logits(can_lg, seg, head.temp("canonical"))
        ext_bits = {}
        for v in nts:
            vid = str(v["id"])
            if vid == active_vid:
                ext_bits[vid] = torch_logits_to_bit_logits(nt_lg, seg, head.temp(vid))
            else:
                with torch.no_grad():
                    ext_bits[vid] = torch_logits_to_bit_logits(nt_lg.detach(), seg, head.temp(vid).detach())
        # bytelm views: active window gets gradient; other windows use detached active logits
        dual = {w: (by_lg_active if w == active_w else by_lg_active.detach()) for w in windows}
        for v in bytms:
            vid = str(v["id"]); w = int(v.get("local_window", static_window))
            ext_bits[vid] = torch_logits_to_bit_logits(dual[w], seg, head.temp(vid))
        static_bits = torch_logits_to_bit_logits(dual[int(static_window)], seg, head.temp("static"))
        router_ext_bits = dict(ext_bits)
        for v in extra_views:
            vid = str(v["id"])
            router_ext_bits[vid] = torch_logits_to_bit_logits(nt_lg.detach(), seg, float(v.get("bit_temperature", 1.0)))
        fusion_bits, fusion_default, static_fusion_bits = head.fusion_from_bits(canb, ext_bits, static_bits)
        # retrieval primary channel from pooled clean causal retrieval
        retr_names = [str(n) for n in (cfg.get("router", {}).get("experts") or []) if str(n).startswith("corpus_memory")]
        ctx_bits_t, ctx_meta_t, word_bits_t, word_meta_t = pack
        if retr_names:
            if getattr(system.corpus_memory, "retrieval_v2", False):
                aidx = 1 if ctx_bits_t.shape[0] > 1 else 0
            else:
                aidx = system.corpus_memory.alphas.index(1.0) if 1.0 in system.corpus_memory.alphas else 0
            primary = ctx_bits_t[aidx]  # [B,T,8]
            if len(retr_names) == 1 and retr_names[0] == "corpus_memory":
                retr_arg = primary
            else:
                retr_arg = {nm: primary for nm in retr_names}
        else:
            retr_arg = None
        z = head.router_expert_stack(static_bits, fusion_bits, fusion_default, static_fusion_bits,
                                     router_ext_bits, canb, retrieval_bits=retr_arg)  # [B,E,T,8]
        E = z.shape[1]
        z_stream = z.permute(1, 0, 2, 3).reshape(1, E, B * T, 8)
        y_stream = y_full.reshape(1, B * T, 8)
        seg_stream = seg.reshape(1, B * T)
        r_stream = _route_expert_bits_torch(system, head, z_stream, y_stream, seg_stream)
        router_bits = r_stream.reshape(B, T, 8)
        slots = head.expert_slots_for_extension(static_bits, canb, ext_bits, fusion_bits)
        # cached fusion head: same feature contract as evaluation
        X = CausalRetrievalFusionHead.build_features(
            router_bits.float(), slots.float(),
            [ctx_bits_t[i] for i in range(ctx_bits_t.shape[0])], ctx_meta_t,
            [word_bits_t[i] for i in range(word_bits_t.shape[0])], word_meta_t, y_f)
        fin = int(cfh.fin)
        final_bits = cfh(X.reshape(-1, fin), router_bits.reshape(-1).float()).reshape(B, T, 8)
        loss = F.binary_cross_entropy_with_logits(final_bits, y_f)
        if a.profile:
            torch.cuda.synchronize(); t_loss = time.monotonic()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.profile:
            torch.cuda.synchronize(); t_bwd = time.monotonic()
        gn = {}
        for g in opt.param_groups:
            norm = torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
            gn[g["name"]] = float(norm.detach().cpu()) if torch.is_tensor(norm) else float(norm)
        sc = lr_scale(step)
        for g in opt.param_groups:
            g["lr"] = base_lrs[g["name"]] * sc
        opt.step()
        if a.profile:
            torch.cuda.synchronize(); t_opt = time.monotonic()
        steps_done = step + 1
        dt = time.monotonic() - ts
        if a.profile and step < 4:
            print("PROFILE", step, json.dumps({
                "fwd_backbone": round(t_fwd - ts, 3), "bits_router": round(t_loss - t_fwd, 3),
                "backward": round(t_bwd - t_loss, 3), "opt": round(t_opt - t_bwd, 3),
                "total": round(t_opt - ts, 3), "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }), flush=True)
        if step % a.log_every == 0:
            rec = {"step": steps_done, "group": gi, "loss_bpb": float(loss.detach().cpu()) / math.log(2.0) * 8.0,
                   "loss_nats": float(loss.detach().cpu()), "active_nt": active_vid, "active_w": active_w,
                   "lr_scale": sc, "sec": dt, "elapsed": time.monotonic() - t0,
                   "gn": {k: round(v, 3) for k, v in gn.items()},
                   "head": {"can_temp": float(head.temp("canonical").detach().cpu()),
                            "alpha": float(head.alpha().detach().cpu()), "gamma": float(head.gamma().detach().cpu())}}
            history.append(rec)
            print("STEP", step, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items() if k != 'gn'}),
                  "gn", rec["gn"], flush=True)
            write_report("RUNNING")
        del seg, pack, y_full, y_f, can_lg, nt_lg, by_lg_active, canb, ext_bits, dual, static_bits, fusion_bits
        del fusion_default, static_fusion_bits, router_ext_bits, z, z_stream, r_stream, router_bits, slots, X, final_bits, loss
        if a.eval_every > 0 and steps_done % a.eval_every == 0:
            ev = evaluate()
            score = float(ev["extension_bpb"])
            improved = best_score is None or score < best_score - 1e-6
            if improved:
                best_score = score; best_step = steps_done
                save_ckpt(best_path, steps_done, score, "best")
            print("EVAL", steps_done, json.dumps(ev), "best", best_score, flush=True)
            history.append({"step": steps_done, "eval": ev})
            write_report("RUNNING")
        if a.save_every > 0 and steps_done % a.save_every == 0:
            save_ckpt(latest_path, steps_done, best_score, "latest")

    save_ckpt(latest_path, steps_done, best_score, "latest_final")
    write_report("SYMBIOTIC_DONE")
    print("DONE", json.dumps({"steps": steps_done, "best": best_score, "best_step": best_step,
                              "elapsed": time.monotonic() - t0}), flush=True)


if __name__ == "__main__":
    main()
