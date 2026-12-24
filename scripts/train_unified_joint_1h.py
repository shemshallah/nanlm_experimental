#!/usr/bin/env python3
"""Joint all-at-once GPU trainer for the single unified SSCF checkpoint.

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
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--wiki-train", default="/home/ubuntu/data/v3data/wiki.train.raw")
    ap.add_argument("--general-dir", default="/home/ubuntu/data/general_train")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--ext-window", type=int, default=256)
    ap.add_argument("--wiki-weight", type=float, default=0.35)
    ap.add_argument("--domain-weights", default="",
                    help="optional comma-separated general-domain sampling weights name:weight,...")
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--cal-lo", type=int, default=17_500_000)
    ap.add_argument("--cal-hi", type=int, default=17_508_192)
    ap.add_argument("--lr-canonical", type=float, default=2e-5)
    ap.add_argument("--lr-nt", type=float, default=1e-5)
    ap.add_argument("--lr-bytelm", type=float, default=1e-5)
    ap.add_argument("--lr-ext", type=float, default=2e-4)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--ext-loss-weight", type=float, default=1.0)
    ap.add_argument("--router-loss-weight", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=300)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7101)
    ap.add_argument("--skip-init-eval", action="store_true")
    ap.add_argument("--skip-eval-graph", action="store_true")
    ap.add_argument("--resume", default="", help="optional updated unified checkpoint .pt to resume from")
    ap.add_argument("--profile", action="store_true", help="print stage-level GPU profile timings")
    ap.add_argument("--nt-train-views", default="all",
                    help="comma-separated NoTokenLM view ids sampled for joint updates ('all' or empty = all)")
    ap.add_argument("--nt-grad-checkpoint", action="store_true",
                    help="recompute NoTokenLM trunk during backward to reduce peak GPU memory")
    ap.add_argument("--bytm-alternate-windows", dest="bytm_alternate_windows",
                    action="store_true", default=True,
                    help="train one bytelm decoder window per step and share detached logits across slots")
    ap.add_argument("--no-bytm-alternate-windows", dest="bytm_alternate_windows",
                    action="store_false", help="decode every bytelm window every step")
    ap.add_argument("--expert-aux-weight", type=float, default=0.05,
                    help="direct byte-CE auxiliary loss weight for canonical/NT/bytelm logits")
    ap.add_argument("--ext-reasoning-steps", type=int, default=1,
                    help="enable causal latent reasoning steps in SelfExtension (uses existing scratch params)")
    ap.add_argument("--ext-windows-per-step", type=int, default=2,
                    help="number of random extension training windows sampled per row per step")
    ap.add_argument("--canonical-aux-scale", type=float, default=0.1,
                    help="relative scale of canonical raw byte-CE inside the expert auxiliary loss")
    ap.add_argument("--expert-bit-aux-weight", type=float, default=0.05,
                    help="direct bit-level CE auxiliary loss weight on canonical/active NT/active bytelm experts")
    ap.add_argument("--router-focal-gamma", type=float, default=0.0,
                    help=">=0 focal-loss gamma for the router bit CE (0 disables focal weighting)")
    ap.add_argument("--empty-cache-every", type=int, default=100,
                    help="call torch.cuda.empty_cache every N steps (0 disables)")
    a = ap.parse_args()

    t0 = time.monotonic()
    # TF32 + cuDNN GRU under bf16 autocast produced NaNs on this A6000/PyTorch
    # build; keep TF32 disabled for numerically stable canonical GRU training.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    src_ckpt = a.resume or a.checkpoint
    raw_template = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    raw_resume = raw_template
    system = SSCFUnifiedExternalByteSystem(
        raw_resume, device="cuda", verbose=True, load_external=True)
    if system.self_extension is None:
        raise RuntimeError("unified checkpoint lacks embedded self_extension payload")
    ext = system.self_extension
    if int(a.ext_reasoning_steps) > 0:
        rs = min(8, max(0, int(a.ext_reasoning_steps)))
        ext.reasoning_steps = rs
        ext.cfg["reasoning_steps"] = rs
        print("EXT_REASONING_STEPS", rs, flush=True)

    # Enable all differentiable components.
    disable_patcher = ("patcher",)
    for name, mod in (("base", system.base), ("wiki_shared", system.wiki_shared),
                      ("wiki_delta", system.wiki_delta),
                      ("notokenlm", system._backbones["notokenlm"][1]),
                      ("bytelm", system._backbones["bytelm"][1]),
                      ("extension", ext)):
        mod.train()
        for pn, p in mod.named_parameters():
            p.requires_grad_(True)
    # entropy patcher computes discrete patch boundaries (frozen by design)
    nt_model = system._backbones["notokenlm"][1]
    for pn, p in nt_model.patcher.named_parameters():
        p.requires_grad_(False)
    for p in nt_model.patcher.parameters():
        p.grad = None

    cfg_ext = system.external_config
    portable_cfg = dict(system.portable_static_config or {})
    head = JointBitHead(cfg_ext, portable_cfg).cuda().train()

    nt_views_all = [dict(v) for v in external_view_specs(cfg_ext) if v.get("kind") == "notokenlm"]
    bytm_views = [dict(v) for v in external_view_specs(cfg_ext) if v.get("kind") == "bytelm_local64"]
    if not nt_views_all:
        raise RuntimeError("no NoTokenLM views in checkpoint config")
    _sel_raw = str(a.nt_train_views).strip()
    sel_ids = [] if _sel_raw.lower() in ("", "all") else [x.strip() for x in _sel_raw.split(",") if x.strip()]
    nt_views = [v for v in nt_views_all if str(v["id"]) in sel_ids] if sel_ids else list(nt_views_all)
    if not nt_views:
        nt_views = list(nt_views_all)
    static_window = int(portable_cfg.get("local_window", 64))
    bytm_windows_all = sorted(set([int(v.get("local_window", static_window)) for v in bytm_views] + [int(static_window)]))
    # derive expert slot count in exact pack_expert_bits_for_self order
    ext_keys = sorted([str(v["id"]) for v in external_view_specs(cfg_ext)])
    fusion_keys = sorted([str(fe.get("name", "wb")) for fe in _fusion_experts_from_config(cfg_ext)])
    n_ext_slots = 2 + len(ext_keys) + len(fusion_keys)
    try:
        from binarylm import notokenlm_gen55_native as _nt_native
        _nt_kernels = {"wkv_triton": _nt_native._triton_wkv7_recur is not None,
                       "rmsnorm_triton": _nt_native._triton_rms_norm is not None,
                       "nt_grad_checkpoint": bool(a.nt_grad_checkpoint)}
    except Exception:
        _nt_kernels = {}
    print("NT_KERNELS", json.dumps(_nt_kernels), flush=True)
    print("JOINT_SETUP", json.dumps({
        "nt_views": [v["id"] for v in nt_views_all],
        "nt_train_views": [v["id"] for v in nt_views],
        "bytm_views": bytm_views,
        "static_window": static_window,
        "fusion_experts": fusion_keys,
        "n_ext_slots": n_ext_slots,
        "domain_weights": str(a.domain_weights or ""),
        "bytm_alternate_windows": bool(a.bytm_alternate_windows),
        "expert_aux_weight": float(a.expert_aux_weight),
        "ext_reasoning_steps": int(getattr(ext, "reasoning_steps", 0)),
        "ext_windows_per_step": int(a.ext_windows_per_step),
        "canonical_aux_scale": float(a.canonical_aux_scale),
        "expert_bit_aux_weight": float(a.expert_bit_aux_weight),
        "router_focal_gamma": float(a.router_focal_gamma),
        "params_total": system.param_count(),
        "params_base": sum(p.numel() for p in system.base.parameters()),
        "params_nt": sum(p.numel() for p in nt_model.parameters()),
        "params_bytm": sum(p.numel() for p in system._backbones["bytelm"][1].parameters()),
        "params_ext": sum(p.numel() for p in ext.parameters()),
        "params_head": sum(p.numel() for p in head.parameters()),
    }), flush=True)

    # ---------------- extension CUDA graphs ----------------
    B, T = int(a.batch), int(a.seq)
    T_ext = int(a.ext_window)
    K_ext = max(1, int(a.ext_windows_per_step))
    B_ext = B * K_ext
    if T_ext > T - 2:
        raise ValueError("ext window too large for seq")
    rb_s = torch.zeros(B_ext, T_ext, 8, device="cuda", requires_grad=True)
    eb_s = torch.zeros(B_ext, n_ext_slots, T_ext, 8, device="cuda", requires_grad=True)
    yb_s = torch.zeros(B_ext, T_ext, 8, device="cuda")
    wrapper = ExtTrainWrapper(ext)
    tg0 = time.monotonic()
    ext_train_graph = torch.cuda.make_graphed_callables(
        wrapper, (rb_s, eb_s, yb_s), num_warmup_iters=1)
    torch.cuda.synchronize()
    print("EXT_TRAIN_GRAPH_READY sec", round(time.monotonic() - tg0, 2), flush=True)
    del rb_s, eb_s, yb_s
    torch.cuda.empty_cache()

    ext_eval_graph = None
    if not a.skip_eval_graph:
        tg0 = time.monotonic()
        # calibration batch is B=4 segments
        ext_eval_graph = ExtEvalStatefulGraph(ext, batch=4, n_experts=n_ext_slots, chunk=256)
        torch.cuda.synchronize()
        print("EXT_EVAL_GRAPH_READY sec", round(time.monotonic() - tg0, 2), flush=True)

    # ---------------- data + baseline eval ----------------
    sampler = CorpusSampler(a)
    calib_seg = torch.from_numpy(sampler.calib.astype(np.int64)).cuda()
    eval_report: Dict[str, Any] = {}
    if not a.skip_init_eval and ext_eval_graph is not None:
        te = time.monotonic()
        init_eval = evaluate_unified(system, head, ext_eval_graph, calib_seg,
                                     nt_views_all, bytm_views, static_window, n_ext_slots)
        init_eval["sec"] = time.monotonic() - te
        eval_report["initial"] = init_eval
        print("INIT_EVAL", json.dumps(init_eval), flush=True)
        with open(out_dir / "curve.jsonl", "a") as _cf:
            _cf.write(json.dumps({"step": 0, "elapsed": time.monotonic() - t0,
                                  "extension_bpb": init_eval["extension_bpb"],
                                  "router_bpb": init_eval["router_bpb"],
                                  "extension_segments": init_eval["extension_segments"],
                                  "router_segments": init_eval["router_segments"]}) + "\n")
    elif not a.skip_init_eval:
        print("INIT_EVAL skipped (no eval graph)", flush=True)

    # ---------------- optimizer ----------------
    param_groups = [
        {"name": "canonical", "params": list(system.base.parameters()) +
            list(system.wiki_shared.parameters()) + list(system.wiki_delta.parameters()),
         "lr": a.lr_canonical, "weight_decay": a.weight_decay},
        {"name": "notokenlm", "params": [p for p in nt_model.parameters() if p.requires_grad],
         "lr": a.lr_nt, "weight_decay": a.weight_decay},
        {"name": "bytelm", "params": [p for p in system._backbones["bytelm"][1].parameters() if p.requires_grad],
         "lr": a.lr_bytelm, "weight_decay": a.weight_decay},
        {"name": "self_extension", "params": [p for p in ext.parameters() if p.requires_grad],
         "lr": a.lr_ext, "weight_decay": 1e-4},
        {"name": "bit_head", "params": [p for p in head.parameters() if p.requires_grad],
         "lr": a.lr_head, "weight_decay": 0.0},
    ]
    base_lrs = {g["name"]: float(g["lr"]) for g in param_groups}
    n_trainable = sum(p.numel() for g in param_groups for p in g["params"])
    print("TRAINABLE_PARAMS", n_trainable, {g["name"]: sum(p.numel() for p in g["params"]) for g in param_groups}, flush=True)
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8, fused=True)

    def lr_scale(step: int) -> float:
        if step < a.warmup:
            return float(step + 1) / float(max(1, a.warmup))
        if a.time_limit > 0:
            prog = min(1.0, max(0.0, (time.monotonic() - t0) / max(1.0, a.time_limit)))
        else:
            prog = min(1.0, max(0.0, (step - a.warmup) / max(1, a.steps - a.warmup)))
        cosv = 0.5 * (1.0 + math.cos(math.pi * prog))
        return float(a.min_lr_frac + (1.0 - a.min_lr_frac) * cosv)

    history: List[Dict[str, Any]] = []
    # Treat the starting checkpoint as the incumbent best so a run that only
    # degrades train-calib never promotes a worse "best" checkpoint.
    init_ev = eval_report.get("initial") if isinstance(eval_report, dict) else None
    best_score = float(init_ev["extension_bpb"]) if init_ev is not None else None
    best_step = 0 if init_ev is not None else -1
    latest_path = out_dir / "sscf_unified_external_byte_joint_latest.pt"
    best_path = out_dir / "sscf_unified_external_byte_joint_best.pt"
    report_path = out_dir / "joint_train_report.json"
    steps_done = 0

    def write_report(status: str):
        rep = {
            "status": status,
            "checkpoint": str(src_ckpt),
            "out_dir": str(out_dir),
            "best_score": best_score,
            "best_step": best_step,
            "steps_done": steps_done,
            "batch": B, "seq": T, "ext_window": T_ext,
            "time_limit": a.time_limit,
            "lrs": base_lrs,
            "eval": eval_report,
            "history": history[-200:],
            "elapsed": time.monotonic() - t0,
            "best_checkpoint": str(best_path) if best_path.exists() else None,
            "latest_checkpoint": str(latest_path) if latest_path.exists() else None,
        }
        atomic_json(rep, report_path)

    def save_ckpt(path: Path, step: int, score: Optional[float], tag: str):
        ts = time.monotonic()
        meta = {
            "step": step, "tag": tag, "score_train_calib_bpb": score,
            "source_checkpoint": str(src_ckpt),
            "elapsed_sec": time.monotonic() - t0,
            "params_total": system.param_count(),
            "head_params": {k: (v.detach().float().cpu().tolist() if v.numel() > 1 else float(v.detach().cpu()))
                            for k, v in head.state_dict().items()},
        }
        ck = build_updated_checkpoint(raw_template, system, head, meta)
        atomic_save(ck, path)
        print("SAVED", tag, str(path), "step", step, "sec", round(time.monotonic() - ts, 1), flush=True)

    # ---------------- training ----------------
    optimizer_step_time = []
    for step in range(a.steps):
        if a.time_limit > 0 and time.monotonic() - t0 > a.time_limit:
            print("TIME_LIMIT step", step, flush=True)
            break
        ts = time.monotonic()
        if a.profile:
            torch.cuda.synchronize()
        seg_cpu, wflags = sampler.sample_batch(B)
        seg = seg_cpu.cuda()
        tgt = seg[:, 1:]
        y_full = bytes_to_bits(seg)
        y_flat = y_full.reshape(B, T * 8)

        active_nt = nt_views[step % len(nt_views)]
        active_vid = str(active_nt["id"])

        # -------- forward (base models under bf16 autocast) --------
        active_bytm_w = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            can_lg = canonical_logits(system, seg, use_autocast=False)
            if a.nt_grad_checkpoint and torch.is_grad_enabled():
                set_nt_view(nt_model, active_nt)
                _seg_prev = seg[:, :-1]
                _dummy = torch.zeros((), device=_seg_prev.device, dtype=torch.float32, requires_grad=True)
                def _nt_ckpt_fn(inp, _d):
                    return nt_logits(nt_model, active_nt, seg, use_autocast=False) + 0.0 * _d
                nt_lg = torch.utils.checkpoint.checkpoint(_nt_ckpt_fn, _seg_prev, _dummy, use_reentrant=False)
            else:
                nt_lg = nt_logits(nt_model, active_nt, seg, use_autocast=False)
            bytm_model = system._backbones["bytelm"][1]
            if a.bytm_alternate_windows and len(bytm_windows_all) > 1:
                active_bytm_w = bytm_windows_all[step % len(bytm_windows_all)]
                _d = bytm_dual_view_logits(bytm_model, seg, [active_bytm_w])
                _active = _d[active_bytm_w]
                dual = {w: (_active if w == active_bytm_w else _active.detach()) for w in bytm_windows_all}
            else:
                dual = bytm_dual_view_logits(bytm_model, seg, bytm_windows_all)
                active_bytm_w = static_window if static_window in dual else bytm_windows_all[0]
        if a.profile:
            torch.cuda.synchronize(); t_base = time.monotonic()
        # ensure bit conversion / router math runs in fp32 outside autocast
        canb = torch_logits_to_bit_logits(can_lg, tgt, head.temp("canonical"))
        ext_bits: Dict[str, torch.Tensor] = {}
        for v in nt_views_all:
            vid = str(v["id"])
            if vid == active_vid:
                ext_bits[vid] = torch_logits_to_bit_logits(nt_lg, tgt, head.temp(vid))
            else:
                with torch.no_grad():
                    ext_bits[vid] = torch_logits_to_bit_logits(nt_lg.detach(), tgt, head.temp(vid).detach())
        for v in bytm_views:
            vid = str(v["id"])
            w = int(v.get("local_window", static_window))
            ext_bits[vid] = torch_logits_to_bit_logits(dual[w][:, 1:], tgt, head.temp(vid))
        static_bits = torch_logits_to_bit_logits(dual[int(static_window)][:, 1:], tgt, head.temp("static"))

        fusion_bits, fusion_default, static_fusion_bits = head.fusion_from_bits(canb, ext_bits, static_bits)
        router_ext_bits = dict(ext_bits)
        extra_views_live = getattr(system, "extra_router_views", None) or []
        if extra_views_live:
            with torch.no_grad():
                extra_lgs = {str(v["id"]): [] for v in extra_views_live}
                for j in range(B):
                    eo = system.extra_router_logits_for_segment(seg[j].detach().cpu().numpy())
                    for v in extra_views_live:
                        vid = str(v["id"])
                        arr = eo.get(vid)
                        if arr is None or len(arr) == 0:
                            extra_lgs[vid].append(torch.zeros((T - 1, 256), dtype=torch.float32))
                        else:
                            extra_lgs[vid].append(torch.from_numpy(np.asarray(arr, dtype=np.float32)))
                for v in extra_views_live:
                    vid = str(v["id"])
                    lg = torch.stack(extra_lgs[vid], 0).to(seg.device)
                    router_ext_bits[vid] = torch_logits_to_bit_logits(lg, tgt, float(v.get("bit_temperature", 1.0)))
        # Corpus retrieval is non-parametric/frozen: live joint steps use a
        # neutral placeholder unless a precomputed cache is supplied; scoring
        # and evaluation compute exact causal retrieval expert bits.
        router_experts_live = cfg_ext.get("router", {}).get("experts") or []
        retr_names_live = [str(n) for n in router_experts_live if str(n).startswith("corpus_memory")]
        retrieval_bits_live = None
        if retr_names_live:
            if len(retr_names_live) == 1 and retr_names_live[0] == "corpus_memory":
                retrieval_bits_live = torch.zeros((B, T - 1, 8), device="cuda", dtype=torch.float32)
            else:
                retrieval_bits_live = {nm: torch.zeros((B, T - 1, 8), device="cuda", dtype=torch.float32)
                                       for nm in retr_names_live}
        z = head.router_expert_stack(static_bits, fusion_bits, fusion_default,
                                     static_fusion_bits, router_ext_bits, canb,
                                     retrieval_bits=retrieval_bits_live)  # [B,E,T-1,8]
        E_router = z.shape[1]
        z_bits_full = F.pad(z, (0, 0, 1, 0))
        r_flat = _route_expert_bits_torch(system, head, z_bits_full, y_full, seg)
        router_bits = r_flat.reshape(B, T, 8)
        _bce_router_bits = F.binary_cross_entropy_with_logits(
            router_bits[:, 1:, :], y_full[:, 1:, :], reduction="none")
        if float(a.router_focal_gamma) > 0:
            _pt_router = torch.exp(-_bce_router_bits)
            ce_router = (((1.0 - _pt_router).clamp_min(0.0) ** float(a.router_focal_gamma)) * _bce_router_bits).mean()
        else:
            ce_router = _bce_router_bits.mean()
        if a.profile:
            torch.cuda.synchronize(); t_bits = time.monotonic()

        # -------- extension branch on random 256-byte window --------
        slots = head.expert_slots_for_extension(static_bits, canb, ext_bits, fusion_bits)
        slots_full = F.pad(slots, (0, 0, 1, 0))  # [B,E_slot,T,8]
        max_start = T - T_ext
        starts = torch.randint(1, max_start + 1, (B, K_ext), device="cuda")
        ar = torch.arange(T_ext, device="cuda")
        idx = starts[:, :, None] + ar[None, None, :]
        idx_flat = idx.reshape(B, K_ext * T_ext)
        rb_g = torch.gather(router_bits, 1, idx_flat[:, :, None].expand(-1, -1, 8))
        rb_sl = rb_g.reshape(B_ext, T_ext, 8).contiguous()
        y_g = torch.gather(y_full, 1, idx_flat[:, :, None].expand(-1, -1, 8))
        y_sl = y_g.reshape(B_ext, T_ext, 8).contiguous()
        eb_idx = idx_flat[:, None, :, None].expand(B, slots_full.shape[1], K_ext * T_ext, 8)
        eb_g = torch.gather(slots_full, 2, eb_idx)
        eb_sl = eb_g.reshape(B, slots_full.shape[1], K_ext, T_ext, 8).permute(0, 2, 1, 3, 4).reshape(
            B_ext, slots_full.shape[1], T_ext, 8).contiguous()
        out_ext, aux_loss = ext_train_graph(rb_sl, eb_sl, y_sl)
        ce_ext = F.binary_cross_entropy_with_logits(out_ext, y_sl)
        aux_expert = torch.zeros((), device="cuda", dtype=torch.float32)
        _ce_can_v = _ce_nt_v = _ce_by_v = 0.0
        if float(a.expert_aux_weight) > 0:
            _tg = tgt.reshape(-1)
            _ce_can = F.cross_entropy(can_lg.reshape(-1, 256).float(), _tg)
            _ce_nt = F.cross_entropy(nt_lg.reshape(-1, 256).float(), _tg)
            _ce_by = F.cross_entropy(dual[active_bytm_w][:, 1:].reshape(-1, 256).float(), _tg)
            _cs = float(a.canonical_aux_scale)
            aux_expert = float(a.expert_aux_weight) * (_cs * _ce_can + _ce_nt + _ce_by) / (2.0 + _cs)
            _ce_can_v = float(_ce_can.detach().cpu())
            _ce_nt_v = float(_ce_nt.detach().cpu())
            _ce_by_v = float(_ce_by.detach().cpu())
        aux_expert_bit = torch.zeros((), device="cuda", dtype=torch.float32)
        _bit_can_v = _bit_nt_v = _bit_by_v = 0.0
        if float(a.expert_bit_aux_weight) > 0:
            _ytail = y_full[:, 1:, :]
            _bit_can = F.binary_cross_entropy_with_logits(canb, _ytail)
            _bit_nt = F.binary_cross_entropy_with_logits(ext_bits[active_vid], _ytail)
            if int(active_bytm_w) == int(static_window):
                _by_bits_active = static_bits
            else:
                _by_candidates = {int(v.get("local_window", static_window)): ext_bits[str(v["id"])] for v in bytm_views}
                _by_bits_active = _by_candidates.get(int(active_bytm_w), static_bits)
            _bit_by = F.binary_cross_entropy_with_logits(_by_bits_active, _ytail)
            _cs = float(a.canonical_aux_scale)
            aux_expert_bit = float(a.expert_bit_aux_weight) * (_cs * _bit_can + _bit_nt + _bit_by) / (2.0 + _cs)
            _bit_can_v = float(_bit_can.detach().cpu())
            _bit_nt_v = float(_bit_nt.detach().cpu())
            _bit_by_v = float(_bit_by.detach().cpu())
        loss = (float(a.router_loss_weight) * ce_router +
                float(a.ext_loss_weight) * ce_ext + aux_loss + aux_expert + aux_expert_bit)
        if a.profile:
            torch.cuda.synchronize(); t_extf = time.monotonic()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.profile:
            torch.cuda.synchronize(); t_bwd = time.monotonic()
        # clip per component group independently
        grad_norms = {}
        for g in opt.param_groups:
            gn = torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
            grad_norms[g["name"]] = float(gn.detach().cpu()) if torch.is_tensor(gn) else float(gn)
        scale = lr_scale(step)
        for g in opt.param_groups:
            g["lr"] = base_lrs[g["name"]] * scale
        opt.step()
        if a.profile:
            torch.cuda.synchronize(); t_opt = time.monotonic()
        steps_done = step + 1
        dt = time.monotonic() - ts
        if a.profile and step < 6:
            print("PROFILE", step, json.dumps({
                "base_fwd": round(t_base - ts, 3),
                "bits_router": round(t_bits - t_base, 3),
                "ext_fwd": round(t_extf - t_bits, 3),
                "backward": round(t_bwd - t_extf, 3),
                "opt_step": round(t_opt - t_bwd, 3),
                "total": round(t_opt - ts, 3),
            }), flush=True)
        optimizer_step_time.append(dt)

        if step % a.log_every == 0 or step == 0:
            rec = {
                "step": steps_done,
                "loss": float(loss.detach().cpu()),
                "ce_router": float(ce_router.detach().cpu()),
                "ce_ext": float(ce_ext.detach().cpu()),
                "aux": float(aux_loss.detach().cpu()),
                "aux_expert": float(aux_expert.detach().cpu()),
                "aux_expert_bit": float(aux_expert_bit.detach().cpu()),
                "bit_can": _bit_can_v, "bit_nt": _bit_nt_v, "bit_bytm": _bit_by_v,
                "ce_can": _ce_can_v, "ce_nt": _ce_nt_v, "ce_bytm": _ce_by_v,
                "active_bytm_window": active_bytm_w,
                "ext_windows": K_ext,
                "active_nt": active_vid,
                "lr_scale": scale,
                "sec": dt,
                "elapsed": time.monotonic() - t0,
                "mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                "gate": float(ext.self_gate.detach().cpu()),
                "grad_norms": grad_norms,
                "head": {
                    "can_temp": float(head.temp("canonical").detach().cpu()),
                    "static_temp": float(head.temp("static").detach().cpu()),
                    "alpha": float(head.alpha().detach().cpu()),
                    "gamma": float(head.gamma().detach().cpu()),
                },
            }
            history.append(rec)
            print("STEP", step, json.dumps({k: (round(v, 6) if isinstance(v, float) else v)
                                            for k, v in rec.items() if k != "grad_norms"}),
                  "gn", {k: round(v, 3) for k, v in grad_norms.items()}, flush=True)
            write_report("RUNNING")
        # release large per-step tensors before eval/save and next iteration
        del seg_cpu, seg, tgt, y_full, y_flat, can_lg, nt_lg, dual, canb, ext_bits
        del static_bits, fusion_bits, fusion_default, static_fusion_bits, z, z_flat, z_full
        del r_flat, router_bits, ce_router, slots, slots_full, rb_sl, y_sl, eb_sl
        del out_ext, aux_loss, ce_ext, aux_expert, loss

        if a.eval_every > 0 and ext_eval_graph is not None and (step + 1) % a.eval_every == 0:
            te = time.monotonic()
            ev = evaluate_unified(system, head, ext_eval_graph, calib_seg,
                                  nt_views_all, bytm_views, static_window, n_ext_slots)
            ev["step"] = steps_done
            ev["sec"] = time.monotonic() - te
            eval_report[f"step_{steps_done}"] = ev
            score = float(ev["extension_bpb"])
            improved = best_score is None or score < best_score - 2e-5
            if improved:
                best_score = score
                best_step = steps_done
                save_ckpt(best_path, steps_done, score, "best")
            print("EVAL", steps_done, json.dumps({k: (round(v, 6) if isinstance(v, float) else v)
                                                  for k, v in ev.items() if not isinstance(v, list)}),
                  "best", round(best_score, 6), flush=True)
            with open(out_dir / "curve.jsonl", "a") as _cf:
                _cf.write(json.dumps({"step": steps_done, "elapsed": time.monotonic() - t0,
                                      "extension_bpb": ev["extension_bpb"],
                                      "router_bpb": ev["router_bpb"],
                                      "extension_segments": ev["extension_segments"],
                                      "router_segments": ev["router_segments"]}) + "\n")
            write_report("RUNNING")

        if a.save_every > 0 and (step + 1) % a.save_every == 0:
            save_ckpt(latest_path, steps_done, best_score, "latest")
        if a.empty_cache_every > 0 and (step + 1) % a.empty_cache_every == 0:
            torch.cuda.empty_cache()

    # final save
    save_ckpt(latest_path, steps_done, best_score, "latest_final")
    if best_score is None and not best_path.exists():
        # no eval was improved; still keep best path absent and report clearly
        pass
    write_report("JOINT_TRAIN_DONE")
    print("DONE", json.dumps({
        "status": "JOINT_TRAIN_DONE",
        "steps_done": steps_done,
        "best_score": best_score,
        "best_step": best_step,
        "elapsed": time.monotonic() - t0,
        "latest_checkpoint": str(latest_path),
        "best_checkpoint": str(best_path) if best_path.exists() else None,
    }), flush=True)


if __name__ == "__main__":
    main()
