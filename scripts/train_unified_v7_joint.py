#!/usr/bin/env python3
"""Learning-optimized v7 unified joint trainer (single checkpoint).

Reallocates the old canonical 50M base + v6 extension budget into a 50.76M
tokenizer-aware causal fusion/router head while keeping the NoTokenLM and
bytelm backbones.  One optimizer step trains backbones + tokenizer/fusion
head together with:
  * full-sequence fused bit CE
  * per-backbone auxiliary bit CE (direct backbone learning)
  * EMA-teacher bit KD (cheap head-only teacher on the same expert bits)
  * backbone-to-EMA-teacher KD
"""
from __future__ import annotations
import argparse, copy, gc, json, math, os, time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from binarylm.sscf_v7 import (
    StreamingSubwordTokenizer,
    TokenizerFusionHead,
    default_v7_head_config,
)
from binarylm.sscf_unified_v7 import (
    V7_FORMAT,
    V7UnifiedSystem,
    build_v7_models_from_config,
    bytm_dual_view_logits,
    default_v7_config,
    norm_sd,
    save_v7_checkpoint,
    set_nt_view,
)
from binarylm.sscf_joint_diff import bytes_to_bits, torch_logits_to_bit_logits
from scripts.train_unified_joint_1h import CorpusSampler, atomic_json

LN2 = math.log(2.0)


class CachedFeatureStore:
    """CPU ring buffer of detached backbone expert bits + tokenizer features.

    Used by the structured 10x replay trainer: backbones are live-updated on a
    small live batch every step, while the large tokenizer/fusion head also
    trains on many cached rows per step (head-heavy replay).
    """

    def __init__(self, capacity: int, seq_len: int, n_experts: int,
                 feat_keys: List[str], device: str = "cuda"):
        self.capacity = int(capacity)
        self.seq_len = int(seq_len)
        self.n_experts = int(n_experts)
        self.feat_keys = list(feat_keys)
        self.device = device
        self.experts = torch.empty(self.capacity, n_experts, self.seq_len, 8, dtype=torch.float16)
        self.feats = {k: torch.empty(self.capacity, self.seq_len, dtype=torch.int32) for k in self.feat_keys}
        self.y = torch.empty(self.capacity, self.seq_len, 8, dtype=torch.uint8)
        self.size = 0
        self.ptr = 0

    @torch.no_grad()
    def append(self, experts_gpu: torch.Tensor, feats_gpu: Dict[str, torch.Tensor],
               y_bits_gpu: torch.Tensor) -> None:
        ex = experts_gpu.detach().half().cpu()
        fe = {k: feats_gpu[k].detach().to(torch.int32).cpu() for k in self.feat_keys}
        yy = y_bits_gpu.detach().to(torch.uint8).cpu()
        B = ex.shape[0]
        for i in range(B):
            pos = self.ptr
            self.experts[pos].copy_(ex[i])
            for k in self.feat_keys:
                self.feats[k][pos].copy_(fe[k][i])
            self.y[pos].copy_(yy[i])
            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    @torch.no_grad()
    def sample(self, batch: int):
        if self.size <= 0 or batch <= 0:
            return None
        idx = torch.randint(0, self.size, (min(int(batch), self.size),))
        ex = self.experts[idx].to(self.device).float()
        fe = {k: self.feats[k][idx].to(self.device).long() for k in self.feat_keys}
        yy = self.y[idx].to(self.device).float()
        return ex, fe, yy


def load_backbones_from_v6(path: str, device: str = "cuda"):
    from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
    from binarylm.bytelm_local64_native import ContinuousPool4LM
    raw = torch.load(path, map_location="cpu", weights_only=False)
    ec = raw["config"]["external_hybrid"]
    bbs = ec["backbones"]
    nt_bb = next(b for b in bbs if b["kind"] == "notokenlm")
    by_bb = next(b for b in bbs if b["kind"] == "bytelm_local64")
    nt_cfg = dict(nt_bb["model_config"])
    by_cfg = dict(by_bb["model_config"])
    by_id = {str(v.get("id")): dict(v) for v in nt_bb.get("views", [])}
    nt_views = []
    for vid in ("notokenlm_ft24", "notokenlm_ft20"):
        if vid in by_id:
            v = by_id[vid]
            nt_views.append({"id": vid,
                             "theta": float(v.get("theta", 2.4163 if vid.endswith("24") else 2.0)),
                             "patch_max_len": int(v.get("patch_max_len", 16)),
                             "loc_window": int(v.get("loc_window", 32))})
    if not nt_views:
        nt_views = [{"id": "notokenlm_ft24",
                     "theta": float(nt_cfg.get("theta", 2.4163)),
                     "patch_max_len": int(nt_cfg.get("patch_max_len", 16)),
                     "loc_window": int(nt_cfg.get("loc_window", 32))}]
    nt = NoTokenGen55ForCausalLM(NoTokenGen55Config(**nt_cfg))
    by = ContinuousPool4LM(by_cfg)
    sd = raw["weights"]["external_state_dicts"]
    nt.load_state_dict(norm_sd(sd["notokenlm"]), strict=True)
    by.load_state_dict(norm_sd(sd["bytelm"]), strict=True)
    nt.to(device); by.to(device)
    return nt, by, nt_cfg, by_cfg, nt_views


def nt_logits_checkpointed(nt: nn.Module, view: Dict[str, Any], seg_prev: torch.Tensor,
                           gradient_checkpointing: bool = True) -> torch.Tensor:
    """Run one NT view; optionally checkpoint the full NT graph to save memory.

    The view config is set inside the checkpointed closure so recomputation in
    backward uses the correct theta even though both views share one model.
    """
    def fn(inp, dummy):
        set_nt_view(nt, view)
        if inp.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return nt(input_ids=inp).logits + 0.0 * dummy
        return nt(input_ids=inp).logits + 0.0 * dummy
    if gradient_checkpointing and torch.is_grad_enabled():
        dummy = torch.zeros((), device=seg_prev.device, dtype=torch.float32, requires_grad=True)
        return torch.utils.checkpoint.checkpoint(fn, seg_prev, dummy, use_reentrant=False)
    set_nt_view(nt, view)
    return nt(input_ids=seg_prev).logits


@torch.no_grad()
def evaluate_v7(nt: nn.Module, by: nn.Module, head: TokenizerFusionHead,
                tokenizer: StreamingSubwordTokenizer, calib_np: np.ndarray,
                nt_views: List[Dict[str, Any]], windows: List[int], device: str = "cuda") -> Dict[str, Any]:
    was = [nt.training, by.training, head.training]
    nt.eval(); by.eval(); head.eval()
    try:
        feats_np = tokenizer.encode_features(calib_np)
        feats = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.int64)).to(device) for k, v in feats_np.items()}
        seg = torch.from_numpy(calib_np.astype(np.int64)).to(device)
        target = seg[:, 1:]
        nt_bits_list = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dual = bytm_dual_view_logits(by, seg, windows)
        for idx, view in enumerate(nt_views):
            set_nt_view(nt, view)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                nt_lg = nt(input_ids=seg[:, :-1]).logits
            nt_bits_list.append(torch_logits_to_bit_logits(nt_lg, target, head.expert_temp(idx)))
        n_nt = len(nt_views)
        by56 = torch_logits_to_bit_logits(dual[int(windows[0])][:, 1:], target, head.expert_temp(n_nt))
        by64 = torch_logits_to_bit_logits(dual[int(windows[1])][:, 1:], target, head.expert_temp(n_nt + 1))
        experts = torch.stack(nt_bits_list + [by56, by64], dim=1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out, aux = head(experts, feats, return_aux=True)
        out = out.float()
        B, T = seg.shape
        first_lg = head.first_byte_logits.view(1, 1, 256).expand(B, 1, 256)
        first_bits = torch_logits_to_bit_logits(first_lg, seg[:, :1], 1.0)
        full_out = torch.cat([first_bits, out], dim=1)
        y_full = bytes_to_bits(seg)
        y = bytes_to_bits(target)
        per = []
        for j in range(B):
            per.append(float(F.binary_cross_entropy_with_logits(full_out[j], y_full[j]).item() / LN2 * 8.0))
        ex_per = []
        for e in range(experts.shape[1]):
            ex_per.append(float(F.binary_cross_entropy_with_logits(experts[:, e].float(), y).item() / LN2 * 8.0))
        return {"bpb": float(np.mean(per)), "segments": per, "expert_bpb": ex_per,
                "first_byte_bpb": float(F.binary_cross_entropy_with_logits(first_bits, y_full[:, :1]).item() / LN2 * 8.0),
                "gate_weights_mean": [float(x) for x in aux["gate_weights_mean"].cpu().tolist()],
                "gate_entropy": float(aux["gate_entropy"].cpu())}
    finally:
        nt.train(was[0]); by.train(was[1]); head.train(was[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6-checkpoint", default="/home/ubuntu/data/ckpt/sscf_unified_external_byte_joint_hour2_best.pt")
    ap.add_argument("--tokenizer", default="/home/ubuntu/data/v7_tokenizer.json")
    ap.add_argument("--resume-v7", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--wiki-train", default="/home/ubuntu/data/v3data/wiki.train.raw")
    ap.add_argument("--general-dir", default="/home/ubuntu/data/general_train")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--wiki-weight", type=float, default=0.5)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--cal-lo", type=int, default=17_500_000)
    ap.add_argument("--cal-hi", type=int, default=17_508_192)
    ap.add_argument("--lr-head", type=float, default=3e-4)
    ap.add_argument("--lr-nt", type=float, default=2e-6)
    ap.add_argument("--lr-bytelm", type=float, default=2e-6)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--weight-decay-head", type=float, default=0.01)
    ap.add_argument("--weight-decay-backbone", type=float, default=0.01)
    ap.add_argument("--aux-ce-weights", default="0.20,0.20,0.15,0.15")
    ap.add_argument("--kd-weight", type=float, default=0.3)
    ap.add_argument("--expert-kd-weight", type=float, default=0.05)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--no-head-grad-checkpoint", action="store_true")
    ap.add_argument("--no-nt-grad-checkpoint", action="store_true")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--empty-cache-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7207)
    ap.add_argument("--skip-init-eval", action="store_true")
    ap.add_argument("--cached-batch", type=int, default=0,
                    help="structured 10x replay: extra cached rows sent through the fusion head each step")
    ap.add_argument("--cache-capacity", type=int, default=8192,
                    help="CPU ring-buffer capacity in rows for cached replay")
    ap.add_argument("--alternate-nt-views", action="store_true",
                    help="run one shared-weight NT view per live step and fill other NT slots detached")
    a = ap.parse_args()

    t0 = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    if a.resume_v7:
        sysv = V7UnifiedSystem(a.resume_v7, device=device, verbose=True)
        nt, by, head, tok = sysv.nt_model, sysv.byt_model, sysv.head, sysv.tokenizer
        config = copy.deepcopy(sysv.config)
        nt_views = [dict(v) for v in sysv.nt_views]
        windows = [int(sysv.windows["bytelm56"]), int(sysv.windows["static64"])]
        nt_cfg = config["backbones"]["notokenlm"]["model_config"]
        by_cfg = config["backbones"]["bytelm"]["model_config"]
    else:
        nt, by, nt_cfg, by_cfg, nt_views = load_backbones_from_v6(a.v6_checkpoint, device=device)
        tok = StreamingSubwordTokenizer.from_json(a.tokenizer)
        n_exp = len(nt_views) + 2
        hcfg = default_v7_head_config(n_exp)
        hcfg["gradient_checkpointing"] = not bool(a.no_head_grad_checkpoint)
        head = TokenizerFusionHead(hcfg).to(device)
        windows = [56, 64]
        config = default_v7_config(nt_cfg, by_cfg, tok.to_dict(), hcfg, nt_views=nt_views)

    head.set_gradient_checkpointing(not bool(a.no_head_grad_checkpoint))
    # Enable joint training of all components; NT discrete patcher stays frozen.
    for mod in (nt, by, head):
        mod.train()
        for p in mod.parameters():
            p.requires_grad_(True)
    for p in nt.patcher.parameters():
        p.requires_grad_(False); p.grad = None

    aux_w = [float(x) for x in str(a.aux_ce_weights).split(",") if x.strip()]
    if len(aux_w) != len(nt_views) + 2:
        raise ValueError(f"aux-ce-weights must have {len(nt_views) + 2} comma-separated values")
    print("V7_SETUP", json.dumps({
        "params_total": sum(p.numel() for p in nt.parameters()) + sum(p.numel() for p in by.parameters()) + sum(p.numel() for p in head.parameters()),
        "params_nt": sum(p.numel() for p in nt.parameters()),
        "params_bytelm": sum(p.numel() for p in by.parameters()),
        "params_head": sum(p.numel() for p in head.parameters()),
        "orig_budget": 570927620,
        "nt_views": nt_views, "windows": windows,
        "nt_grad_checkpoint": not bool(a.no_nt_grad_checkpoint),
        "tokenizer_vocab": tok.n_vocab,
        "grad_checkpoint_head": head.gradient_checkpointing,
        "ema_decay": a.ema_decay,
        "aux_ce_weights": aux_w,
        "kd_weight": a.kd_weight,
        "expert_kd_weight": a.expert_kd_weight,
        "lrs": {"head": a.lr_head, "nt": a.lr_nt, "bytelm": a.lr_bytelm},
    }), flush=True)

    # EMA teacher of the (cheap) fusion head: same expert bits/features, no extra backbone forward.
    ema_head = copy.deepcopy(head).to(device)
    ema_head.eval()
    for p in ema_head.parameters():
        p.requires_grad_(False)
    for p in ema_head.parameters():
        p.grad = None

    sam = SimpleNamespace(seq=a.seq, wiki_weight=a.wiki_weight, seed=a.seed,
                          wiki_train=a.wiki_train, general_dir=a.general_dir,
                          cal_lo=a.cal_lo, cal_hi=a.cal_hi, holdout_bytes=a.holdout_bytes)
    sampler = CorpusSampler(sam)
    calib_np = sampler.calib.astype(np.uint8)
    eval_report: Dict[str, Any] = {}
    if not a.skip_init_eval:
        te = time.monotonic()
        ev0 = evaluate_v7(nt, by, head, tok, calib_np, nt_views, windows, device=device)
        ev0["sec"] = time.monotonic() - te
        eval_report["initial"] = ev0
        print("INIT_EVAL", json.dumps(ev0), flush=True)
    init_ev = eval_report.get("initial")
    best_score = float(init_ev["bpb"]) if init_ev is not None else None
    best_step = 0 if init_ev is not None else -1

    opt = torch.optim.AdamW([
        {"name": "head", "params": [p for p in head.parameters() if p.requires_grad],
         "lr": a.lr_head, "weight_decay": a.weight_decay_head},
        {"name": "notokenlm", "params": [p for p in nt.parameters() if p.requires_grad],
         "lr": a.lr_nt, "weight_decay": a.weight_decay_backbone},
        {"name": "bytelm", "params": [p for p in by.parameters() if p.requires_grad],
         "lr": a.lr_bytelm, "weight_decay": a.weight_decay_backbone},
    ], betas=(0.9, 0.95), eps=1e-8, fused=True)
    base_lrs = {g["name"]: float(g["lr"]) for g in opt.param_groups}

    def lr_scale(step: int) -> float:
        if step < a.warmup:
            return float(step + 1) / float(max(1, a.warmup))
        if a.time_limit > 0:
            prog = min(1.0, max(0.0, (time.monotonic() - t0) / max(1.0, a.time_limit)))
        else:
            prog = min(1.0, max(0.0, (step - a.warmup) / max(1, a.steps - a.warmup)))
        return float(a.min_lr_frac + (1.0 - a.min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    history: List[Dict[str, Any]] = []
    latest_path = out_dir / "sscf_unified_v7_latest.pt"
    best_path = out_dir / "sscf_unified_v7_best.pt"
    report_path = out_dir / "v7_train_report.json"
    steps_done = 0

    def write_report(status: str):
        rep = {"status": status, "out_dir": str(out_dir), "best_score": best_score,
               "best_step": best_step, "steps_done": steps_done, "batch": a.batch, "seq": a.seq,
               "time_limit": a.time_limit, "lrs": base_lrs, "eval": eval_report,
               "history": history[-200:], "elapsed": time.monotonic() - t0,
               "best_checkpoint": str(best_path) if best_path.exists() else None,
               "latest_checkpoint": str(latest_path) if latest_path.exists() else None}
        atomic_json(rep, report_path)

    def save_ckpt(path: Path, step: int, score: Optional[float], tag: str):
        ts = time.monotonic()
        meta = {"step": step, "tag": tag, "score_train_calib_bpb": score,
                "elapsed_sec": time.monotonic() - t0, "params_total": None,
                "format": V7_FORMAT}
        save_v7_checkpoint(str(path), config, nt, by, head, meta)
        print("SAVED", tag, str(path), "step", step, "sec", round(time.monotonic() - ts, 1), flush=True)

    ema_params = list(ema_head.parameters())
    head_params = list(head.parameters())
    feat_keys = ["prev_byte", "partial_id", "partial_len", "last_tok1", "last_tok2"]
    cache = None
    if a.cached_batch > 0:
        cache = CachedFeatureStore(a.cache_capacity, a.seq - 1, len(nt_views) + 2, feat_keys, device=device)
        print("REPLAY_CACHE_ENABLED", json.dumps({"cached_batch": a.cached_batch,
              "capacity": a.cache_capacity, "alternate_nt_views": bool(a.alternate_nt_views)}), flush=True)

    for step in range(a.steps):
        if a.time_limit > 0 and time.monotonic() - t0 > a.time_limit:
            print("TIME_LIMIT step", step, flush=True); break
        ts = time.monotonic()
        seg_cpu, wflags = sampler.sample_batch(a.batch)
        seg_np = seg_cpu.numpy().astype(np.uint8)
        feats_np = tok.encode_features(seg_np)
        feats = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.int64)).to(device) for k, v in feats_np.items()}
        seg = seg_cpu.to(device)
        target = seg[:, 1:]
        L = int(target.shape[1])
        y = bytes_to_bits(target)
        B_live = int(seg.shape[0])
        n_nt = len(nt_views)
        E = n_nt + 2

        nt_bits_list = []
        nt_ckpt = not bool(a.no_nt_grad_checkpoint)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dual = bytm_dual_view_logits(by, seg, windows)
        if a.alternate_nt_views and n_nt > 1:
            active_idx = step % n_nt
            view = nt_views[active_idx]
            if nt_ckpt:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    nt_lg = nt_logits_checkpointed(nt, view, seg[:, :-1], True)
            else:
                set_nt_view(nt, view)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    nt_lg = nt(input_ids=seg[:, :-1]).logits
            for idx in range(n_nt):
                if idx == active_idx:
                    nt_bits_list.append(torch_logits_to_bit_logits(nt_lg, target, head.expert_temp(idx)))
                else:
                    with torch.no_grad():
                        nt_bits_list.append(torch_logits_to_bit_logits(nt_lg.detach(), target, head.expert_temp(idx).detach()))
        else:
            for idx, view in enumerate(nt_views):
                if nt_ckpt:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        nt_lg = nt_logits_checkpointed(nt, view, seg[:, :-1], True)
                else:
                    set_nt_view(nt, view)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        nt_lg = nt(input_ids=seg[:, :-1]).logits
                nt_bits_list.append(torch_logits_to_bit_logits(nt_lg, target, head.expert_temp(idx)))
        by56_bits = torch_logits_to_bit_logits(dual[windows[0]][:, 1:], target, head.expert_temp(n_nt))
        by64_bits = torch_logits_to_bit_logits(dual[windows[1]][:, 1:], target, head.expert_temp(n_nt + 1))
        experts = torch.stack(nt_bits_list + [by56_bits, by64_bits], dim=1)

        # Optional structured 10x replay: sample detached cached rows for the head
        cached = cache.sample(a.cached_batch) if (cache is not None) else None
        B_cached = 0
        if cached is not None:
            ex_c, feats_c, y_c = cached
            B_cached = int(ex_c.shape[0])
            experts_all = torch.cat([experts, ex_c], dim=0)
            feats_all = {k: torch.cat([feats[k], feats_c[k]], dim=0) for k in feat_keys}
            y_all = torch.cat([y, y_c], dim=0)
        else:
            experts_all = experts
            feats_all = feats
            y_all = y

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_bits, aux = head(experts_all, feats_all, return_aux=True)
        out_bits = out_bits.float()
        ce = F.binary_cross_entropy_with_logits(out_bits, y_all)
        # protocol-aligned first-byte unconditional distribution (byte 0 has no prefix)
        first_lg = head.first_byte_logits.view(1, 1, 256).expand(B_live, 1, 256)
        first_bits = torch_logits_to_bit_logits(first_lg, seg[:, :1], 1.0)
        y_first = bytes_to_bits(seg[:, :1])
        ce_first = F.binary_cross_entropy_with_logits(first_bits, y_first)
        ce = ce + 0.05 * ce_first
        aux_ce = sum(w * F.binary_cross_entropy_with_logits(experts[:, e].float(), y) for e, w in enumerate(aux_w))

        # EMA teacher (head-only forward on detached expert bits/features)
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                teacher_bits = ema_head(experts_all.detach(), feats_all)
            teacher_bits = teacher_bits.float()
            teacher_prob = torch.sigmoid(teacher_bits)
        kd = F.binary_cross_entropy_with_logits(out_bits, teacher_prob)
        teacher_prob_live = teacher_prob[:B_live]
        exp_kd = sum(F.binary_cross_entropy_with_logits(experts[:, e].float(), teacher_prob_live)
                     for e in range(E)) / float(E)
        loss = ce + aux_ce + float(a.kd_weight) * kd + float(a.expert_kd_weight) * exp_kd
        # append live rows to replay cache after use (detached CPU copies)
        if cache is not None:
            cache.append(experts, feats, y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norms = {}
        for g in opt.param_groups:
            gn = torch.nn.utils.clip_grad_norm_(g["params"], 1.0)
            grad_norms[g["name"]] = float(gn.detach().cpu()) if torch.is_tensor(gn) else float(gn)
        scale = lr_scale(step)
        for g in opt.param_groups:
            g["lr"] = base_lrs[g["name"]] * scale
        opt.step()
        # EMA update (head only, ~50M params)
        with torch.no_grad():
            d = float(a.ema_decay)
            for pe, p in zip(ema_params, head_params):
                pe.mul_(d).add_(p, alpha=1.0 - d)
        steps_done = step + 1
        dt = time.monotonic() - ts

        if step % a.log_every == 0 or step == 0:
            rec = {
                "step": steps_done, "loss": float(loss.detach().cpu()),
                "ce": float(ce.detach().cpu()), "aux_ce": float(aux_ce.detach().cpu()),
                "kd": float(kd.detach().cpu()), "exp_kd": float(exp_kd.detach().cpu()),
                "gate_entropy": float(aux["gate_entropy"].detach().cpu()),
                "gate_weights": [float(x) for x in aux["gate_weights_mean"].detach().cpu().tolist()],
                "lr_scale": scale, "sec": dt, "elapsed": time.monotonic() - t0,
                "mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                "live_rows": B_live, "cached_rows": B_cached,
                "cache_size": int(cache.size) if cache is not None else 0,
                "eff_bytes_per_sec": float((B_live + B_cached) * (L + 1)) / max(dt, 1e-6),
                "expert_temps": [float(head.expert_temp(e).detach().cpu()) for e in range(E)],
            }
            history.append(rec)
            print("STEP", step, json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items() if k != "gate_weights"}),
                  "gw", [round(x, 3) for x in rec["gate_weights"]],
                  "gn", {k: round(v, 3) for k, v in grad_norms.items()}, flush=True)
            write_report("RUNNING")

        del seg_cpu, seg_np, feats_np, feats, seg, target, y, nt_lg, dual
        del nt_bits_list, by56_bits, by64_bits, experts, out_bits, ce, aux_ce, teacher_bits, teacher_prob
        del kd, exp_kd, loss, aux
        if cached is not None:
            del experts_all, feats_all, y_all, ex_c, feats_c, y_c, teacher_prob_live
        else:
            del experts_all, feats_all, y_all

        if a.eval_every > 0 and (step + 1) % a.eval_every == 0:
            te = time.monotonic()
            ev = evaluate_v7(nt, by, head, tok, calib_np, nt_views, windows, device=device)
            ev["step"] = steps_done; ev["sec"] = time.monotonic() - te
            eval_report[f"step_{steps_done}"] = ev
            score = float(ev["bpb"])
            improved = best_score is None or score < best_score - 2e-5
            if improved:
                best_score = score; best_step = steps_done
                save_ckpt(best_path, steps_done, score, "best")
            print("EVAL", steps_done, json.dumps({k: (round(v, 6) if isinstance(v, float) else v)
                                                  for k, v in ev.items() if not isinstance(v, list)}),
                  "best", round(best_score, 6), flush=True)
            write_report("RUNNING")
        if a.save_every > 0 and (step + 1) % a.save_every == 0:
            save_ckpt(latest_path, steps_done, best_score, "latest")
        if a.empty_cache_every > 0 and (step + 1) % a.empty_cache_every == 0:
            torch.cuda.empty_cache()

    save_ckpt(latest_path, steps_done, best_score, "latest_final")
    write_report("V7_JOINT_TRAIN_DONE")
    print("DONE", json.dumps({"status": "V7_JOINT_TRAIN_DONE", "steps_done": steps_done,
                              "best_score": best_score, "best_step": best_step,
                              "elapsed": time.monotonic() - t0,
                              "best_checkpoint": str(best_path) if best_path.exists() else None,
                              "latest_checkpoint": str(latest_path)}), flush=True)


if __name__ == "__main__":
    main()
