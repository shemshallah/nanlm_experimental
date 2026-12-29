#!/usr/bin/env python3
"""SSCF v8 joint trainer: strong NoTokenLM + fast shared-bytelm views.

Restores the pretrained NoTokenLM expert inside the original 570.9M budget and
supports alternating its two theta views (ft24 / ft20): one live NT view per
step updates the shared NT weights; the inactive NT expert slot is filled
detached from the same logits.  Bytelm dual windows (56/64) and the 50.8M
tokenizer/fusion head are live every step.
"""
from __future__ import annotations
import argparse, copy, json, math, os, time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from binarylm.bytelm_local64_native import ContinuousPool4LM
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM
from binarylm.sscf_v7 import StreamingSubwordTokenizer, TokenizerFusionHead, default_v7_head_config
from binarylm.sscf_unified_v7 import bytm_dual_view_logits, norm_sd, set_nt_view
from binarylm.sscf_unified_v8 import (
    DEFAULT_NT_VIEWS,
    V8_FORMAT,
    V8UnifiedSystem,
    default_v8_config,
    save_v8_checkpoint,
)
from binarylm.sscf_joint_diff import bytes_to_bits, torch_logits_to_bit_logits
from scripts.train_unified_joint_1h import CorpusSampler, atomic_json

LN2 = math.log(2.0)


def nt_logits_checkpointed(nt: nn.Module, view: Dict[str, Any], seg_prev: torch.Tensor,
                           gradient_checkpointing: bool = True) -> torch.Tensor:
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
def evaluate_v8(nt: nn.Module, byt: nn.Module, head: TokenizerFusionHead,
                tokenizer: StreamingSubwordTokenizer, calib_np: np.ndarray,
                nt_views: List[Dict[str, Any]], device: str = "cuda") -> Dict[str, Any]:
    was = [nt.training, byt.training, head.training]
    nt.eval(); byt.eval(); head.eval()
    try:
        feats_np = tokenizer.encode_features(calib_np)
        feats = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.int64)).to(device)
                 for k, v in feats_np.items()}
        seg = torch.from_numpy(calib_np.astype(np.int64)).to(device)
        target = seg[:, 1:]
        bits = []
        for idx, view in enumerate(nt_views[:2]):
            set_nt_view(nt, view)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                nt_lg = nt(input_ids=seg[:, :-1]).logits
            bits.append(torch_logits_to_bit_logits(nt_lg, target, head.expert_temp(idx)))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dbyt = bytm_dual_view_logits(byt, seg, [56, 64])
        bits.append(torch_logits_to_bit_logits(dbyt[56][:, 1:], target, head.expert_temp(2)))
        bits.append(torch_logits_to_bit_logits(dbyt[64][:, 1:], target, head.expert_temp(3)))
        experts = torch.stack(bits, dim=1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out, aux = head(experts, feats, return_aux=True)
        out = out.float()
        B, T = seg.shape
        first_lg = head.first_byte_logits.view(1, 1, 256).expand(B, 1, 256)
        first_bits = torch_logits_to_bit_logits(first_lg, seg[:, :1], 1.0)
        full_out = torch.cat([first_bits, out], dim=1)
        y_full = bytes_to_bits(seg)
        y = y_full[:, 1:]
        per = [float(F.binary_cross_entropy_with_logits(full_out[j], y_full[j]).item() / LN2 * 8.0)
               for j in range(B)]
        ex_per = [float(F.binary_cross_entropy_with_logits(experts[:, e].float(), y).item() / LN2 * 8.0)
                  for e in range(4)]
        return {"bpb": float(np.mean(per)), "segments": per, "expert_bpb": ex_per,
                "first_byte_bpb": float(F.binary_cross_entropy_with_logits(first_bits, y_full[:, :1]).item() / LN2 * 8.0),
                "gate_weights_mean": [float(x) for x in aux["gate_weights_mean"].cpu().tolist()],
                "gate_entropy": float(aux["gate_entropy"].cpu())}
    finally:
        nt.train(was[0]); byt.train(was[1]); head.train(was[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-v7", default="/home/ubuntu/data/v7_halfhour1/sscf_unified_v7_best.pt")
    ap.add_argument("--resume-v8", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--wiki-train", default="/home/ubuntu/data/v3data/wiki.train.raw")
    ap.add_argument("--general-dir", default="/home/ubuntu/data/general_train")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--wiki-weight", type=float, default=0.5)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--cal-lo", type=int, default=17_500_000)
    ap.add_argument("--cal-hi", type=int, default=17_508_192)
    ap.add_argument("--lr-head", type=float, default=1e-4)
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
    ap.add_argument("--alternate-nt-views", dest="alternate_nt_views", action="store_true", default=True)
    ap.add_argument("--no-alternate-nt-views", dest="alternate_nt_views", action="store_false")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--empty-cache-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=8207)
    ap.add_argument("--skip-init-eval", action="store_true")
    a = ap.parse_args()

    t0 = time.monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    if a.resume_v8:
        sysv = V8UnifiedSystem(a.resume_v8, device=device, verbose=True)
        nt, byt, head, tok = sysv.nt_model, sysv.byt_model, sysv.head, sysv.tokenizer
        config = copy.deepcopy(sysv.config)
        nt_views = [dict(v) for v in sysv.nt_views[:2]]
    else:
        raw = torch.load(a.init_v7, map_location="cpu", weights_only=False)
        v7cfg = raw["config"]
        tok = StreamingSubwordTokenizer.from_dict(v7cfg["tokenizer"])
        nt_cfg_path = dict(v7cfg["backbones"]["notokenlm"]["model_config"])
        by_cfg_path = dict(v7cfg["backbones"]["bytelm"]["model_config"])
        nt = NoTokenGen55ForCausalLM(NoTokenGen55Config(**nt_cfg_path))
        byt = ContinuousPool4LM(by_cfg_path)
        nt.load_state_dict(norm_sd(raw["weights"]["notokenlm"]), strict=True)
        byt.load_state_dict(norm_sd(raw["weights"]["bytelm"]), strict=True)
        nt_views = [dict(v) for v in (v7cfg["backbones"]["notokenlm"].get("views") or DEFAULT_NT_VIEWS)]
        by_id = {str(v.get("id")): v for v in nt_views}
        nt_views = []
        for vid in ("notokenlm_ft24", "notokenlm_ft20"):
            if vid in by_id:
                nt_views.append({"id": vid, "theta": float(by_id[vid].get("theta", 2.4163 if vid.endswith("24") else 2.0)),
                                 "patch_max_len": int(by_id[vid].get("patch_max_len", 16)),
                                 "loc_window": int(by_id[vid].get("loc_window", 32))})
        if not nt_views:
            nt_views = copy.deepcopy(DEFAULT_NT_VIEWS)
        head_cfg = default_v7_head_config(4)
        head = TokenizerFusionHead(head_cfg)
        hm, hu = head.load_state_dict(norm_sd(raw["weights"]["head"]), strict=False)
        if hu or (set(hm) - {"first_byte_logits"}):
            raise RuntimeError(f"v7 head mismatch when init v8: missing={hm[:5]} unexpected={hu[:5]}")
        config = default_v8_config(nt_cfg_path, by_cfg_path, nt_views, tok.to_dict(), head.cfg)
        nt.to(device); byt.to(device); head.to(device)

    head.set_gradient_checkpointing(not bool(a.no_head_grad_checkpoint))
    for mod in (nt, byt, head):
        mod.train()
        for p in mod.parameters():
            p.requires_grad_(True)
    for p in nt.patcher.parameters():
        p.requires_grad_(False); p.grad = None

    aux_w = [float(x) for x in str(a.aux_ce_weights).split(",") if x.strip()]
    if len(aux_w) != 4:
        raise ValueError("aux-ce-weights must have 4 values")
    params_total = sum(p.numel() for p in nt.parameters()) + sum(p.numel() for p in byt.parameters()) + sum(p.numel() for p in head.parameters())
    if params_total > 570_927_620:
        raise RuntimeError(f"v8 exceeds original parameter budget: {params_total}")
    print("V8_SETUP", json.dumps({
        "params_total": params_total, "params_nt": sum(p.numel() for p in nt.parameters()),
        "params_bytelm": sum(p.numel() for p in byt.parameters()),
        "params_head": sum(p.numel() for p in head.parameters()), "orig_budget": 570927620,
        "nt_views": nt_views, "experts": config.get("expert_order"),
        "alternate_nt_views": bool(a.alternate_nt_views),
        "nt_grad_checkpoint": not bool(a.no_nt_grad_checkpoint),
        "tokenizer_vocab": tok.n_vocab,
        "lrs": {"head": a.lr_head, "nt": a.lr_nt, "bytelm": a.lr_bytelm},
    }), flush=True)

    ema_head = copy.deepcopy(head).to(device).eval()
    for p in ema_head.parameters():
        p.requires_grad_(False); p.grad = None
    ema_params = list(ema_head.parameters())
    head_params = list(head.parameters())
    sam = SimpleNamespace(seq=a.seq, wiki_weight=a.wiki_weight, seed=a.seed,
                          wiki_train=a.wiki_train, general_dir=a.general_dir,
                          cal_lo=a.cal_lo, cal_hi=a.cal_hi, holdout_bytes=a.holdout_bytes)
    sampler = CorpusSampler(sam)
    calib_np = sampler.calib.astype(np.uint8)
    eval_report: Dict[str, Any] = {}
    if not a.skip_init_eval:
        te = time.monotonic()
        ev0 = evaluate_v8(nt, byt, head, tok, calib_np, nt_views, device=device)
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
        {"name": "bytelm", "params": [p for p in byt.parameters() if p.requires_grad],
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
    latest_path = out_dir / "sscf_unified_v8_latest.pt"
    best_path = out_dir / "sscf_unified_v8_best.pt"
    report_path = out_dir / "v8_train_report.json"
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
                "elapsed_sec": time.monotonic() - t0, "params_total": params_total,
                "format": V8_FORMAT}
        save_v8_checkpoint(str(path), config, nt, byt, head, meta)
        print("SAVED", tag, str(path), "step", step, "sec", round(time.monotonic() - ts, 1), flush=True)

    for step in range(a.steps):
        if a.time_limit > 0 and time.monotonic() - t0 > a.time_limit:
            print("TIME_LIMIT step", step, flush=True); break
        ts = time.monotonic()
        seg_cpu, wflags = sampler.sample_batch(a.batch)
        seg_np = seg_cpu.numpy().astype(np.uint8)
        feats_np = tok.encode_features(seg_np)
        feats = {k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.int64)).to(device)
                 for k, v in feats_np.items()}
        seg = seg_cpu.to(device)
        target = seg[:, 1:]
        y = bytes_to_bits(target)
        B, T = seg.shape
        nt_ckpt = not bool(a.no_nt_grad_checkpoint)
        nt_bits = []
        active_vid = None
        if a.alternate_nt_views and len(nt_views) > 1:
            active_idx = step % len(nt_views)
            view = nt_views[active_idx]
            active_vid = str(view.get("id", active_idx))
            if nt_ckpt:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    nt_lg = nt_logits_checkpointed(nt, view, seg[:, :-1], True)
            else:
                set_nt_view(nt, view)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    nt_lg = nt(input_ids=seg[:, :-1]).logits
            for idx in range(len(nt_views)):
                if idx == active_idx:
                    nt_bits.append(torch_logits_to_bit_logits(nt_lg, target, head.expert_temp(idx)))
                else:
                    with torch.no_grad():
                        nt_bits.append(torch_logits_to_bit_logits(nt_lg.detach(), target, head.expert_temp(idx).detach()))
        else:
            for idx, view in enumerate(nt_views):
                if nt_ckpt:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        nt_lg = nt_logits_checkpointed(nt, view, seg[:, :-1], True)
                else:
                    set_nt_view(nt, view)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        nt_lg = nt(input_ids=seg[:, :-1]).logits
                nt_bits.append(torch_logits_to_bit_logits(nt_lg, target, head.expert_temp(idx)))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dbyt = bytm_dual_view_logits(byt, seg, [56, 64])
        byt56 = torch_logits_to_bit_logits(dbyt[56][:, 1:], target, head.expert_temp(2))
        byt64 = torch_logits_to_bit_logits(dbyt[64][:, 1:], target, head.expert_temp(3))
        experts = torch.stack(nt_bits + [byt56, byt64], dim=1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_bits, aux = head(experts, feats, return_aux=True)
        out_bits = out_bits.float()
        ce = F.binary_cross_entropy_with_logits(out_bits, y)
        first_lg = head.first_byte_logits.view(1, 1, 256).expand(B, 1, 256)
        first_bits = torch_logits_to_bit_logits(first_lg, seg[:, :1], 1.0)
        ce = ce + 0.05 * F.binary_cross_entropy_with_logits(first_bits, bytes_to_bits(seg[:, :1]))
        aux_ce = sum(w * F.binary_cross_entropy_with_logits(experts[:, e].float(), y)
                     for e, w in enumerate(aux_w))
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                teacher_bits = ema_head(experts.detach(), feats)
            teacher_bits = teacher_bits.float()
            teacher_prob = torch.sigmoid(teacher_bits)
        kd = F.binary_cross_entropy_with_logits(out_bits, teacher_prob)
        exp_kd = sum(F.binary_cross_entropy_with_logits(experts[:, e].float(), teacher_prob)
                     for e in range(4)) / 4.0
        loss = ce + aux_ce + float(a.kd_weight) * kd + float(a.expert_kd_weight) * exp_kd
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
        with torch.no_grad():
            d = float(a.ema_decay)
            for pe, p in zip(ema_params, head_params):
                pe.mul_(d).add_(p, alpha=1.0 - d)
        steps_done = step + 1
        dt = time.monotonic() - ts
        if step % a.log_every == 0 or step == 0:
            rec = {"step": steps_done, "loss": float(loss.detach().cpu()),
                   "ce": float(ce.detach().cpu()), "aux_ce": float(aux_ce.detach().cpu()),
                   "kd": float(kd.detach().cpu()), "exp_kd": float(exp_kd.detach().cpu()),
                   "gate_entropy": float(aux["gate_entropy"].detach().cpu()),
                   "gate_weights": [float(x) for x in aux["gate_weights_mean"].detach().cpu().tolist()],
                   "active_nt": active_vid, "lr_scale": scale, "sec": dt,
                   "elapsed": time.monotonic() - t0,
                   "mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                   "bytes_per_sec": float(B * T) / max(dt, 1e-6),
                   "expert_temps": [float(head.expert_temp(e).detach().cpu()) for e in range(4)]}
            history.append(rec)
            print("STEP", step, json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items() if k != "gate_weights"}),
                  "gw", [round(x, 3) for x in rec["gate_weights"]],
                  "gn", {k: round(v, 3) for k, v in grad_norms.items()}, flush=True)
            write_report("RUNNING")
        del seg_cpu, seg_np, feats_np, feats, seg, target, y, nt_lg, nt_bits, dbyt, byt56, byt64
        del experts, out_bits, ce, aux_ce, teacher_bits, teacher_prob, kd, exp_kd, loss, aux, first_bits
        if a.eval_every > 0 and (step + 1) % a.eval_every == 0:
            te = time.monotonic()
            ev = evaluate_v8(nt, byt, head, tok, calib_np, nt_views, device=device)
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
    write_report("V8_JOINT_TRAIN_DONE")
    print("DONE", json.dumps({"status": "V8_JOINT_TRAIN_DONE", "steps_done": steps_done,
                              "best_score": best_score, "best_step": best_step,
                              "elapsed": time.monotonic() - t0,
                              "best_checkpoint": str(best_path) if best_path.exists() else None,
                              "latest_checkpoint": str(latest_path)}), flush=True)


if __name__ == "__main__":
    main()
