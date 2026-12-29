#!/usr/bin/env python3
"""Optimized reasoning-focused one-hour compatible bytelm continuation trainer.

Optimizations: bf16 autocast, fused AdamW, batch24 x 2048 byte chunks, weighted
reasoning mix, teacher KD only on Wiki replay rows, lightweight eval/saves.
Also supports --time-limit and --steps for smoke tests.
"""
from __future__ import annotations
import argparse, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.bytelm_local64_native import ContinuousPool4LM


def atomic_save(obj, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp); os.replace(tmp, path)


def atomic_json(obj, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n"); os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--wiki-train", required=True)
    ap.add_argument("--general-dir", required=True)
    ap.add_argument("--valid-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch-chunks", type=int, default=24)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--min-lr", type=float, default=5e-7)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7011)
    ap.add_argument("--kd-weight", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--gen-eval-every", type=int, default=600)
    ap.add_argument("--save-latest-every", type=int, default=1000)
    ap.add_argument("--gen-segments", type=int, default=2)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    ap.add_argument("--wiki-weight", type=float, default=0.35)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--cal-lo", type=int, default=17_500_000)
    ap.add_argument("--cal-hi", type=int, default=17_508_192)
    a = ap.parse_args()
    t0 = time.monotonic(); os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    cfg = {"d_model": 1024, "n_heads": 16, "n_layers": 26, "ffn_mult": 4, "dropout": 0.0,
           "pool_factor": 4, "vocab_size": 256, "max_len": 2048, "pos_type": "rope", "local_window": 64}
    b = torch.load(a.init, map_location="cpu", weights_only=False)
    sd = b.get("model_state_dict", b.get("state_dict", b)) if isinstance(b, dict) else b
    if any(str(k).startswith(("module.", "_orig_mod.")) for k in sd):
        d = {}
        for k, v in sd.items():
            n = str(k)
            while n.startswith(("module.", "_orig_mod.")): n = n.split(".", 1)[1]
            d[n] = v
        sd = d
    model = ContinuousPool4LM(cfg); model.load_state_dict(sd, strict=True); model.cuda().train()
    teacher = None
    if a.kd_weight > 0:
        teacher = ContinuousPool4LM(cfg); teacher.half(); teacher.load_state_dict(sd, strict=True); teacher.cuda().eval()
        for p in teacher.parameters(): p.requires_grad_(False)
    del sd, b; torch.cuda.empty_cache()
    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8); Lraw = len(raw)
    general = []
    w = {"code_extra": 0.14, "code": 0.10, "openwebmath": 0.11, "finemath": 0.11,
         "ultrachat": 0.07, "fineweb_edu": 0.07, "fineweb": 0.05}
    for n, wt in w.items():
        fp = Path(a.general_dir) / f"train_{n}.raw"
        if fp.exists():
            arr = np.memmap(fp, mode="r", dtype=np.uint8)
            if len(arr) >= a.seq + 1: general.append((n, wt, arr))
    tw = sum(x[1] for x in general)
    if tw <= 0:
        general = []
    else:
        gen_scale = (1.0 - a.wiki_weight) / tw
        general = [(n, wt * gen_scale, arr) for n, wt, arr in general]
    calib = [np.asarray(raw[a.cal_lo + j * 2048:a.cal_lo + (j + 1) * 2048]).copy() for j in range(4)]
    gen_val = []
    if a.valid_dir:
        for n in ["code", "fineweb_edu", "finemath", "openwebmath", "ultrachat"]:
            fp = Path(a.valid_dir) / f"valid_{n}.raw"
            if fp.exists():
                arr = np.fromfile(fp, dtype=np.uint8)
                if len(arr) >= 2048:
                    offs = np.linspace(0, len(arr) - 2048, int(a.gen_segments), dtype=np.int64)
                    gen_val.append((n, [np.asarray(arr[int(o):int(o) + 2048]).copy() for o in offs]))
    print("DATA", json.dumps({"general": [(n, len(arr)) for n, _, arr in general],
                              "wiki_weight": a.wiki_weight, "gen_val": [n for n, _ in gen_val]}), flush=True)

    @torch.no_grad()
    def raw_eval(segs):
        model.eval(); vals = []
        for seg in segs:
            x = torch.from_numpy(seg[None].astype(np.int64)).cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model._byte_logits(x)[0].float()[1:]
            tgt = torch.from_numpy(seg[1:].astype(np.int64)).cuda()
            vals.append((8.0 + F.cross_entropy(lg, tgt, reduction="sum").item() / math.log(2.0)) / len(seg))
        model.train(); return float(np.mean(vals)), vals

    base_calib, base_vals = raw_eval(calib)
    base_gen = {}
    for n, sv in gen_val:
        v, _ = raw_eval(sv); base_gen[n] = v
    print("BASE", round(base_calib, 6), {k: round(v, 4) for k, v in base_gen.items()}, flush=True)
    rng = np.random.default_rng(a.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95), fused=True)
    autocast_dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(a.dtype == "fp16"))

    def lr_at(st):
        if st < a.warmup: return a.lr * (st + 1) / a.warmup
        prog = min(1.0, (st - a.warmup) / max(1, a.steps - a.warmup))
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

    def sample_one():
        use_gen = bool(general) and rng.random() >= a.wiki_weight
        if use_gen:
            u = rng.random(); acc = 0.0; chosen = general[-1]
            for item in general:
                acc += item[1]
                if u <= acc: chosen = item; break
            _, _, arr = chosen; off = int(rng.integers(0, max(1, len(arr) - a.seq - 1)))
            return np.asarray(arr[off:off + a.seq], dtype=np.uint8).copy(), 0
        while True:
            off = int(rng.integers(0, Lraw - a.holdout_bytes - a.seq - 1))
            if off + a.seq <= a.cal_lo or off >= a.cal_hi:
                return np.asarray(raw[off:off + a.seq], dtype=np.uint8).copy(), 1

    best_calib = base_calib; best_step = 0; hist = []; done = 0
    best_path = out / "bytelm_reasoning_1h_best_calib_fp16.pt"
    latest_path = out / "bytelm_reasoning_1h_latest_fp16.pt"
    report_path = out / "bytelm_reasoning_1h_report.json"

    def save_fp16(path):
        atomic_save({k: (v.detach().half().cpu() if torch.is_tensor(v) and v.is_floating_point() else v.detach().cpu())
                     for k, v in model.state_dict().items()}, path)

    def write_report(status="RUNNING"):
        atomic_json({"status": status, "base_calib": base_calib, "base_vals": base_vals,
                     "base_gen": base_gen, "best_calib": best_calib, "best_step": best_step,
                     "steps_done": done, "batch": a.batch_chunks, "seq": a.seq, "dtype": a.dtype,
                     "lr": a.lr, "history": hist, "elapsed": time.monotonic() - t0}, report_path)

    for step in range(a.steps):
        if a.time_limit and time.monotonic() - t0 > a.time_limit:
            print("TIME_LIMIT step", step, flush=True); break
        pairs = [sample_one() for _ in range(a.batch_chunks)]
        x = torch.from_numpy(np.stack([p[0] for p in pairs]).astype(np.int64)).cuda()
        wflags = [p[1] for p in pairs]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=autocast_dtype):
            slg = model._byte_logits(x)
            sf = slg.float()
            ce_rows = F.cross_entropy(sf.reshape(-1, 256), x.reshape(-1), reduction="none").reshape(a.batch_chunks, -1)
            ce = ce_rows.mean()
            kd = torch.tensor(0.0, device=x.device)
            widx = [i for i, f in enumerate(wflags) if f]
            if teacher is not None and widx:
                wi = torch.tensor(widx, device=x.device)
                with torch.no_grad():
                    tprob = torch.softmax(teacher._byte_logits(x[wi]).float(), dim=-1)
                kd = -(tprob * torch.log_softmax(sf[wi], dim=-1)).sum(-1).mean()
            loss = ce + float(a.kd_weight) * kd
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups: g["lr"] = lr_at(step)
        scaler.step(opt); scaler.update(); done = step + 1
        if step % 20 == 0:
            print("STEP", step, "loss", round(float(loss.detach()), 4), "ce", round(float(ce.detach()), 4),
                  "kd", round(float(kd.detach()), 4), "lr", round(lr_at(step), 8),
                  "sec", round(time.monotonic() - t0, 1), "mem", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            sc, vals = raw_eval(calib); rec = {"step": step + 1, "calib_raw": sc}
            if sc < best_calib - 2e-5:
                best_calib = sc; best_step = step + 1; save_fp16(best_path); rec["new_best"] = True
                print("NEW_BEST", best_step, round(best_calib, 6), flush=True)
            if (step + 1) % a.gen_eval_every == 0 or step == a.steps - 1:
                gv = {}
                for n, sv in gen_val:
                    v, _ = raw_eval(sv); gv[n] = v
                rec["gen_raw"] = gv
            hist.append(rec); print("EVAL", step + 1, round(sc, 6), "best", round(best_calib, 6), "sec", round(time.monotonic() - t0, 1), flush=True)
            write_report()
        if (step + 1) % a.save_latest_every == 0:
            save_fp16(latest_path)
        if step % 50 == 0:
            write_report()
    save_fp16(latest_path)
    rep = {"status": "BYTELM_REASONING_1H_DONE", "base_calib": base_calib, "base_vals": base_vals,
           "base_gen": base_gen, "best_calib": best_calib, "best_step": best_step, "steps_done": done,
           "batch": a.batch_chunks, "seq": a.seq, "dtype": a.dtype, "lr": a.lr, "history": hist,
           "elapsed": time.monotonic() - t0}
    atomic_json(rep, report_path)
    print("DONE", json.dumps({k: v for k, v in rep.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
