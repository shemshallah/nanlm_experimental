#!/usr/bin/env python3
"""Train a portable 50M static-warm replacement expert on reasoning-heavy train-only bytes.

Initializes from the frozen canonical 50M weights, trains next-byte CE on a
reasoning-oriented mixture (code, math, chat, web) plus Wiki replay, selects
checkpoints on compile-time train-calib raw byte BPB, and saves embedded-ready
weights for the unified portable checkpoint.
"""
from __future__ import annotations
import argparse, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.sscf_unified import HashContextStream50M_v3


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
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--gen-eval-every", type=int, default=500)
    ap.add_argument("--gen-segments", type=int, default=2)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=5011)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--cal-lo", type=int, default=17_500_000)
    ap.add_argument("--cal-hi", type=int, default=17_508_192)
    a = ap.parse_args()
    t0 = time.monotonic(); os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    sd = ck.get("weights", ck) if isinstance(ck, dict) else ck
    model = HashContextStream50M_v3(chunk=64)
    model.load_state_dict(sd, strict=True)
    model.cuda().train()
    params = sum(p.numel() for p in model.parameters())
    print("PORTABLE_STATIC_PARAMS", params, "sec", round(time.monotonic() - t0, 1), flush=True)
    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8); Lraw = len(raw)
    calib = [np.asarray(raw[a.cal_lo + j * 2048:a.cal_lo + (j + 1) * 2048]).copy() for j in range(4)]
    # reasoning-weighted domain sampling
    domain_weights = [
        ("wiki", 0.30, None),
        ("code_extra", 0.18, "train_code_extra.raw"),
        ("code", 0.12, "train_code.raw"),
        ("openwebmath", 0.12, "train_openwebmath.raw"),
        ("finemath", 0.12, "train_finemath.raw"),
        ("ultrachat", 0.06, "train_ultrachat.raw"),
        ("fineweb_edu", 0.05, "train_fineweb_edu.raw"),
        ("fineweb", 0.05, "train_fineweb.raw"),
    ]
    domains = []
    for name, w, fn in domain_weights:
        if fn is None:
            domains.append((name, w, None)); continue
        fp = Path(a.general_dir) / fn
        if fp.exists():
            arr = np.memmap(fp, mode="r", dtype=np.uint8)
            if len(arr) >= a.seq + 1:
                domains.append((name, w, arr))
    totw = sum(w for _, w, _ in domains)
    domains = [(n, w / totw, arr) for n, w, arr in domains]
    gen_val = []
    vd = Path(a.general_dir).parent / "public_mix_valid"
    if vd.exists():
        for name in ["code", "fineweb_edu", "finemath", "openwebmath", "ultrachat"]:
            fp = vd / f"valid_{name}.raw"
            if fp.exists():
                arr = np.fromfile(fp, dtype=np.uint8)
                if len(arr) >= 2048:
                    offs = np.linspace(0, len(arr) - 2048, int(a.gen_segments), dtype=np.int64)
                    gen_val.append((name, [np.asarray(arr[int(o):int(o) + 2048]).copy() for o in offs]))

    @torch.no_grad()
    def byte_eval(segs):
        model.eval(); vals = []
        for seg in segs:
            x = torch.from_numpy(seg[None].astype(np.int64)).cuda()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits, _, _ = model.forward_hidden(x[:, :-1])
            lg = logits[0].float(); tgt = torch.from_numpy(seg[1:].astype(np.int64)).cuda()
            vals.append((8.0 + F.cross_entropy(lg, tgt, reduction="sum").item() / math.log(2.0)) / len(seg))
        model.train()
        return float(np.mean(vals)), vals

    base_calib, base_vals = byte_eval(calib)
    base_gen = {}
    for name, sv in gen_val:
        v, _ = byte_eval(sv); base_gen[name] = v
    print("BASE_CALIB", round(base_calib, 6), [round(v, 6) for v in base_vals],
          "BASE_GEN", {k: round(v, 4) for k, v in base_gen.items()}, flush=True)
    rng = np.random.default_rng(a.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")

    def lr_at(st):
        if st < a.warmup: return a.lr * (st + 1) / a.warmup
        prog = min(1.0, (st - a.warmup) / max(1, a.steps - a.warmup))
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

    def sample_chunk():
        u = rng.random(); acc = 0.0; chosen = domains[-1]
        for d in domains:
            acc += d[1]
            if u <= acc: chosen = d; break
        name, _, arr = chosen
        L = int(a.seq)
        if arr is None:
            while True:
                off = int(rng.integers(0, Lraw - a.holdout_bytes - L - 1))
                if off + L + 1 <= a.cal_lo or off >= a.cal_hi:
                    return np.asarray(raw[off:off + L + 1]).copy()
        off = int(rng.integers(0, max(1, len(arr) - L - 1)))
        return np.asarray(arr[off:off + L + 1]).copy()

    best = base_calib; best_step = 0; hist = []; done = 0
    best_path = out / "portable_static_reasoning_best.pt"
    latest_path = out / "portable_static_reasoning_latest.pt"
    report_path = out / "portable_static_reasoning_report.json"

    def save_state(path):
        atomic_save({k: (v.detach().half().cpu() if torch.is_tensor(v) and v.is_floating_point() else v.detach().cpu())
                     for k, v in model.state_dict().items()}, path)

    def write_report(status="RUNNING"):
        atomic_json({"status": status, "params": params, "base_calib": base_calib, "base_vals": base_vals,
                     "base_gen": base_gen, "best_calib": best, "best_step": best_step, "steps_done": done,
                     "lr": a.lr, "domains": [(n, w) for n, w, _ in domains], "history": hist,
                     "elapsed": time.monotonic() - t0}, report_path)

    for step in range(a.steps):
        if a.time_limit and time.monotonic() - t0 > a.time_limit:
            print("TIME_LIMIT at step", step, flush=True); break
        xs = np.stack([sample_chunk() for _ in range(a.batch)])
        x = torch.from_numpy(xs.astype(np.int64)).cuda()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits, _, _ = model.forward_hidden(x[:, :-1])
            loss = F.cross_entropy(logits.float().reshape(-1, 256), x[:, 1:].reshape(-1))
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups: g["lr"] = lr_at(step)
        scaler.step(opt); scaler.update(); done = step + 1
        if step % 20 == 0:
            print("STEP", step, "loss", round(float(loss.detach()), 4), "lr", round(lr_at(step), 8),
                  "sec", round(time.monotonic() - t0, 1), "mem", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            sc, vals = byte_eval(calib); rec = {"step": step + 1, "calib_raw": sc, "vals": vals}
            if sc < best - 2e-5:
                best = sc; best_step = step + 1; save_state(best_path); rec["new_best"] = True
                print("NEW_BEST", best_step, round(best, 6), flush=True)
            if (step + 1) % a.gen_eval_every == 0 or step == a.steps - 1:
                gv = {}
                for name, sv in gen_val:
                    v, _ = byte_eval(sv); gv[name] = v
                rec["gen_raw"] = gv
            hist.append(rec)
            print("EVAL", step + 1, "calib_raw", round(sc, 6), "best", round(best, 6), "sec", round(time.monotonic() - t0, 1), flush=True)
            write_report()
        if (step + 1) % 200 == 0 or step == a.steps - 1:
            save_state(latest_path)
        if step % 50 == 0:
            write_report()
    save_state(latest_path)
    rep = {"status": "PORTABLE_STATIC_REASONING_DONE", "params": params, "base_calib": base_calib,
           "base_vals": base_vals, "base_gen": base_gen, "best_calib": best, "best_step": best_step,
           "steps_done": done, "domains": [(n, w) for n, w, _ in domains], "history": hist,
           "elapsed": time.monotonic() - t0}
    atomic_json(rep, report_path)
    print("DONE", json.dumps({k: v for k, v in rep.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
