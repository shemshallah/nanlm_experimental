#!/usr/bin/env python3
"""Continued full-parameter bytelm-local64-350m fine-tune on mixed Wiki + general/coding data.

Uses the native bytelm implementation, starts from the promoted v5-mix state,
samples 2048-byte chunks from Wiki train (excluding calib/holdout spans) and
general/coding raw corpora, applies CE plus an optional Wiki-row KD anchor to
the initial state, and monitors train-calib raw BPB plus general valid raw BPB.
"""
from __future__ import annotations

import argparse, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from binarylm.bytelm_local64_native import ContinuousPool4LM


def atomic_torch_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--wiki-train", required=True)
    ap.add_argument("--general-dir", default="")
    ap.add_argument("--valid-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-chunks", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--min-lr", type=float, default=3e-7)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--seed", type=int, default=4012)
    ap.add_argument("--mix-prob-general", type=float, default=0.5)
    ap.add_argument("--kd-weight", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--gen-eval-every", type=int, default=300)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--gen-segments", type=int, default=2)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--cal-lo", type=int, default=17_500_000)
    ap.add_argument("--cal-hi", type=int, default=17_508_192)
    a = ap.parse_args()
    t0 = time.monotonic()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"d_model": 1024, "n_heads": 16, "n_layers": 26, "ffn_mult": 4,
           "dropout": 0.0, "pool_factor": 4, "vocab_size": 256, "max_len": 2048,
           "pos_type": "rope", "local_window": 64}
    b = torch.load(a.init, map_location="cpu", weights_only=False)
    sd0 = b.get("model_state_dict", b.get("state_dict", b)) if isinstance(b, dict) else b
    if any(str(k).startswith("module.") for k in sd0):
        sd0 = {str(k)[len("module."):]: v for k, v in sd0.items()}
    model = ContinuousPool4LM(cfg)
    model.load_state_dict(sd0, strict=True)
    model.cuda().train()
    teacher = ContinuousPool4LM(cfg)
    teacher.half()
    teacher.load_state_dict(sd0, strict=True)
    teacher.cuda().eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    del sd0, b
    torch.cuda.empty_cache()
    params = sum(p.numel() for p in model.parameters())
    print("FULL_BYTELM_PARAMS", params, "sec", round(time.monotonic() - t0, 1), flush=True)

    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
    Lraw = len(raw)
    calib = [np.asarray(raw[a.cal_lo + j * 2048:a.cal_lo + (j + 1) * 2048]).copy() for j in range(4)]
    general = []
    if a.general_dir:
        for fp in sorted(Path(a.general_dir).glob("*.raw")):
            if fp.name.startswith("valid_"):
                continue
            arr = np.memmap(fp, mode="r", dtype=np.uint8)
            if len(arr) >= 2048:
                general.append((fp.stem, arr))
    gen_val = []
    if a.valid_dir:
        for name in ["code", "fineweb", "fineweb_edu", "finemath", "openwebmath", "ultrachat"]:
            fp = Path(a.valid_dir) / f"valid_{name}.raw"
            if fp.exists():
                arr = np.fromfile(fp, dtype=np.uint8)
                if len(arr) >= 2048:
                    offs = np.linspace(0, len(arr) - 2048, int(a.gen_segments), dtype=np.int64)
                    gen_val.append((name, [np.asarray(arr[int(o):int(o) + 2048]).copy() for o in offs]))
    print("DATA", json.dumps({"wiki_len": Lraw, "general": [(n, len(arr)) for n, arr in general],
                              "gen_val": [(n, len(s)) for n, s in gen_val]}), flush=True)

    @torch.no_grad()
    def raw_eval(segs):
        model.eval(); vals = []
        for seg in segs:
            x = torch.from_numpy(seg.astype(np.int64))[None].cuda()
            lg = model._byte_logits(x)[0].float()[1:]
            tgt = torch.from_numpy(seg[1:].astype(np.int64)).cuda()
            vals.append((8.0 + F.cross_entropy(lg, tgt, reduction="sum").item() / math.log(2.0)) / len(seg))
        model.train()
        return float(np.mean(vals)), vals

    base_calib, base_vals = raw_eval(calib)
    base_gen = {}
    for name, segs in gen_val:
        v, _ = raw_eval(segs); base_gen[name] = v
    print("BASE_CALIB", round(base_calib, 6), [round(v, 6) for v in base_vals],
          "BASE_GEN", {k: round(v, 5) for k, v in base_gen.items()}, flush=True)

    rng = np.random.default_rng(a.seed)

    def sample_chunk():
        use_gen = bool(general) and rng.random() < a.mix_prob_general
        if use_gen:
            _, arr = general[int(rng.integers(0, len(general)))]
            off = int(rng.integers(0, max(1, len(arr) - 2048)))
            return np.asarray(arr[off:off + 2048], dtype=np.uint8).copy(), False
        while True:
            off = int(rng.integers(0, Lraw - a.holdout_bytes - 2048))
            if off + 2048 <= a.cal_lo or off >= a.cal_hi:
                return np.asarray(raw[off:off + 2048], dtype=np.uint8).copy(), True

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda")

    def lr_at(st):
        if st < a.warmup:
            return a.lr * (st + 1) / a.warmup
        prog = min(1.0, (st - a.warmup) / max(1, a.steps - a.warmup))
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

    best_calib = base_calib; best_calib_step = 0
    best_gen = float(np.mean(list(base_gen.values()))) if base_gen else None
    best_gen_step = 0
    hist = []; done = 0; no_imp = 0
    latest_path = out_dir / "bytelm_general_latest_fp16.pt"
    best_calib_path = out_dir / "bytelm_general_best_calib_fp16.pt"
    best_gen_path = out_dir / "bytelm_general_best_gen_fp16.pt"
    report_path = out_dir / "bytelm_general_train_report.json"

    def save_fp16(path):
        atomic_torch_save({k: (v.detach().half().cpu() if torch.is_tensor(v) and v.is_floating_point()
                               else v.detach().cpu() if torch.is_tensor(v) else v)
                           for k, v in model.state_dict().items()}, path)

    def write_report(status="RUNNING"):
        rep = {"status": status, "params": params, "init": a.init,
               "base_calib_raw": base_calib, "base_calib_vals": base_vals,
               "base_gen_raw": base_gen, "best_calib_raw": best_calib, "best_calib_step": best_calib_step,
               "best_gen_raw": best_gen, "best_gen_step": best_gen_step,
               "steps_done": done, "mix_prob_general": a.mix_prob_general,
               "general_files": [(n, len(arr)) for n, arr in general], "history": hist,
               "elapsed": time.monotonic() - t0}
        atomic_json(rep, report_path)

    for step in range(a.steps):
        if a.time_limit and time.monotonic() - t0 > a.time_limit:
            print("TIME_LIMIT at step", step, flush=True)
            break
        pairs = [sample_chunk() for _ in range(a.batch_chunks)]
        segs = np.stack([p[0] for p in pairs])
        wiki_flags = [p[1] for p in pairs]
        x = torch.from_numpy(segs.astype(np.int64)).cuda()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            slg = model._byte_logits(x)
            sf = slg.float()
            ce_rows = F.cross_entropy(sf.reshape(-1, 256), x.reshape(-1), reduction="none").reshape(a.batch_chunks, -1)
            ce = ce_rows.mean()
            ce_w = ce_rows[[i for i in range(a.batch_chunks) if wiki_flags[i]]].mean() if any(wiki_flags) else torch.tensor(0.0, device=x.device)
            ce_m = ce_rows[[i for i in range(a.batch_chunks) if not wiki_flags[i]]].mean() if not all(wiki_flags) else torch.tensor(0.0, device=x.device)
            kd = torch.tensor(0.0, device=x.device)
            if a.kd_weight > 0 and any(wiki_flags):
                widx = torch.tensor([i for i, f in enumerate(wiki_flags) if f], device=x.device)
                with torch.no_grad():
                    tprob = torch.softmax(teacher._byte_logits(x[widx]).float(), dim=-1)
                logp = torch.log_softmax(sf[widx], dim=-1)
                kd = -(tprob * logp).sum(-1).mean()
            loss = ce + float(a.kd_weight) * kd
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        scaler.step(opt); scaler.update()
        done = step + 1
        if step % 20 == 0:
            print("STEP", step, "loss", round(float(loss.detach()), 4), "ce", round(float(ce.detach()), 4),
                  "ce_w", round(float(ce_w.detach()), 4), "ce_m", round(float(ce_m.detach()), 4),
                  "kd", round(float(kd.detach()), 4), "lr", round(lr_at(step), 8),
                  "sec", round(time.monotonic() - t0, 1), "mem", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            sc, vals = raw_eval(calib)
            rec = {"step": step + 1, "calib_raw": sc, "calib": vals}
            if sc < best_calib - 2e-5:
                best_calib = sc; best_calib_step = step + 1; no_imp = 0
                save_fp16(best_calib_path)
                print("NEW_BEST_CALIB", best_calib_step, round(best_calib, 6), flush=True)
                rec["new_best_calib"] = True
            else:
                no_imp += 1
            if (step + 1) % a.gen_eval_every == 0 or step == a.steps - 1:
                gen_cur = {}
                for name, segs_v in gen_val:
                    v, _ = raw_eval(segs_v); gen_cur[name] = v
                rec["gen_raw"] = gen_cur
                gm = float(np.mean(list(gen_cur.values()))) if gen_cur else None
                if gm is not None and gm < best_gen - 1e-4 and sc <= base_calib + 0.01:
                    best_gen = gm; best_gen_step = step + 1
                    save_fp16(best_gen_path)
                    print("NEW_BEST_GEN", best_gen_step, round(best_gen, 5), "calib", round(sc, 6), flush=True)
            hist.append(rec)
            print("EVAL", step + 1, "calib_raw", round(sc, 6), [round(v, 5) for v in vals],
                  "best_calib", round(best_calib, 6), "sec", round(time.monotonic() - t0, 1), flush=True)
            write_report()
        if (step + 1) % a.save_every == 0 or step == a.steps - 1:
            save_fp16(latest_path)
        if step % 50 == 0:
            write_report()

    save_fp16(latest_path)
    if gen_val:
        final_gen = {}
        for name, segs_v in gen_val:
            v, _ = raw_eval(segs_v); final_gen[name] = v
    else:
        final_gen = {}
    rep = {"status": "BYTELM_GENERAL_MIX_DONE", "params": params, "init": a.init,
           "base_calib_raw": base_calib, "base_calib_vals": base_vals, "base_gen_raw": base_gen,
           "best_calib_raw": best_calib, "best_calib_step": best_calib_step,
           "best_gen_raw": best_gen, "best_gen_step": best_gen_step, "final_gen_raw": final_gen,
           "steps_done": done, "mix_prob_general": a.mix_prob_general, "kd_weight": a.kd_weight,
           "general_files": [(n, len(arr)) for n, arr in general], "history": hist,
           "elapsed": time.monotonic() - t0}
    atomic_json(rep, report_path)
    print("DONE", json.dumps({k: v for k, v in rep.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
