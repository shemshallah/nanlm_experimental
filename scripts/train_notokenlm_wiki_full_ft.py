"""Train-only full-parameter NoTokenLM-Gen-5.5 Wiki fine-tune (full train split).

Fine-tunes all 168,862,668 parameters of the Apache-2.0
``VeroLM/NoTokenLM-Gen-5.5`` model on random 2048-byte chunks drawn from the
Wiki train split up to ``len(raw) - holdout_bytes`` (fixed train-only holdout
excluded), while rejecting any chunk overlapping the calibration span
``[cal_lo, cal_hi)``.  Selection uses raw next-byte BPB on ``train_calib__0..3``
only; no panel bytes are read or scored.

Reference selected run: 4000 steps max, batch 2 x 2048, lr 1e-5 cosine to 1e-6,
warmup 50, grad clip 1.0, weight decay 0.01, seed 2031; best step 2400
(calib raw 1.255680 -> 1.121378), early-stopped at step 3200.  Checkpoint SHA256
``9fa1f46c67ec6f3f01ad2cc340fc2986b8dda776528c655425d3dfe639676aee``.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-id", default="VeroLM/NoTokenLM-Gen-5.5")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-chunks", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--seed", type=int, default=2031)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--cal-lo", type=int, default=17_500_000)
    ap.add_argument("--cal-hi", type=int, default=17_508_192)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--patience", type=int, default=16)
    ap.add_argument("--min-stop-step", type=int, default=1000)
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        a.model_id, trust_remote_code=True, torch_dtype=torch.float32).cuda().train()
    raw = np.memmap(a.train, mode="r", dtype=np.uint8)
    calib = [np.asarray(raw[a.cal_lo + j * 2048:a.cal_lo + (j + 1) * 2048]).copy()
             for j in range(4)]

    @torch.no_grad()
    def eval_segments(segs, theta):
        model.eval()
        old = model.config.theta
        model.config.theta = float(theta)
        vals = []
        for seg in segs:
            ids = torch.from_numpy(seg[:-1].astype(np.int64))[None].cuda()
            lg = model(input_ids=ids).logits[0].float()
            tgt = torch.from_numpy(seg[1:].astype(np.int64)).cuda()
            nll = F.cross_entropy(lg, tgt, reduction="sum").item()
            vals.append((8.0 + nll / math.log(2.0)) / len(seg))
        model.config.theta = old
        model.train()
        return vals

    base_vals = eval_segments(calib, 2.4163)
    base_mean = float(np.mean(base_vals))
    print("BASE_CALIB", base_mean, base_vals, flush=True)
    train_end = len(raw) - a.holdout_bytes
    n_chunks = train_end // 2048
    starts = np.arange(n_chunks, dtype=np.int64) * 2048
    allowed = starts[~((starts < a.cal_hi) & (starts + 2048 > a.cal_lo))]
    corpus = {"path": str(a.train), "len": len(raw), "train_end": train_end,
              "cal_lo": a.cal_lo, "cal_hi": a.cal_hi,
              "n_chunks": int(len(allowed)), "holdout_bytes": a.holdout_bytes}
    print("DATA", corpus, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(a.seed)

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        prog = (step - a.warmup) / max(1, a.steps - a.warmup)
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    best = base_mean; best_step = -1; best_state = None; best_calib = base_vals
    no_imp = 0; history = []; t0 = time.monotonic()
    for step in range(a.steps):
        idxs = rng.choice(len(allowed), size=a.batch_chunks, replace=False)
        segs = np.stack([np.asarray(raw[int(allowed[int(i)]):int(allowed[int(i)]) + 2048]).copy()
                         for i in idxs])
        ids = torch.from_numpy(segs.astype(np.int64)).cuda()
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=ids, labels=ids)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.step()
        if step % 10 == 0:
            print("STEP", step, "loss", round(float(out.loss.detach()), 4),
                  "sec", round(time.monotonic() - t0, 1), flush=True)
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            vals = eval_segments(calib, 2.4163)
            mean = float(np.mean(vals))
            history.append({"step": step + 1, "calib_mean": mean, "calib": vals})
            print("EVAL", step + 1, round(mean, 6), [round(x, 5) for x in vals],
                  "best", round(best, 6), "sec", round(time.monotonic() - t0, 1), flush=True)
            if mean < best - 1e-5:
                best = mean; best_step = step + 1; best_calib = vals; no_imp = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print("NEW_BEST", best_step, round(best, 6), flush=True)
            else:
                no_imp += 1
            if no_imp >= a.patience and step >= a.min_stop_step:
                print("EARLY_STOP", step + 1, "best", best_step, round(best, 6), flush=True)
                break
    report = {"base_calib": base_mean, "base_calib_segments": base_vals,
              "best_calib": best, "best_calib_segments": best_calib,
              "best_step": best_step, "steps": step + 1, "lr0": a.lr, "lrmin": a.min_lr,
              "train_corpus": corpus, "history": history,
              "elapsed": time.monotonic() - t0}
    (out_dir / "notokenlm_full_ft_report.json").write_text(json.dumps(report, indent=2) + "\n")
    if best_state is not None and best < base_mean - 1e-4:
        torch.save({"state_dict": best_state, "calib_mean": best, "base_calib": base_mean,
                    "step": best_step, "train_corpus": corpus},
                   out_dir / "notokenlm_wiki_full_ft_best.pt")
        print("SAVED_FULLFT_CKPT", flush=True)
    else:
        print("NO_GAIN_SAVED", flush=True)


if __name__ == "__main__":
    main()
