"""Train-only full-parameter NoTokenLM-Gen-5.5 Wiki fine-tune.

Runs a small full-parameter fine-tune of the frozen upstream Apache-2.0
``VeroLM/NoTokenLM-Gen-5.5`` byte backbone on raw bytes from the train-only
prefix ``[0, train_end)`` (no calibration, holdout or panel bytes).  Selection
uses raw next-byte BPB on ``train_calib__0..3`` only, saving the best state.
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


@torch.no_grad()
def eval_segments(model, segs, theta):
    model.eval()
    old = model.config.theta
    model.config.theta = float(theta)
    vals = []
    for seg in segs:
        ids = torch.from_numpy(seg[:-1].astype(np.int64))[None].to(next(model.parameters()).device)
        lg = model(input_ids=ids).logits[0].float()
        tgt = torch.from_numpy(seg[1:].astype(np.int64)).to(lg.device)
        nll = F.cross_entropy(lg, tgt, reduction="sum").item()
        vals.append((8.0 + nll / math.log(2.0)) / len(seg))
    model.config.theta = old
    model.train()
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-id", default="VeroLM/NoTokenLM-Gen-5.5")
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--batch-chunks", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--min-lr", type=float, default=2e-6)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--train-end", type=int, default=17_500_000)
    a = ap.parse_args()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        a.model_id, trust_remote_code=True, torch_dtype=torch.float32).cuda().train()
    raw = np.memmap(a.train, mode="r", dtype=np.uint8)
    calib = [np.asarray(raw[17_500_000 + j * 2048:17_500_000 + (j + 1) * 2048]).copy()
             for j in range(4)]
    base_vals = eval_segments(model, calib, 2.4163)
    base_mean = float(np.mean(base_vals))
    print("BASE_CALIB", base_mean, base_vals, flush=True)
    n_chunks = a.train_end // 2048
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(a.seed)
    best = base_mean; best_state = None; best_step = -1; history = []; no_imp = 0
    t0 = time.monotonic()

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        prog = (step - a.warmup) / max(1, a.steps - a.warmup)
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    for step in range(a.steps):
        idxs = rng.choice(n_chunks, size=a.batch_chunks, replace=False)
        segs = np.stack([np.asarray(raw[int(i) * 2048:(int(i) + 1) * 2048]).copy() for i in idxs])
        ids = torch.from_numpy(segs.astype(np.int64)).cuda()
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=ids, labels=ids)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.step()
        if (step + 1) % 50 == 0:
            vals = eval_segments(model, calib, 2.4163)
            mean = float(np.mean(vals))
            history.append({"step": step + 1, "calib_mean": mean, "calib": vals})
            print("EVAL", step + 1, mean, vals, flush=True)
            if mean < best - 1e-5:
                best = mean; best_step = step + 1; no_imp = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print("NEW_BEST", best_step, best, flush=True)
            else:
                no_imp += 1
            if no_imp >= 12 and step >= 600:
                break
    report = {"base_calib": base_mean, "base_calib_segments": base_vals,
              "best_calib": best, "best_step": best_step, "steps": step + 1,
              "history": history, "elapsed": time.monotonic() - t0}
    (out_dir / "ft_report.json").write_text(json.dumps(report, indent=2) + "\n")
    if best_state is not None:
        torch.save({"state_dict": best_state, "calib_mean": best,
                    "base_calib": base_mean, "step": best_step, "lr": a.lr},
                   out_dir / "notokenlm_wiki_ft_best.pt")
    print("DONE", best_step, best, flush=True)


if __name__ == "__main__":
    main()
