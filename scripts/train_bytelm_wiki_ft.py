"""Train-only Wiki fine-tune for bytelm-local64-350m (decoder or full).

Reference promoted run: full-parameter fine-tune on 2048-byte chunks from the
train-only prefix ``[0, 17,500,000)`` of ``wiki.train.raw`` (no calibration,
holdout or panel bytes), selecting on ``train_calib__0..3`` raw byte BPB only.
Best checkpoint was step 2250 of 2400 (calib raw 1.361384 -> 1.196581); the
float16 overlay ``bytelm_full_ft_best_fp16.pt`` has SHA256
``d440cc28837383fbe7c09522508a3afdee8e96867f738fe9996ed2cd10a4d182``.

``--mode decoder`` reproduces the earlier 19,425,536-parameter decoder-only
fine-tune (best step 300, calib raw 1.245319, SHA256
``ba356849b3a5cf583a9ff6896789024852dcf88fe8f78597c6828e7126a43c88``).
``--scope train_split`` instead samples the full Wiki train split excluding the
calibration span and fixed 2 MB tail holdout (calib raw best 1.198808, which did
not beat the promoted prefix run on the train-calib selection metric).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=("full", "decoder"), default="full")
    ap.add_argument("--scope", choices=("prefix", "train_split"), default="prefix")
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--batch-chunks", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--min-lr", type=float, default=5e-7)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2029)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--min-stop-step", type=int, default=600)
    ap.add_argument("--train-end", type=int, default=17_500_000)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--cal-lo", type=int, default=17_500_000)
    ap.add_argument("--cal-hi", type=int, default=17_508_192)
    ap.add_argument("--work-dir", default="/tmp/bytelm_ft")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    work = Path(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    repo = work / "bytelm"
    if not (repo / "src/lct/models/continuous_pool4.py").exists():
        tar = work / "repo.tar.gz"
        urllib.request.urlretrieve(
            "https://github.com/AsadullahMaliyawala/bytelm-local64/archive/refs/heads/main.tar.gz",
            tar)
        with tarfile.open(tar, "r:*") as tf:
            tf.extractall(work)
        if repo.exists():
            shutil.rmtree(repo)
        (work / "bytelm-local64-main").rename(repo)
    import sys
    sys.path.insert(0, str(repo / "src"))
    from lct.models.continuous_pool4 import ContinuousPool4LM
    from lct.checkpoint import load_state_dict_strict
    ckpt = work / "matched350m_local64.pt"
    if not ckpt.exists():
        urllib.request.urlretrieve(
            "https://huggingface.co/Asadullah1569/bytelm-local64-350m/resolve/main/matched350m_local64.pt",
            ckpt)
    blob = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    cfg = {"d_model": 1024, "n_heads": 16, "n_layers": 26, "ffn_mult": 4,
           "dropout": 0.0, "pool_factor": 4, "vocab_size": 256, "max_len": 2048,
           "pos_type": "rope", "local_window": 64}
    model = ContinuousPool4LM(cfg)
    load_state_dict_strict(model, blob["model"], label="matched350m")
    model.cuda().train()
    del blob
    torch.cuda.empty_cache()
    if a.mode == "decoder":
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.byte_decoder.parameters():
            p.requires_grad_(True)
    raw = np.memmap(a.train, mode="r", dtype=np.uint8)
    calib = [np.asarray(raw[a.cal_lo + j * 2048:a.cal_lo + (j + 1) * 2048]).copy()
             for j in range(4)]

    @torch.no_grad()
    def eval_calib():
        model.eval()
        vals = []
        for seg in calib:
            x = torch.from_numpy(seg.astype(np.int64))[None].cuda()
            lg = model._byte_logits(x)[0].float()[1:]
            tgt = torch.from_numpy(seg[1:].astype(np.int64)).cuda()
            vals.append((8.0 + F.cross_entropy(lg, tgt, reduction="sum").item() / math.log(2.0))
                        / len(seg))
        model.train()
        return vals

    base_vals = eval_calib()
    base_mean = float(np.mean(base_vals))
    print("BASE_CALIB", base_mean, base_vals, flush=True)
    if a.scope == "prefix":
        train_end = a.train_end
        allowed = np.arange(train_end // 2048, dtype=np.int64) * 2048
        corpus = {"path": str(a.train), "scope": "prefix", "train_end": train_end,
                  "n_chunks": int(len(allowed))}
    else:
        train_end = len(raw) - a.holdout_bytes
        starts = np.arange(train_end // 2048, dtype=np.int64) * 2048
        allowed = starts[~((starts < a.cal_hi) & (starts + 2048 > a.cal_lo))]
        corpus = {"path": str(a.train), "scope": "train_split", "len": len(raw),
                  "train_end": train_end, "cal_lo": a.cal_lo, "cal_hi": a.cal_hi,
                  "n_chunks": int(len(allowed)), "holdout_bytes": a.holdout_bytes}
    print("DATA", corpus, flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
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
        xs = np.stack([np.asarray(raw[int(allowed[int(i)]):int(allowed[int(i)]) + 2048]).copy()
                       for i in idxs])
        x = torch.from_numpy(xs.astype(np.int64)).cuda()
        opt.zero_grad(set_to_none=True)
        logits = model._byte_logits(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), x.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.step()
        if step % 10 == 0:
            print("STEP", step, "loss", round(float(loss.detach()), 4),
                  "sec", round(time.monotonic() - t0, 1), flush=True)
        if (step + 1) % 50 == 0 or step == a.steps - 1:
            vals = eval_calib()
            mean = float(np.mean(vals))
            history.append({"step": step + 1, "calib_mean": mean, "calib": vals})
            print("EVAL", step + 1, round(mean, 6), [round(x, 5) for x in vals],
                  "best", round(best, 6), "sec", round(time.monotonic() - t0, 1), flush=True)
            if mean < best - 1e-5:
                best = mean; best_step = step + 1; best_calib = vals; no_imp = 0
                if a.mode == "decoder":
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.byte_decoder.state_dict().items()}
                else:
                    best_state = {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v)
                                  for k, v in model.state_dict().items()}
                print("NEW_BEST", best_step, round(best, 6), flush=True)
            else:
                no_imp += 1
            if no_imp >= a.patience and step >= a.min_stop_step:
                print("EARLY_STOP", step + 1, "best", best_step, round(best, 6), flush=True)
                break
    report = {"base_calib": base_mean, "base_calib_segments": base_vals,
              "best_calib": best, "best_calib_segments": best_calib,
              "best_step": best_step, "steps": step + 1, "lr0": a.lr, "lrmin": a.min_lr,
              "mode": a.mode, "train_corpus": corpus, "history": history,
              "elapsed": time.monotonic() - t0}
    (out_dir / "bytelm_ft_report.json").write_text(json.dumps(report, indent=2) + "\n")
    if best_state is not None and best < base_mean - 5e-4:
        if a.mode == "decoder":
            torch.save({"decoder_state_dict": best_state, "calib_mean": best,
                        "base_calib": base_mean, "step": best_step},
                       out_dir / "bytelm_decoder_ft_best.pt")
        else:
            torch.save({"model_state_dict": best_state, "calib_mean": best,
                        "base_calib": base_mean, "best_step": best_step,
                        "train_corpus": corpus}, out_dir / "bytelm_full_ft_best.pt")
            fp16 = {k: (v.half() if torch.is_tensor(v) and v.is_floating_point() else v)
                    for k, v in best_state.items()}
            torch.save({"model_state_dict": fp16, "calib_mean": best,
                        "base_calib": base_mean, "best_step": best_step,
                        "dtype": "float16", "train_corpus": corpus},
                       out_dir / "bytelm_full_ft_best_fp16.pt")
        print("SAVED_CKPT", flush=True)
    else:
        print("NO_GAIN_SAVED", flush=True)


if __name__ == "__main__":
    main()
