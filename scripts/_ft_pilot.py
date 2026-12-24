#!/usr/bin/env python3
"""Lean bytelm fine-tune pilot from the current best unified checkpoint."""
from __future__ import annotations
import argparse, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem
from binarylm.bytelm_local64_native import ContinuousPool4LM

CKPT = "/home/ubuntu/data/ckpt/sscf_unified_retrieval_best/sscf_unified_external_byte_joint_best.pt"
WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"
CAL_LO = 17_500_000
CAL_HI = 17_508_192


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--min-lr", type=float, default=3e-7)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--neighbor-frac", type=float, default=0.0)
    ap.add_argument("--focus-file", default="")
    ap.add_argument("--out-dir", default="/home/ubuntu/data/ft_pilot_bytm")
    ap.add_argument("--no-autocast", action="store_true")
    ap.add_argument("--init-state", default="")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    raw_ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    ext = raw_ck["config"]["external_hybrid"]
    bb = ext["backbones"] if isinstance(ext.get("backbones"), list) else list((ext.get("backbones") or {}).values())
    by_spec = next(b for b in bb if b.get("kind") == "bytelm_local64")
    mcfg = dict(by_spec["model_config"])
    mcfg["local_window"] = 64
    model = ContinuousPool4LM(mcfg)
    sd = raw_ck["weights"]["external_state_dicts"]["bytelm"]
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    if a.init_state:
        st0 = torch.load(a.init_state, map_location="cpu", weights_only=False)
        sd0 = st0.get("state_dict", st0)
        sd0 = {k.replace("_orig_mod.", ""): (v.float() if v.is_floating_point() else v) for k, v in sd0.items()}
        model.load_state_dict(sd0, strict=True)
        print("INIT_STATE", a.init_state, flush=True)
    model.cuda().train()
    raw = np.memmap(WIKI, mode="r", dtype=np.uint8)
    calib = [np.asarray(raw[CAL_LO + j * 2048:CAL_LO + (j + 1) * 2048]).copy() for j in range(4)]
    art_lo, art_hi = 17_480_917, 17_512_284

    @torch.no_grad()
    def eval_calib():
        model.eval()
        vals = []
        ac = not a.no_autocast
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
            for seg in calib:
                x = torch.from_numpy(seg.astype(np.int64))[None].cuda()
                lg = model._byte_logits(x)[0].float()[1:]
                tgt = torch.from_numpy(seg[1:].astype(np.int64)).cuda()
                nll = F.cross_entropy(lg, tgt, reduction="sum").item() / math.log(2.0)
                vals.append((8.0 + nll) / len(seg))
        model.train()
        return float(np.mean(vals)), vals

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / max(1, a.warmup)
        prog = min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

    base_mean, base_vals = eval_calib()
    print("BASE_CALIB", round(base_mean, 6), [round(v, 5) for v in base_vals], flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(a.seed)
    train_end = len(raw) - 2_000_000
    allowed = np.arange(train_end // 2048, dtype=np.int64) * 2048
    allowed = allowed[~((allowed < CAL_HI) & (allowed + 2048 > CAL_LO))]
    # neighbor chunks: every 512-byte step within article neighbors, excluding calib overlap
    nb = []
    for off in range(art_lo, art_hi - 2048, 512):
        if off + 2048 <= CAL_LO or off >= CAL_HI:
            nb.append(off)
    nb = np.array(nb, dtype=np.int64)
    if a.focus_file:
        nb = np.array([int(x) for x in json.load(open(a.focus_file))], dtype=np.int64)
    print("DATA", len(allowed), "neighbor_chunks", len(nb), "neighbor_frac", a.neighbor_frac, flush=True)
    best = base_mean; best_step = 0; hist = []; t0 = time.monotonic()
    ac = not a.no_autocast
    for step in range(a.steps):
        starts = []
        for _ in range(a.batch):
            if len(nb) and rng.random() < a.neighbor_frac:
                starts.append(int(nb[int(rng.integers(0, len(nb)))]))
            else:
                starts.append(int(allowed[int(rng.integers(0, len(allowed)))]))
        xs = np.stack([np.asarray(raw[s:s + 2048]).copy() for s in starts])
        x = torch.from_numpy(xs.astype(np.int64)).cuda()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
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
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            mean, vals = eval_calib()
            hist.append({"step": step + 1, "calib": mean, "segments": vals})
            print("EVAL", step + 1, round(mean, 6), [round(v, 5) for v in vals],
                  "best", round(best, 6), "sec", round(time.monotonic() - t0, 1), flush=True)
            if mean < best - 1e-5:
                best = mean; best_step = step + 1
                st = {k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
                      for k, v in model.state_dict().items()}
                torch.save({"state_dict": st, "calib_mean": best, "base_calib": base_mean,
                            "step": best_step, "neighbor_frac": a.neighbor_frac}, out_dir / "bytelm_best.pt")
                print("NEW_BEST", best_step, round(best, 6), flush=True)
            rep = {"base_calib": base_mean, "base_segments": base_vals, "best_calib": best,
                   "best_step": best_step, "steps": a.steps, "batch": a.batch, "lr": a.lr,
                   "neighbor_frac": a.neighbor_frac, "history": hist, "elapsed": time.monotonic() - t0}
            (out_dir / "report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("DONE best", best, "step", best_step, "sec", round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
