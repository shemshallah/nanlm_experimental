#!/usr/bin/env python3
"""Temporary NoTokenLM continuation with general/coding replay to preserve domain quality."""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM

CKPT = "/home/ubuntu/data/ckpt/sscf_unified_stream_best/sscf_unified_external_byte_joint_best.pt"
WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"
MIX_DIR = "/home/ubuntu/data/public_mix"
CAL_LO = 17_500_000
CAL_HI = 17_508_192
GENERAL_FILES = ["train_code.raw", "train_fineweb_edu.raw", "train_finemath.raw", "train_openwebmath.raw", "train_ultrachat.raw"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--min-lr", type=float, default=5e-8)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--seed", type=int, default=9202)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--general-frac", type=float, default=0.5)
    ap.add_argument("--neighbor-frac", type=float, default=0.25)
    ap.add_argument("--init-state", default="")
    ap.add_argument("--thetas", default="1.0,1.1,1.2,1.4,1.6,1.8,2.0,2.2,2.4")
    ap.add_argument("--eval-theta", type=float, default=1.8)
    ap.add_argument("--out-dir", default="/home/ubuntu/data/ft_replay_nt")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    raw_ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    ext = raw_ck["config"]["external_hybrid"]
    bb = ext["backbones"] if isinstance(ext.get("backbones"), list) else list((ext.get("backbones") or {}).values())
    nt_spec = next(b for b in bb if b.get("kind") == "notokenlm")
    mcfg = dict(nt_spec["model_config"])
    model = NoTokenGen55ForCausalLM(NoTokenGen55Config(**mcfg))
    sd = raw_ck["weights"]["external_state_dicts"]["notokenlm"]
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    if a.init_state:
        st0 = torch.load(a.init_state, map_location="cpu", weights_only=False)
        sd0 = st0.get("state_dict", st0)
        sd0 = {str(k).replace("_orig_mod.", ""): (v.float() if torch.is_floating_point(v) else v) for k, v in sd0.items()}
        model.load_state_dict(sd0, strict=True)
        print("INIT_STATE", a.init_state, flush=True)
    del raw_ck, sd
    import gc; gc.collect()
    model.cuda().train()
    for p in model.patcher.parameters():
        p.requires_grad_(False); p.grad = None
    raw = np.memmap(WIKI, mode="r", dtype=np.uint8)
    calib = [np.asarray(raw[CAL_LO + j * 2048:CAL_LO + (j + 1) * 2048]).copy() for j in range(4)]
    thetas = [float(x) for x in a.thetas.split(",") if x.strip()]
    gen_maps = []
    for fn in GENERAL_FILES:
        p = Path(MIX_DIR) / fn
        if p.exists():
            gen_maps.append(np.memmap(p, mode="r", dtype=np.uint8))
    print("GENERAL_FILES", len(gen_maps), [len(m) for m in gen_maps], flush=True)

    @torch.no_grad()
    def eval_calib(theta=None):
        model.eval()
        model.config.theta = float(a.eval_theta if theta is None else theta)
        vals = []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for seg in calib:
                x = torch.from_numpy(seg[:-1].astype(np.int64))[None].cuda()
                lg = model(input_ids=x).logits[0].float()
                tgt = torch.from_numpy(seg[1:].astype(np.int64)).cuda()
                nll = F.cross_entropy(lg, tgt, reduction="sum").item() / math.log(2.0)
                vals.append((8.0 + nll) / len(seg))
        model.train()
        model.config.theta = thetas[0]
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
    nb = []
    for lo, hi in [(17_455_000, CAL_LO - 2048), (CAL_HI, 17_555_000)]:
        for off in range(lo, hi - 2048, 512):
            if off + 2048 <= CAL_LO or off >= CAL_HI:
                nb.append(off)
    nb = np.array(nb, dtype=np.int64)

    def sample_batch():
        rows = []
        for _ in range(a.batch):
            r = rng.random()
            if gen_maps and r < a.general_frac:
                gm = gen_maps[int(rng.integers(0, len(gen_maps)))]
                s = int(rng.integers(0, len(gm) - 2048))
                rows.append(np.asarray(gm[s:s + 2048]).copy())
            elif len(nb) and r < a.general_frac + a.neighbor_frac:
                s = int(nb[int(rng.integers(0, len(nb)))])
                rows.append(np.asarray(raw[s:s + 2048]).copy())
            else:
                s = int(allowed[int(rng.integers(0, len(allowed)))])
                rows.append(np.asarray(raw[s:s + 2048]).copy())
        return np.stack(rows, 0)

    print("DATA", len(allowed), "neighbor_chunks", len(nb), "general_frac", a.general_frac,
          "neighbor_frac", a.neighbor_frac, "thetas", thetas, flush=True)
    best = base_mean; best_step = 0; hist = []; t0 = time.monotonic()
    for step in range(a.steps):
        xs = sample_batch()
        x = torch.from_numpy(xs.astype(np.int64)).cuda()
        model.config.theta = thetas[step % len(thetas)]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=x).logits[:, :-1].float()
            loss = F.cross_entropy(lg.reshape(-1, 256), x[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.step()
        if step % 20 == 0:
            print("STEP", step, "loss", round(float(loss.detach()), 4), "theta", model.config.theta,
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
                            "step": best_step, "general_frac": a.general_frac,
                            "neighbor_frac": a.neighbor_frac, "thetas": thetas},
                           out_dir / "notokenlm_best.pt")
                print("NEW_BEST", best_step, round(best, 6), flush=True)
            rep = {"base_calib": base_mean, "base_segments": base_vals, "best_calib": best,
                   "best_step": best_step, "steps": a.steps, "batch": a.batch, "lr": a.lr,
                   "general_frac": a.general_frac, "neighbor_frac": a.neighbor_frac,
                   "history": hist, "elapsed": time.monotonic() - t0}
            (out_dir / "report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("DONE best", best, "step", best_step, "sec", round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
