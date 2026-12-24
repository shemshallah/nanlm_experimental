#!/usr/bin/env python3
"""Temporary: train a fresh ~50M causal byte transformer for the canonical slot."""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.sscf_unified import CausalByteTransformer, HybridExpert

WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"
MIX_DIR = "/home/ubuntu/data/public_mix"
CAL_LO = 17_500_000
CAL_HI = 17_508_192
GEN_FILES = ["train_code.raw", "train_fineweb_edu.raw", "train_finemath.raw", "train_openwebmath.raw", "train_ultrachat.raw"]
VAL_DIR = "/home/ubuntu/data/public_mix_valid"
DOMAINS = ["code", "fineweb_edu", "finemath", "openwebmath", "ultrachat"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--general-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=9301)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-gen", action="store_true", default=True)
    ap.add_argument("--no-eval-gen", dest="eval_gen", action="store_false")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out-dir", default="/home/ubuntu/data/canonical_tx")
    ap.add_argument("--init-state", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    model_cfg = dict(d_model=640, n_layers=10, n_heads=10, mlp_mult=4.05, dropout=0.0, rope_base=10000.0, max_len=8192)
    base = CausalByteTransformer(**model_cfg).cuda().train()
    if a.grad_ckpt:
        base.gradient_checkpointing = True
    wcfg = dict(Din=640, hidden=128, kernel=5)
    wiki_shared = HybridExpert(**wcfg).cuda().train()
    wiki_delta = HybridExpert(**wcfg).cuda().train()
    if a.init_state:
        st0 = torch.load(a.init_state, map_location="cpu", weights_only=False)
        base.load_state_dict({k: v.float() for k, v in st0["base_state_dict"].items()}, strict=True)
        wiki_shared.load_state_dict({k: v.float() for k, v in st0["wiki_shared"].items()}, strict=True)
        wiki_delta.load_state_dict({k: v.float() for k, v in st0["wiki_delta_wiki"].items()}, strict=True)
        print("INIT_STATE", a.init_state, flush=True)
    core = torch.nn.ModuleList([base, wiki_shared, wiki_delta])
    if a.compile:
        base = torch.compile(base)
    params = list(base.parameters()) + list(wiki_shared.parameters()) + list(wiki_delta.parameters())
    print("PARAMS", sum(p.numel() for p in params), "model", sum(p.numel() for p in core[0].parameters()),
          "wiki", sum(p.numel() for p in wiki_shared.parameters()) + sum(p.numel() for p in wiki_delta.parameters()), flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.95))
    raw = np.memmap(WIKI, mode="r", dtype=np.uint8)
    gen_maps = []
    for fn in GEN_FILES:
        p = Path(MIX_DIR) / fn
        if p.exists():
            gen_maps.append(np.memmap(p, mode="r", dtype=np.uint8))
    print("GEN_FILES", [len(m) for m in gen_maps], flush=True)
    rng = np.random.default_rng(a.seed)
    train_end = len(raw) - 2_000_000
    L = a.seq_len + 1
    calib = [np.asarray(raw[CAL_LO + j * 2048:CAL_LO + (j + 1) * 2048]).copy() for j in range(4)]
    val_seqs = {}
    for dom in DOMAINS:
        fp = Path(VAL_DIR) / f"valid_{dom}.raw"
        if not fp.exists(): continue
        arr = np.fromfile(fp, dtype=np.uint8)
        if len(arr) < 2048: continue
        offs = np.unique(np.linspace(0, len(arr) - 2048, 4, dtype=np.int64))
        val_seqs[dom] = np.stack([arr[int(o):int(o) + 2048].copy() for o in offs])
    print("VAL_DOMAINS", list(val_seqs.keys()), flush=True)

    @torch.no_grad()
    def eval_raw():
        base.eval(); wiki_shared.eval(); wiki_delta.eval()
        cal_vals = []
        for seg in calib:
            x = torch.from_numpy(seg[:-1].astype(np.int64))[None].cuda()
            tgt = torch.from_numpy(seg[1:].astype(np.int64)).cuda()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                bl, hf, _ = base.forward_hidden(x)
                lg = bl.float() + wiki_shared(hf).float() + wiki_delta(hf).float()
            nll = F.cross_entropy(lg[0], tgt, reduction="sum").item() / math.log(2.0)
            cal_vals.append((8.0 + nll) / len(seg))
        gen_means = {}
        if a.eval_gen and val_seqs:
            for dom, seqs in val_seqs.items():
                vals = []
                for j in range(seqs.shape[0]):
                    seg = seqs[j]
                    x = torch.from_numpy(seg[:-1].astype(np.int64))[None].cuda()
                    tgt = torch.from_numpy(seg[1:].astype(np.int64)).cuda()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        bl, hf, _ = base.forward_hidden(x)
                        lg = bl.float() + wiki_shared(hf).float() + wiki_delta(hf).float()
                    nll = F.cross_entropy(lg[0], tgt, reduction="sum").item() / math.log(2.0)
                    vals.append((8.0 + nll) / len(seg))
                gen_means[dom] = float(np.mean(vals))
        base.train(); wiki_shared.train(); wiki_delta.train()
        return float(np.mean(cal_vals)), cal_vals, gen_means

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / max(1, a.warmup)
        prog = min(1.0, (step - a.warmup) / max(1, a.steps - a.warmup))
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

    def sample_batch():
        rows = []
        for _ in range(a.batch):
            if gen_maps and rng.random() < a.general_frac:
                gm = gen_maps[int(rng.integers(0, len(gen_maps)))]
                if len(gm) <= L:
                    gm = raw
                else:
                    s = int(rng.integers(0, len(gm) - L))
                    rows.append(np.asarray(gm[s:s + L]).copy()); continue
            while True:
                s = int(rng.integers(0, max(1, train_end - L)))
                if not (s < CAL_HI and s + L > CAL_LO):
                    break
            rows.append(np.asarray(raw[s:s + L]).copy())
        return np.stack(rows, 0)

    best = 1e9; best_step = 0; hist = []; t0 = time.monotonic()
    if a.init_state or not a.steps:
        m0, vals0, gm0 = eval_raw()
        best = m0
        print("INIT_EVAL", round(m0, 6), [round(v, 5) for v in vals0],
              "gen", round(float(np.mean(list(gm0.values()))), 5) if gm0 else None, flush=True)
        if not a.steps:
            return
    for step in range(a.steps):
        xs = sample_batch()
        x = torch.from_numpy(xs.astype(np.int64)).cuda()
        inp = x[:, :-1]; tgt = x[:, 1:]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            bl, hf, _ = base.forward_hidden(inp)
            lg = bl + wiki_shared(hf) + wiki_delta(hf)
            loss = F.cross_entropy(lg.reshape(-1, 256).float(), tgt.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.step()
        if step % 10 == 0:
            print("STEP", step, "loss", round(float(loss.detach()), 4), "lr", round(lr_at(step), 7),
                  "sec", round(time.monotonic() - t0, 1), "tokens/s", round((step + 1) * a.batch * a.seq_len / max(0.01, time.monotonic() - t0), 0), flush=True)
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            ev_t = time.monotonic()
            m, vals, gm = eval_raw()
            gmean = float(np.mean(list(gm.values()))) if gm else None
            hist.append({"step": step + 1, "calib": m, "segments": vals, "general": gm, "general_mean": gmean})
            print("EVAL", step + 1, "calib", round(m, 6), [round(v, 5) for v in vals],
                  "gen", round(gmean, 5) if gmean is not None else None,
                  "best", round(best, 6), "sec", round(time.monotonic() - t0, 1),
                  "eval_sec", round(time.monotonic() - ev_t, 1), flush=True)
            if m < best - 1e-5:
                best = m; best_step = step + 1
                st = {
                    "base_state_dict": {k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in base.state_dict().items()},
                    "wiki_shared": {k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in wiki_shared.state_dict().items()},
                    "wiki_delta_wiki": {k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in wiki_delta.state_dict().items()},
                    "base_model": {"class": "CausalByteTransformer", "model_config": model_cfg},
                    "wiki_adapter": {"class": "HybridExpert", "din": 640, "hidden": 128, "kernel": 5},
                    "calib": best, "segments": vals, "general": gm, "general_mean": gmean,
                    "step": best_step, "max_len": 8192,
                }
                tmp = out_dir / "canonical_best.pt.tmp"
                torch.save(st, tmp); tmp.replace(out_dir / "canonical_best.pt")
                print("NEW_BEST", best_step, round(best, 6), flush=True)
            rep = {"best_calib": best, "best_step": best_step, "steps": a.steps, "batch": a.batch,
                   "seq_len": a.seq_len, "lr": a.lr, "general_frac": a.general_frac,
                   "history": hist, "elapsed": time.monotonic() - t0}
            (out_dir / "report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("DONE best", best, "step", best_step, "sec", round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
