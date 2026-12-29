#!/usr/bin/env python3
"""Conservative continued full-parameter NoTokenLM-Gen-5.5 fine-tune on train-only Wiki bytes."""
from __future__ import annotations
import argparse, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from binarylm.notokenlm_gen55_native import NoTokenGen55Config, NoTokenGen55ForCausalLM


def atomic_torch_save(obj, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp); os.replace(tmp, path)


def atomic_json(obj, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n"); os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--wiki-train", required=True)
    ap.add_argument("--valid-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--min-lr", type=float, default=1e-7)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--kd-weight", type=float, default=0.5)
    ap.add_argument("--theta", type=float, default=1.8)
    ap.add_argument("--eval-theta", type=float, default=1.6)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--gen-eval-every", type=int, default=400)
    ap.add_argument("--gen-segments", type=int, default=2)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=4031)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--cal-lo", type=int, default=17_500_000)
    ap.add_argument("--cal-hi", type=int, default=17_508_192)
    a = ap.parse_args()
    t0 = time.monotonic(); os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    cfg = dict(d=768, n_block=5, pattern=("R", "A", "R", "R"), ffn=1792, head_dim=64,
               lora_decay=64, lora_a=64, lora_v=64, lora_g=128, attn_gate=True, qk_norm=True,
               attn_block=192, ln_scale=True, d_loc=256, enc_blocks=("conv", "conv", "attn"),
               n_dec=4, loc_heads=4, loc_window=32, loc_block=0, conv_k=4, loc_ffn=704,
               pool_heads=8, dec_cross=False, cross_k=8, hash_orders=(3, 4, 5, 6, 7, 8),
               hash_rows=(103424,) * 6, hash_dim=32, seq_len=4096, max_patches=1536,
               patch_target=6.0, patch_max_len=16, patch_stride=6, chunk=16, ent_d=256,
               ent_layers=8, ent_ffn=704, ent_k=4, ent_precision="high", vocab=257, rosa=True,
               deepembed="byte", de_rows=65536, de_dim=64, z_loss=1e-5, theta=a.theta,
               training_step=95367)
    b = torch.load(a.init, map_location="cpu", weights_only=False)
    sd0 = b.get("state_dict", b.get("model_state_dict", b))
    if any(str(k).startswith(("module.", "_orig_mod.")) for k in sd0):
        out = {}
        for k, v in sd0.items():
            name = str(k)
            while name.startswith(("module.", "_orig_mod.")):
                name = name.split(".", 1)[1]
            out[name] = v
        sd0 = out
    model = NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); model.load_state_dict(sd0, strict=True); model.cuda().train()
    teacher = None
    if a.kd_weight > 0:
        teacher = NoTokenGen55ForCausalLM(NoTokenGen55Config(**cfg)); teacher.load_state_dict(sd0, strict=True); teacher.cuda().eval()
        for p in teacher.parameters(): p.requires_grad_(False)
    del b, sd0
    torch.cuda.empty_cache()
    params = sum(p.numel() for p in model.parameters())
    print("NT_PARAMS", params, "sec", round(time.monotonic() - t0, 1), flush=True)
    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8); Lraw = len(raw)
    calib = [np.asarray(raw[a.cal_lo + j * 2048:a.cal_lo + (j + 1) * 2048]).copy() for j in range(4)]
    gen_val = []
    if a.valid_dir:
        for name in ["code", "fineweb", "fineweb_edu", "finemath", "openwebmath", "ultrachat"]:
            fp = Path(a.valid_dir) / f"valid_{name}.raw"
            if fp.exists():
                arr = np.fromfile(fp, dtype=np.uint8)
                if len(arr) >= 2048:
                    offs = np.linspace(0, len(arr) - 2048, int(a.gen_segments), dtype=np.int64)
                    gen_val.append((name, [np.asarray(arr[int(o):int(o) + 2048]).copy() for o in offs]))

    @torch.no_grad()
    def raw_eval(segs, theta):
        model.eval(); old = model.config.theta; model.config.theta = float(theta); vals = []
        for seg in segs:
            x = torch.from_numpy(seg[:-1].astype(np.int64))[None].cuda()
            lg = model(input_ids=x).logits[0].float()
            tgt = torch.from_numpy(seg[1:].astype(np.int64)).cuda()
            vals.append((8.0 + F.cross_entropy(lg, tgt, reduction="sum").item() / math.log(2.0)) / len(seg))
        model.config.theta = old; model.train()
        return float(np.mean(vals)), vals
    base_calib, base_vals = raw_eval(calib, a.eval_theta)
    base_gen = {}
    for name, segs_v in gen_val:
        v, _ = raw_eval(segs_v, a.eval_theta); base_gen[name] = v
    print("BASE_CALIB", round(base_calib, 6), [round(v, 6) for v in base_vals],
          "BASE_GEN", {k: round(v, 5) for k, v in base_gen.items()}, flush=True)
    train_end = Lraw - a.holdout_bytes
    starts = np.arange(train_end // 2048, dtype=np.int64) * 2048
    allowed = starts[~((starts < a.cal_hi) & (starts + 2048 > a.cal_lo))]
    rng = np.random.default_rng(a.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))

    def lr_at(st):
        if st < a.warmup: return a.lr * (st + 1) / a.warmup
        prog = min(1.0, (st - a.warmup) / max(1, a.steps - a.warmup))
        return a.min_lr + (a.lr - a.min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

    best_calib = base_calib; best_step = 0; hist = []; done = 0
    best_path = out_dir / "notokenlm_wiki_cont_best_fp16.pt"
    latest_path = out_dir / "notokenlm_wiki_cont_latest_fp16.pt"
    report_path = out_dir / "notokenlm_wiki_cont_report.json"

    def save_fp16(path):
        atomic_torch_save({k: (v.detach().half().cpu() if torch.is_tensor(v) and v.is_floating_point() else v.detach().cpu() if torch.is_tensor(v) else v)
                           for k, v in model.state_dict().items()}, path)

    def write_report(status="RUNNING"):
        atomic_json({"status": status, "base_calib_raw": base_calib, "base_calib_vals": base_vals,
                     "base_gen_raw": base_gen, "best_calib_raw": best_calib, "best_step": best_step,
                     "steps_done": done, "history": hist, "elapsed": time.monotonic() - t0}, report_path)

    for step in range(a.steps):
        if a.time_limit and time.monotonic() - t0 > a.time_limit:
            print("TIME_LIMIT at step", step, flush=True); break
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0; tot_ce = 0.0; tot_kd = 0.0
        for mb in range(a.grad_accum):
            off = int(allowed[int(rng.integers(0, len(allowed)))])
            seg = np.asarray(raw[off:off + 2048]).copy()
            x = torch.from_numpy(seg[None].astype(np.int64)).cuda()
            model.config.theta = a.theta
            slog = model(input_ids=x).logits[:, :-1].float()
            ce = F.cross_entropy(slog.reshape(-1, 256), x[:, 1:].reshape(-1))
            kd = torch.tensor(0.0, device=x.device)
            if teacher is not None and a.kd_weight > 0:
                with torch.no_grad():
                    teacher.config.theta = a.theta
                    tprob = torch.softmax(teacher(input_ids=x).logits[:, :-1].float(), dim=-1)
                logp = torch.log_softmax(slog, dim=-1)
                kd = -(tprob * logp).sum(-1).mean()
            loss_mb = (ce + float(a.kd_weight) * kd) / a.grad_accum
            loss_mb.backward()
            tot_loss += float(loss_mb.detach()); tot_ce += float(ce.detach()) / a.grad_accum; tot_kd += float(kd.detach()) / a.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups: g["lr"] = lr_at(step)
        opt.step(); done = step + 1
        if step % 20 == 0:
            print("STEP", step, "loss", round(tot_loss, 4), "ce", round(tot_ce, 4), "kd", round(tot_kd, 4),
                  "lr", round(lr_at(step), 8), "sec", round(time.monotonic() - t0, 1), "mem", round(torch.cuda.max_memory_allocated() / 1e9, 2), flush=True)
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            sc, vals = raw_eval(calib, a.eval_theta)
            rec = {"step": step + 1, "calib_raw": sc, "vals": vals}
            if sc < best_calib - 2e-5:
                best_calib = sc; best_step = step + 1; save_fp16(best_path); rec["new_best"] = True
                print("NEW_BEST", best_step, round(best_calib, 6), flush=True)
            if (step + 1) % a.gen_eval_every == 0 or step == a.steps - 1:
                gv = {}
                for name, segs_v in gen_val:
                    v, _ = raw_eval(segs_v, a.eval_theta); gv[name] = v
                rec["gen_raw"] = gv
            hist.append(rec)
            print("EVAL", step + 1, "calib_raw", round(sc, 6), [round(v, 5) for v in vals],
                  "best", round(best_calib, 6), "sec", round(time.monotonic() - t0, 1), flush=True)
            write_report()
        if (step + 1) % 200 == 0 or step == a.steps - 1:
            save_fp16(latest_path)
        if step % 50 == 0:
            write_report()
    save_fp16(latest_path)
    rep = {"status": "NT_WIKI_CONT_DONE", "base_calib_raw": base_calib, "base_calib_vals": base_vals,
           "base_gen_raw": base_gen, "best_calib_raw": best_calib, "best_step": best_step,
           "steps_done": done, "history": hist, "elapsed": time.monotonic() - t0}
    atomic_json(rep, report_path)
    print("DONE", json.dumps({k: v for k, v in rep.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
