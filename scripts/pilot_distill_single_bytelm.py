#!/usr/bin/env python3
"""Pilot distillation of the portable unified ensemble into one single trainable bytelm model (~351M, under 500M)."""
from __future__ import annotations
import argparse, glob, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.bytelm_local64_native import ContinuousPool4LM
from binarylm.sscf_retrieval_unified import probs_to_bit_logits


def atomic_save(obj, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp"); torch.save(obj, tmp); os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--wiki-train", required=True)
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--time-limit", type=float, default=75.0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=6011)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    t0 = time.monotonic(); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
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
    student = ContinuousPool4LM(cfg); student.load_state_dict(sd, strict=True); student.to(a.device).train()
    del sd, b
    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
    shards = []
    for p in sorted(glob.glob(str(Path(a.shards_dir) / "*.npz"))):
        z = np.load(p, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if meta.get("source") == "wiki_train":
            shards.append((int(meta["offset"]), np.asarray(z["router_bits"], dtype=np.float32)))
    calib = [np.asarray(raw[17_500_000 + j * 2048:17_500_000 + (j + 1) * 2048]).copy() for j in range(4)]

    @torch.no_grad()
    def raw_eval():
        student.eval(); vals = []
        for seg in calib:
            x = torch.from_numpy(seg[None].astype(np.int64)).to(a.device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = student._byte_logits(x)[0].float()
            tgt = torch.from_numpy(seg[1:].astype(np.int64)).to(a.device)
            vals.append((8.0 + F.cross_entropy(lg[1:], tgt, reduction="sum").item() / math.log(2.0)) / len(seg))
        student.train(); return float(np.mean(vals)), vals

    base, base_vals = raw_eval(); print("BASE_CALIB", round(base, 6), [round(v, 5) for v in base_vals], flush=True)
    rng = np.random.default_rng(a.seed)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=0.01)
    best = base; hist = []; done = 0; best_path = out / "single_bytelm_distill_best_fp16.pt"
    for step in range(a.steps):
        if time.monotonic() - t0 > a.time_limit:
            print("TIME_LIMIT step", step, flush=True); break
        segs = []; teachers = []
        for _ in range(a.batch):
            off, rb = shards[int(rng.integers(0, len(shards)))]
            s = int(rng.integers(0, 2048 - a.window - 1))
            seg = np.asarray(raw[off + s:off + s + a.window + 1]).copy()
            segs.append(seg); teachers.append(rb[s:s + a.window + 1].reshape(-1))
        x = torch.from_numpy(np.stack(segs).astype(np.int64)).to(a.device)
        tprob = torch.sigmoid(torch.from_numpy(np.stack(teachers)).to(a.device))
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = student._byte_logits(x)
            # differentiable conditional-bit logits for predictions of bytes 1..window
            def bit_logits_torch(lg2d, seg):
                p = torch.softmax(lg2d.float(), dim=-1)
                L = p.shape[0]
                c = torch.cat([torch.zeros((L, 1), dtype=p.dtype, device=p.device), p.cumsum(dim=-1)], dim=-1)
                ys = torch.from_numpy(seg[1:].astype(np.int64)).to(p.device)
                rows = torch.arange(L, device=p.device)
                outb = []
                for b in range(8):
                    width = 1 << (8 - b)
                    prefix = ys >> (8 - b)
                    lo = prefix * width; mid = lo + (width >> 1); hi = lo + width
                    m0 = c[rows, mid] - c[rows, lo]; m1 = c[rows, hi] - c[rows, mid]
                    p1 = ((m1 + 1e-9) / (m0 + m1 + 2e-9)).clamp(1e-7, 1.0 - 1e-7)
                    outb.append(torch.log(p1 / (1.0 - p1)).clamp(-12.0, 12.0))
                return torch.stack(outb, 1).reshape(-1)
            bits_batch = [bit_logits_torch(logits[bi][1:], segs[bi])[8:] for bi in range(a.batch)]
            sbits = torch.stack(bits_batch, 0)
            tgt = tprob.reshape(a.batch, -1)[:, 8:]
            loss = F.binary_cross_entropy_with_logits(sbits, tgt)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt.step(); done = step + 1
        if step % 20 == 0:
            print("STEP", step, "loss", round(float(loss.detach()), 5), "sec", round(time.monotonic() - t0, 1), flush=True)
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            sc, vals = raw_eval(); hist.append({"step": step + 1, "calib_raw": sc})
            print("EVAL", step + 1, round(sc, 6), "best", round(best, 6), flush=True)
            if sc < best - 2e-5:
                best = sc
                atomic_save({k: (v.detach().half().cpu() if torch.is_tensor(v) and v.is_floating_point() else v.detach().cpu())
                             for k, v in student.state_dict().items()}, best_path)
                print("NEW_BEST", best, flush=True)
    rep = {"status": "SINGLE_BYTELM_DISTILL_PILOT_DONE", "base_calib": base, "base_vals": base_vals,
           "best_calib": best, "steps_done": done, "history": hist, "elapsed": time.monotonic() - t0,
           "params": sum(p.numel() for p in student.parameters())}
    (out / "single_bytelm_distill_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print("DONE", json.dumps({k: v for k, v in rep.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
