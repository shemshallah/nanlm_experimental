"""Train the 100M SSCF Lexical-Delta Lattice on train-only byte streams.

Reads only ``wiki.train.raw`` for training and train-only holdout selection.
The canonical calibration span is excluded from training.  Wiki-valid and Dev
panels are opened only in the final evaluation block, after checkpoint
selection, and never feed back into optimization or selection.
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

from binarylm.sscf_lattice import LatticeConfig, LexicalDeltaLattice
from binarylm.sscf_unified import (
    SSCFUnifiedLatticeSystem,
    build_standard_segments,
    make_unified_lattice_checkpoint,
)

CAL_LO = 17_500_000
CAL_HI = 17_508_192
PRESETS = {
    "100m": dict(hidden=768, layers=4, heads=8, head_dim=48, lex_dim=176,
                 lex_table_size=262144, max_word_len=32, kernel=5,
                 dilations=(1, 2, 4, 8), chunk=64),
    "tiny": dict(hidden=24, layers=2, heads=3, head_dim=8, lex_dim=6,
                 lex_table_size=64, max_word_len=8, kernel=3,
                 dilations=(1, 2), chunk=4),
}
PANELS = ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")
NAMES = ([f"train_calib__{i}" for i in range(4)]
         + [f"{p}__{j}" for p in PANELS for j in (0, 1)])


def lattice_bpb(model, segments, device):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for seg in segments:
            x = torch.from_numpy(np.asarray(seg[:-1], dtype=np.int64))[None].to(device)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, _ = model(x)
            else:
                logits, _ = model(x)
            targets = torch.from_numpy(np.asarray(seg[1:], dtype=np.int64))[None].to(device)
            nll_nats = F.cross_entropy(logits[0].float(), targets[0], reduction="sum").item()
            total += (8.0 + nll_nats / math.log(2.0)) / len(seg)
    return float(total / len(segments))


def score_panel_segment(system, bundle, pref, seg_bytes):
    from binarylm.sscf_unified import bpb as canonical_bpb
    X = np.asarray(bundle[pref + "__X"], dtype=np.float32)
    y = np.asarray(bundle[pref + "__y"], dtype=np.float64)
    zb = np.asarray(bundle[pref + "__zbase"], dtype=np.float32)
    rawn = np.asarray(bundle[pref + "__rawn"], dtype=np.float32)
    ex = bundle[pref + "__ex"] if pref + "__ex" in bundle else None
    rss = bundle[pref + "__rss"] if pref + "__rss" in bundle else None
    mask = system.mask_from_evidence(ex, rss) if (ex is not None and rss is not None) else np.ones(len(y), dtype=np.float32)
    wb = system.wiki_bit_logits_from_segment(seg_bytes)
    z = system.predict_bits(X, y, zb, rawn=rawn, mask=mask, wiki_bits=wb, use_wiki_expert=True)
    return float(canonical_bpb(z, y)), z


def sample_train_batch(raw, rng, batch, seq, train_end):
    starts = rng.integers(0, max(1, train_end - seq - 1), size=batch)
    bad = (starts < CAL_HI) & (starts + seq + 1 > CAL_LO)
    while bad.any():
        starts[bad] = rng.integers(0, max(1, train_end - seq - 1), size=int(bad.sum()))
        bad = (starts < CAL_HI) & (starts + seq + 1 > CAL_LO)
    return np.stack([np.asarray(raw[s:s + seq + 1], dtype=np.uint8) for s in starts])


def make_holdout(raw, nbytes=2_000_000, seg_len=2048, nseg=4):
    n = len(raw)
    holdout_start = max(0, n - nbytes)
    if holdout_start <= seg_len:
        holdout_start = max(0, n - seg_len)
    usable = max(0, n - holdout_start - seg_len)
    segs = []
    for k in range(nseg):
        off = holdout_start + (usable * k // max(1, nseg - 1) if nseg > 1 else 0)
        segs.append(np.asarray(raw[off:off + seg_len], dtype=np.uint8).copy())
    return holdout_start, segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--source-unified", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--m2-data", default="")
    ap.add_argument("--wiki-valid", default="")
    ap.add_argument("--dev-file", default="")
    ap.add_argument("--preset", choices=tuple(PRESETS), default="100m")
    ap.add_argument("--seconds", type=float, default=900.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--eval-seconds", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--resume", default="")
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--eval-panels", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    raw = np.memmap(a.train, mode="r", dtype=np.uint8)
    holdout_start, holdout_segs = make_holdout(raw, a.holdout_bytes)
    train_end = holdout_start
    cfg = LatticeConfig(**PRESETS[a.preset])
    cfg.validate()
    model = LexicalDeltaLattice(cfg).to(device)
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        state = ck.get("state_dict", ck.get("lattice", ck.get("weights", ck)))
        if "lattice" in state and isinstance(state["lattice"], dict):
            state = state["lattice"]
        model.load_state_dict(state, strict=True)
        print("RESUME_LOADED", a.resume, flush=True)
    print("CONFIG", json.dumps(cfg.__dict__), flush=True)
    print("PARAM_COUNT", model.param_count(), "DEVICE", str(device), "HOLDOUT_START", holdout_start, flush=True)
    holdout0 = lattice_bpb(model, holdout_segs, device)
    print("START_HOLDOUT_BPB", round(holdout0, 5), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = None
    if device.type == "cuda":
        try:
            scaler = torch.amp.GradScaler("cuda", init_scale=16384.0)
        except TypeError:
            scaler = torch.cuda.amp.GradScaler(init_scale=16384.0)
    rng = np.random.default_rng(a.seed)
    t0 = time.monotonic(); step = 0; skipped = 0; best_bpb = holdout0
    best_path = out_dir / "lattice_100m.best.pt"
    last_path = out_dir / "lattice_100m.last.pt"
    last_eval = t0
    records = []
    while time.monotonic() - t0 < a.seconds:
        model.train()
        x_np = sample_train_batch(raw, rng, a.batch, a.seq, train_end)
        x = torch.from_numpy(x_np.astype(np.int64)).to(device)
        xin, targets = x[:, :-1], x[:, 1:]
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits, _ = model(xin)
                loss = F.cross_entropy(logits.float().reshape(-1, 256), targets.reshape(-1))
        else:
            logits, _ = model(xin)
            loss = F.cross_entropy(logits.float().reshape(-1, 256), targets.reshape(-1))
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
            if bool(torch.isfinite(gn)):
                scaler.step(opt)
            else:
                opt.zero_grad(set_to_none=True); skipped += 1
            scaler.update()
        else:
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=False)
            if bool(torch.isfinite(gn)):
                opt.step()
            else:
                opt.zero_grad(set_to_none=True); skipped += 1
        step += 1
        elapsed = time.monotonic() - t0
        prog = min(elapsed / max(a.seconds, 1e-9), 1.0)
        lr_t = a.lr * (a.min_lr_frac + (1.0 - a.min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * prog)))
        lr_t *= min(1.0, max(0.05, step / max(1, a.warmup_steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr_t
        if step % 10 == 0:
            print(f"STEP {step} loss {float(loss.detach()):.4f} bpb {float(loss.detach()) / math.log(2):.4f} "
                  f"lr {lr_t:.2e} skipped {skipped} elapsed {elapsed:.1f}", flush=True)
        now = time.monotonic()
        if now - last_eval >= a.eval_seconds or elapsed >= a.seconds:
            last_eval = now
            hb = lattice_bpb(model, holdout_segs, device)
            row = {"step": step, "holdout_bpb": hb, "elapsed": time.monotonic() - t0}
            records.append(row)
            print("HOLDOUT_EVAL", json.dumps(row), flush=True)
            ck = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                  "config": cfg.__dict__, "step": step, "holdout_bpb": hb,
                  "records": records, "skipped": skipped, "elapsed": time.monotonic() - t0}
            torch.save(ck, last_path)
            if hb < best_bpb:
                best_bpb = hb
                torch.save(ck, best_path)
                print("BEST_SAVED", best_path, round(best_bpb, 5), flush=True)
            model.train()

    # Reload strictly selected train-only holdout best state.
    best = torch.load(best_path if best_path.exists() else last_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["state_dict"], strict=True)
    model.eval()
    final_holdout = lattice_bpb(model, holdout_segs, device)
    print("FINAL_HOLDOUT_BPB", round(final_holdout, 5), flush=True)

    unified_path = out_dir / "sscf_unified_100m.pt"
    src_ck = torch.load(a.source_unified, map_location="cpu", weights_only=False)
    ckpt = make_unified_lattice_checkpoint(
        model.state_dict(), cfg, src_ck["weights"]["m3_warm_w"], a.source_unified, unified_path,
        metrics={"train_holdout_bpb": final_holdout, "train_seconds": float(best["elapsed"])},
        meta={"step": int(best["step"]), "skipped_nonfinite": int(best["skipped"]),
              "train_data": str(a.train), "holdout_start": int(holdout_start),
              "calibration_excluded": [CAL_LO, CAL_HI],
              "lattice_param_count": int(model.param_count())},
    )
    print("UNIFIED_CHECKPOINT", unified_path, "format", ckpt["format"],
          "lattice_params", model.param_count(), flush=True)

    report = {"status": "TRAIN_DONE", "preset": a.preset, "param_count": model.param_count(),
              "config": cfg.__dict__, "steps": step, "skipped": skipped,
              "train_seconds": time.monotonic() - t0, "holdout_start": holdout_start,
              "start_holdout_bpb": holdout0, "final_holdout_bpb": final_holdout,
              "records": records, "best_step": int(best["step"]), "unified_checkpoint": str(unified_path)}

    if a.eval_panels:
        if not (a.m2_data and a.wiki_valid and a.dev_file):
            print("PANEL_EVAL_SKIPPED missing paths", flush=True)
        else:
            system = SSCFUnifiedLatticeSystem(unified_path, device=str(device))
            segs = build_standard_segments(a.train, a.wiki_valid, a.dev_file)
            bundle = np.load(a.m2_data, allow_pickle=False)
            seg_bpbs = {}
            panel_vals = {}
            for nm in NAMES:
                bpb_val, _ = score_panel_segment(system, bundle, nm, segs[nm])
                seg_bpbs[nm] = float(bpb_val)
            for p in PANELS:
                panel_vals[p] = float(np.mean([seg_bpbs[f"{p}__0"], seg_bpbs[f"{p}__1"]]))
            report["panel_bpb"] = panel_vals
            report["panel_bpb_segments"] = seg_bpbs
            print("PANEL_BPB", json.dumps(panel_vals), flush=True)
            print("PANEL_SEGMENTS", json.dumps(seg_bpbs), flush=True)
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("TRAIN_REPORT", out_dir / "train_report.json", flush=True)


if __name__ == "__main__":
    main()
