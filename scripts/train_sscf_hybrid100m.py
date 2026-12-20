"""Train the dense MoE residual of the updated unified hybrid 100M SSCF.

Frozen canonical 50M SSCF + ~49.25M dense MoE adapter (~99.92M total).
Training uses only `wiki.train.raw`, excluding the canonical calibration span,
with a fixed train-only holdout for selection.  Wiki-valid/Dev panels are
opened only once after selection for the final unified four-panel measurement.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from binarylm.sscf_hybrid100m import DenseMoEAdapter, DenseMoEConfig
from binarylm.sscf_unified import (
    SSCFUnifiedHybrid100MSystem,
    SSCFUnifiedSystem,
    build_standard_segments,
    make_unified_hybrid100m_checkpoint,
)

CAL_LO = 17_500_000
CAL_HI = 17_508_192
PANELS = ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")
NAMES = ([f"train_calib__{i}" for i in range(4)]
         + [f"{p}__{j}" for p in PANELS for j in (0, 1)])
PRESETS = {
    "100m": dict(hidden_in=608, logits_dim=256, hidden=800, experts=32, top_k=2,
                 kernel=5, dilations=(1, 2)),
    "tiny": dict(hidden_in=608, logits_dim=256, hidden=16, experts=4, top_k=2,
                 kernel=3, dilations=(1,)),
}


def make_holdout(raw, nbytes=2_000_000, seg_len=2048, nseg=4):
    n = len(raw)
    holdout_start = max(0, n - nbytes)
    usable = max(0, n - holdout_start - seg_len)
    segs = []
    for k in range(nseg):
        off = holdout_start + (usable * k // max(1, nseg - 1) if nseg > 1 else 0)
        segs.append(np.asarray(raw[off:off + seg_len], dtype=np.uint8).copy())
    return holdout_start, segs


def sample_train_batch(raw, rng, batch, seq, train_end):
    starts = rng.integers(0, max(1, train_end - seq - 1), size=batch)
    bad = (starts < CAL_HI) & (starts + seq + 1 > CAL_LO)
    while bad.any():
        starts[bad] = rng.integers(0, max(1, train_end - seq - 1), size=int(bad.sum()))
        bad = (starts < CAL_HI) & (starts + seq + 1 > CAL_LO)
    return np.stack([np.asarray(raw[s:s + seq + 1], dtype=np.uint8) for s in starts])


@torch.no_grad()
def base_byte_logits(system, x_bytes, device):
    x = torch.from_numpy(np.asarray(x_bytes, dtype=np.int64)).to(device)
    if x.ndim == 1:
        x = x[None]
    if x.size(1) + 1 < 2:
        raise ValueError("need at least two bytes")
    xin = x[:, :-1]
    if device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.float16):
            bl, hf, _ = system.base.forward_hidden(xin)
    else:
        bl, hf, _ = system.base.forward_hidden(xin)
    logits = bl.float() + system.wiki_shared(hf.float()) + system.wiki_delta(hf.float())
    return logits.detach(), hf.float().detach()


def eval_holdout(adapter, holdout_cache, device):
    adapter.eval()
    total = 0.0
    with torch.no_grad():
        for bl, hf, targets in holdout_cache:
            residual, _ = adapter(hf, bl)
            logits = (bl + residual).float()
            nll_nats = F.cross_entropy(logits[0], targets[0], reduction="sum").item()
            total += (8.0 + nll_nats / math.log(2.0)) / (targets.shape[1] + 1)
    return float(total / len(holdout_cache))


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
    return float(canonical_bpb(z, y))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--source-unified", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--m2-data", default="")
    ap.add_argument("--wiki-valid", default="")
    ap.add_argument("--dev-file", default="")
    ap.add_argument("--preset", choices=tuple(PRESETS), default="100m")
    ap.add_argument("--seconds", type=float, default=900.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr-frac", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--aux-weight", type=float, default=0.01)
    ap.add_argument("--grad-accum", type=int, default=1)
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

    system = SSCFUnifiedSystem(a.source_unified, base_checkpoint=a.base_ckpt, device=str(device), verbose=False)
    for p in system.base.parameters(): p.requires_grad_(False)
    for p in system.wiki_shared.parameters(): p.requires_grad_(False)
    for p in system.wiki_delta.parameters(): p.requires_grad_(False)
    system.base.eval(); system.wiki_shared.eval(); system.wiki_delta.eval()

    raw = np.memmap(a.train, mode="r", dtype=np.uint8)
    holdout_start, holdout_segs = make_holdout(raw, a.holdout_bytes)
    train_end = holdout_start
    cfg = DenseMoEConfig(**PRESETS[a.preset]); cfg.validate()
    adapter = DenseMoEAdapter(cfg).to(device)
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        adapter.load_state_dict(ck.get("adapter_state", ck), strict=True)
        print("RESUME_LOADED", a.resume, flush=True)
    adapter_param_count = adapter.param_count()
    total_params = sum(p.numel() for p in system.base.parameters()) + \
        sum(p.numel() for p in system.wiki_shared.parameters()) + \
        sum(p.numel() for p in system.wiki_delta.parameters()) + int(system.m3_warm_w.size) + adapter_param_count
    print("CONFIG", json.dumps(cfg.__dict__), flush=True)
    print("PARAM_COUNT", total_params, "ADAPTER_PARAMS", adapter_param_count,
          "DEVICE", str(device), "HOLDOUT_START", holdout_start, flush=True)

    holdout_cache = []
    with torch.no_grad():
        for seg in holdout_segs:
            bl, hf = base_byte_logits(system, seg, device)
            targets = torch.from_numpy(np.asarray(seg[1:], dtype=np.int64))[None].to(device)
            holdout_cache.append((bl, hf, targets))
    holdout0 = eval_holdout(adapter, holdout_cache, device)
    print("START_HOLDOUT_RAW_BPB", round(holdout0, 5), flush=True)

    best_bpb = holdout0
    best_path = out_dir / "adapter_100m.best.pt"
    last_path = out_dir / "adapter_100m.last.pt"
    initial = {"adapter_state": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
               "config": cfg.__dict__, "step": 0, "holdout_bpb": holdout0, "records": [], "skipped": 0, "elapsed": 0.0}
    torch.save(initial, best_path)
    torch.save(initial, last_path)

    opt = torch.optim.AdamW(adapter.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = None
    if device.type == "cuda":
        try:
            scaler = torch.amp.GradScaler("cuda", init_scale=16384.0)
        except TypeError:
            scaler = torch.cuda.amp.GradScaler(init_scale=16384.0)
    rng = np.random.default_rng(a.seed)
    t0 = time.monotonic(); step = 0; skipped = 0; last_eval = t0; records = []
    while time.monotonic() - t0 < a.seconds:
        adapter.train()
        x_np = sample_train_batch(raw, rng, a.batch, a.seq, train_end)
        x = torch.from_numpy(x_np.astype(np.int64)).to(device)
        xin, targets = x[:, :-1], x[:, 1:]
        bl, hf = base_byte_logits(system, x_np, device)
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                residual, aux = adapter(hf, bl)
                logits = (bl + residual).float()
                loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1)) + a.aux_weight * aux
        else:
            residual, aux = adapter(hf, bl)
            logits = (bl + residual).float()
            loss = F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1)) + a.aux_weight * aux
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=False)
            if bool(torch.isfinite(gn)):
                scaler.step(opt)
            else:
                opt.zero_grad(set_to_none=True); skipped += 1
            scaler.update()
        else:
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=False)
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
            print(f"STEP {step} loss {float(loss.detach()):.4f} ce_bpb {float(loss.detach()) / math.log(2):.4f} "
                  f"lr {lr_t:.2e} skipped {skipped} elapsed {elapsed:.1f}", flush=True)
        now = time.monotonic()
        if now - last_eval >= a.eval_seconds or elapsed >= a.seconds:
            last_eval = now
            hb = eval_holdout(adapter, holdout_cache, device)
            row = {"step": step, "holdout_raw_bpb": hb, "elapsed": time.monotonic() - t0}
            records.append(row)
            print("HOLDOUT_EVAL", json.dumps(row), flush=True)
            ck = {"adapter_state": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                  "config": cfg.__dict__, "step": step, "holdout_bpb": hb,
                  "records": records, "skipped": skipped, "elapsed": time.monotonic() - t0}
            torch.save(ck, last_path)
            if hb < best_bpb:
                best_bpb = hb
                torch.save(ck, best_path)
                print("BEST_SAVED", best_path, round(best_bpb, 5), flush=True)
            adapter.train()

    best = torch.load(best_path, map_location="cpu", weights_only=False)
    adapter.load_state_dict(best["adapter_state"], strict=True)
    adapter.eval()
    final_holdout = eval_holdout(adapter, holdout_cache, device)
    print("FINAL_HOLDOUT_RAW_BPB", round(final_holdout, 5), flush=True)

    unified_path = out_dir / "sscf_unified_100m.pt"
    ckpt = make_unified_hybrid100m_checkpoint(
        adapter.state_dict(), cfg, a.source_unified, unified_path,
        metrics={"train_holdout_raw_bpb": final_holdout,
                 "canonical_start_holdout_raw_bpb": holdout0,
                 "train_seconds": float(best["elapsed"])},
        meta={"step": int(best["step"]), "skipped_nonfinite": int(best["skipped"]),
              "train_data": str(a.train), "base_checkpoint": str(a.base_ckpt),
              "base_checkpoint_sha256": sha256_file(a.base_ckpt),
              "source_unified_checkpoint": str(a.source_unified),
              "holdout_start": int(holdout_start),
              "calibration_excluded": [CAL_LO, CAL_HI],
              "adapter_param_count": adapter_param_count,
              "total_param_count": total_params},
    )
    print("UNIFIED_CHECKPOINT", unified_path, "format", ckpt["format"],
          "total_params", total_params, "adapter_params", adapter_param_count, flush=True)

    report = {"status": "TRAIN_DONE", "preset": a.preset,
              "total_param_count": total_params, "adapter_param_count": adapter_param_count,
              "config": cfg.__dict__, "steps": step, "skipped": skipped,
              "train_seconds": time.monotonic() - t0, "holdout_start": holdout_start,
              "start_holdout_raw_bpb": holdout0, "final_holdout_raw_bpb": final_holdout,
              "records": records, "best_step": int(best["step"]),
              "unified_checkpoint": str(unified_path),
              "base_checkpoint_sha256": sha256_file(a.base_ckpt)}
    # Persist the training report before any optional panel evaluation so a
    # downstream evaluation issue never discards the completed training data.
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2) + "\n")

    if a.eval_panels:
        if not (a.m2_data and a.wiki_valid and a.dev_file):
            print("PANEL_EVAL_SKIPPED missing paths", flush=True)
        else:
            try:
                unified_system = SSCFUnifiedHybrid100MSystem(unified_path, base_checkpoint=a.base_ckpt, device=str(device))
                segs = build_standard_segments(a.train, a.wiki_valid, a.dev_file)
                bundle = np.load(a.m2_data, allow_pickle=False)
                seg_bpbs = {}; panel_vals = {}
                for nm in NAMES:
                    seg_bpbs[nm] = score_panel_segment(unified_system, bundle, nm, segs[nm])
                for p in PANELS:
                    panel_vals[p] = float(np.mean([seg_bpbs[f"{p}__0"], seg_bpbs[f"{p}__1"]]))
                report["panel_bpb"] = panel_vals
                report["panel_bpb_segments"] = seg_bpbs
                print("PANEL_BPB", json.dumps(panel_vals), flush=True)
                print("PANEL_SEGMENTS", json.dumps(seg_bpbs), flush=True)
            except Exception as exc:
                report["panel_eval_error"] = f"{type(exc).__name__}: {exc}"
                print("PANEL_EVAL_ERROR", report["panel_eval_error"], flush=True)
                raise
            finally:
                (out_dir / "train_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("TRAIN_REPORT", out_dir / "train_report.json", flush=True)


if __name__ == "__main__":
    main()
