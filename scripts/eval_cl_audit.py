#!/usr/bin/env python3
"""Evaluate sequential checkpoints on the continual-learning audit blocks.

Reports per-block and per-task zero-retrieval raw BPB plus optional official
train-calib/holdout raw and true metrics.  The first checkpoint is the
baseline; ``delta_bpb = current - baseline`` (negative = improvement; for old
tasks positive = forgetting/regression, for new_* tasks negative = learning).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binarylm.bitfirst_unified import (  # noqa: E402
    evaluate_train_calib_bpb,
    load_unified_checkpoint,
    param_breakdown,
    param_count,
)


def pp_kwargs(meta: dict) -> dict:
    ep = (meta or {}).get("eval_postprocess") or {}
    ec = ep.get("online_residual_extra_channels")
    return dict(
        online_bayes=bool(ep.get("online_bayes", False)),
        bayes_prior_full=float(ep.get("bayes_prior_full", 10.0)),
        bayes_alpha=float(ep.get("bayes_alpha", 0.25)),
        bayes_gamma=float(ep.get("bayes_gamma", 0.999)),
        online_residual=bool(ep.get("online_residual", False)),
        online_residual_lr=float(ep.get("online_residual_lr", 0.02)),
        online_residual_buckets=int(ep.get("online_residual_buckets", 5)),
        online_residual_mask=ep.get("online_residual_mask"),
        online_residual_rich_ppm=bool(ep.get("online_residual_rich_ppm", False)),
        online_residual_extra_channels=ec,
        online_residual_base_lr_mult=float(ep.get("online_residual_base_lr_mult", 1.0)),
        online_residual_bias_lr_mult=float(ep.get("online_residual_bias_lr_mult", 1.0)),
        online_residual_grad_decay=float(ep.get("online_residual_grad_decay", 1.0)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", action="append", required=True,
                    help="checkpoint path; first is baseline (may repeat)")
    ap.add_argument("--blocks", required=True, help="cl_audit_blocks_v1.npz")
    ap.add_argument("--wiki-train", default="")
    ap.add_argument("--retrieval-calib-cache", default="")
    ap.add_argument("--holdout-bytes", default="")
    ap.add_argument("--holdout-feats", default="")
    ap.add_argument("--holdout-offset", type=int, default=25_000_000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    device = a.device
    z = np.load(a.blocks)
    names = [str(x) for x in z["names"].tolist()]
    tasks = [str(x) for x in z["tasks"].tolist()]
    arr = np.asarray(z["bytes"], dtype=np.uint8)
    calib = None
    calib_retr = None
    if a.wiki_train:
        raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
        calib = np.stack([
            np.asarray(raw[17_500_000 + j * 2048:
                           17_500_000 + (j + 1) * 2048], dtype=np.uint8).copy()
            for j in range(4)
        ])
        if a.retrieval_calib_cache:
            calib_retr = np.load(a.retrieval_calib_cache)["feats"].astype(np.float32)
    hold = None
    hold_feats = None
    if a.holdout_bytes and a.wiki_train:
        raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
        off = int(a.holdout_offset)
        hold = np.stack([
            np.asarray(raw[off + j * 2048:off + (j + 1) * 2048],
                       dtype=np.uint8).copy() for j in range(4)
        ])
        if a.holdout_feats:
            hold_feats = torch.from_numpy(
                np.load(a.holdout_feats).astype(np.float32)).to(device)

    results = {}
    base_pp = None
    for ci, path in enumerate(a.checkpoint):
        name = Path(path).stem
        model, meta = load_unified_checkpoint(path, device=device)
        model.eval()
        if isinstance(meta, dict) and (meta.get("eval_postprocess") or {}):
            if base_pp is None:
                base_pp = meta.get("eval_postprocess")
        elif base_pp is not None:
            meta = dict(meta or {})
            meta["eval_postprocess"] = base_pp
        rec = {
            "path": str(path),
            "step": (meta or {}).get("step"),
            "version": (meta or {}).get("promoted_version"),
            "params": int(param_count(model)),
            "param_breakdown": param_breakdown(model),
            "blocks": {}, "tasks": {},
        }
        by_task: dict[str, list[float]] = {}
        for i, nm in enumerate(names):
            b = arr[i].reshape(4, 2048)
            bpb, segs = evaluate_train_calib_bpb(
                model, b, device=device, retr_logits=None,
                return_breakdown=False)
            rec["blocks"][nm] = float(bpb)
            by_task.setdefault(tasks[i], []).append(float(bpb))
        rec["tasks"] = {k: float(np.mean(v)) for k, v in sorted(by_task.items())}
        rec["tasks_equal_weight"] = float(np.mean(list(rec["tasks"].values())))
        rec["blocks_mean"] = float(np.mean(list(rec["blocks"].values())))
        if calib is not None:
            rb = evaluate_train_calib_bpb(model, calib, device=device,
                                          retr_logits=calib_retr,
                                          return_breakdown=True)
            rec["calib_raw"] = float(rb["bpb"])
            rec["calib_core"] = float(rb.get("core_bpb", 0.0))
            if calib_retr is not None:
                kw = pp_kwargs(meta)
                tb, tsegs = evaluate_train_calib_bpb(
                    model, calib, device=device, retr_logits=calib_retr,
                    return_breakdown=False, **kw)
                rec["calib_true"] = float(tb)
                rec["calib_true_segments"] = [float(x) for x in tsegs]
        if hold is not None:
            hb, hsegs = evaluate_train_calib_bpb(
                model, hold, device=device, retr_logits=hold_feats,
                return_breakdown=False)
            rec["holdout_raw"] = float(hb)
            rec["holdout_raw_segments"] = [float(x) for x in hsegs]
            if hold_feats is not None:
                kw = pp_kwargs(meta)
                htb, htsegs = evaluate_train_calib_bpb(
                    model, hold, device=device, retr_logits=hold_feats,
                    return_breakdown=False, **kw)
                rec["holdout_true"] = float(htb)
                rec["holdout_true_segments"] = [float(x) for x in htsegs]
        results[name] = rec
        print("CL_AUDIT", name, json.dumps({
            "tasks": {k: round(v, 8) for k, v in rec["tasks"].items()},
            "calib_raw": round(rec.get("calib_raw", float("nan")), 8),
            "calib_true": round(rec.get("calib_true", float("nan")), 8),
            "holdout_raw": round(rec.get("holdout_raw", float("nan")), 8),
            "holdout_true": round(rec.get("holdout_true", float("nan")), 8),
        }), flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    base_name = Path(a.checkpoint[0]).stem
    base = results[base_name]
    deltas = {}
    for name, rec in results.items():
        if name == base_name:
            continue
        d = {"tasks": {k: rec["tasks"][k] - base["tasks"][k]
                       for k in base["tasks"]},
             "blocks_mean": rec["blocks_mean"] - base["blocks_mean"]}
        for k in ["calib_raw", "calib_true", "holdout_raw", "holdout_true"]:
            if k in rec and k in base:
                d[k] = rec[k] - base[k]
        d["new_tasks_gain"] = {
            k: base["tasks"][k] - rec["tasks"][k]
            for k in base["tasks"] if k.startswith("new_")
        }
        d["old_tasks_forgetting"] = {
            k: rec["tasks"][k] - base["tasks"][k]
            for k in base["tasks"] if not k.startswith("new_")
        }
        deltas[name] = d
        print("CL_DELTA", name, json.dumps(d), flush=True)
    out = {"baseline": base_name, "blocks": str(a.blocks),
           "results": results, "deltas_vs_baseline": deltas}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))
    print("CL_AUDIT_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
