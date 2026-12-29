#!/usr/bin/env python3
"""Reload and evaluate the single-weight bit-first unified symbiotic checkpoint.

Selection/scoring uses train_calib__0..3 only.  Conditional-bit BPB is computed
through the unified byte->bits path; cached causal char-context and word-bigram
retrieval channels (train-only corpus, calibration span/holdout excluded) feed
the same bit-core residual fusion head.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from binarylm.bitfirst_unified import (
    CHECKPOINT_FORMAT,
    build_v7d_features,
    build_v8_rich_features,
    evaluate_train_calib_bpb,
    load_unified_checkpoint,
    param_breakdown,
    param_count,
)


def compute_retrieval_feats(wiki: str, segments: np.ndarray, cal_lo: int,
                            cal_hi: int, holdout: int,
                            orders, ctx_alphas, wb_beta: float) -> np.ndarray:
    from binarylm.sscf_unified import CausalCorpusMemory
    cm = CausalCorpusMemory(
        str(wiki), orders=tuple(orders), alphas=tuple(float(x) for x in ctx_alphas),
        word_K=16, word_betas=(), word_bigram_betas=(float(wb_beta),),
        exclude_span=(int(cal_lo), int(cal_hi)),
        holdout_bytes=int(holdout), cache_dir=None)
    ctx, _ = cm.scan(segments, use_cache=False)
    wb, _ = cm.scan_word_bigram(segments, use_cache=False)
    chans = [ctx[i] for i in range(ctx.shape[0])] + [wb[0]]
    return np.stack(chans, axis=2).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--wiki-train", default="/home/ubuntu/data/v3data/wiki.train.raw")
    ap.add_argument("--cal-offset", type=int, default=17_500_000)
    ap.add_argument("--cal-hi", type=int, default=17_508_192)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--segment-bytes", type=int, default=2048)
    ap.add_argument("--retrieval-calib-cache", default="")
    ap.add_argument("--mask-corpus", default="/home/ubuntu/data/v3data/wiki.train.maskedpool.raw")
    ap.add_argument("--retrieval-orders", default="2,4,6,8,10,12,16")
    ap.add_argument("--retrieval-ctx-alphas", default="1.0,2.0")
    ap.add_argument("--retrieval-wb-beta", type=float, default=0.02)
    ap.add_argument("--no-retrieval", action="store_true")
    ap.add_argument("--online-bayes", dest="online_bayes",
                    action="store_true", default=None)
    ap.add_argument("--no-online-bayes", dest="online_bayes",
                    action="store_false")
    ap.add_argument("--bayes-prior-full", type=float, default=None)
    ap.add_argument("--bayes-alpha", type=float, default=None)
    ap.add_argument("--bayes-gamma", type=float, default=None)
    ap.add_argument("--online-residual", dest="online_residual",
                    action="store_true", default=None)
    ap.add_argument("--no-online-residual", dest="online_residual",
                    action="store_false")
    ap.add_argument("--online-residual-lr", type=float, default=None)
    ap.add_argument("--online-residual-buckets", type=int, default=None)
    ap.add_argument("--online-residual-mask", default="")
    ap.add_argument("--online-residual-rich-ppm", dest="online_residual_rich_ppm",
                    action="store_true", default=None)
    ap.add_argument("--no-online-residual-rich-ppm",
                    dest="online_residual_rich_ppm", action="store_false")
    ap.add_argument("--online-residual-extra-channels", default=None,
                    help="comma-separated indices in concatenated [old40 | rich16] extra channels")
    ap.add_argument("--online-residual-base-lr-mult", type=float, default=None)
    ap.add_argument("--online-residual-bias-lr-mult", type=float, default=None)
    ap.add_argument("--online-residual-grad-decay", type=float, default=None)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    device = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    model, meta = load_unified_checkpoint(a.checkpoint, device=device)
    model.eval()
    ep = meta.get("eval_postprocess") if isinstance(meta, dict) else None
    if not isinstance(ep, dict):
        ep = {}
    if a.online_bayes is None:
        a.online_bayes = bool(ep.get("online_bayes", False))
    if a.bayes_prior_full is None:
        a.bayes_prior_full = float(ep.get("bayes_prior_full", 10.0))
    if a.bayes_alpha is None:
        a.bayes_alpha = float(ep.get("bayes_alpha", 0.25))
    if a.bayes_gamma is None:
        a.bayes_gamma = float(ep.get("bayes_gamma", 0.999))
    if a.online_residual is None:
        a.online_residual = bool(ep.get("online_residual", False))
    if a.online_residual_lr is None:
        a.online_residual_lr = float(ep.get("online_residual_lr", 0.02))
    if a.online_residual_buckets is None:
        a.online_residual_buckets = int(ep.get("online_residual_buckets", 5))
    if a.online_residual_rich_ppm is None:
        a.online_residual_rich_ppm = bool(ep.get("online_residual_rich_ppm", False))
    if a.online_residual_extra_channels is None:
        ec = ep.get("online_residual_extra_channels")
        if ec is not None:
            a.online_residual_extra_channels = ",".join(str(int(x)) for x in ec)
    if a.online_residual_base_lr_mult is None:
        a.online_residual_base_lr_mult = float(ep.get("online_residual_base_lr_mult", 1.0))
    if a.online_residual_bias_lr_mult is None:
        a.online_residual_bias_lr_mult = float(ep.get("online_residual_bias_lr_mult", 1.0))
    if a.online_residual_grad_decay is None:
        a.online_residual_grad_decay = float(ep.get("online_residual_grad_decay", 1.0))
    extra_channels = None
    if (a.online_residual_extra_channels is not None
            and str(a.online_residual_extra_channels).strip()):
        extra_channels = [int(x) for x in str(a.online_residual_extra_channels).split(",")
                          if x.strip()]
    res_mask = None
    if str(a.online_residual_mask).strip():
        res_mask = [float(x) for x in str(a.online_residual_mask).split(",") if x.strip()]
    elif "online_residual_mask" in ep and ep["online_residual_mask"] is not None:
        res_mask = [float(x) for x in ep["online_residual_mask"]]
    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
    calib = np.stack([
        np.asarray(raw[a.cal_offset + j * a.segment_bytes:
                       a.cal_offset + (j + 1) * a.segment_bytes], dtype=np.uint8).copy()
        for j in range(4)
    ])
    retr = None
    R = int(getattr(model.fusion, "n_retrieval_channels", 0))
    if not a.no_retrieval and R > 0:
        if str(a.retrieval_calib_cache).strip():
            cache = Path(a.retrieval_calib_cache)
        elif R == 56:
            cache = Path("/home/ubuntu/work/retr_calib_v8.npz")
        elif R == 40:
            cache = Path("/home/ubuntu/work/retr_calib_v7d.npz")
        elif R == 25:
            cache = Path("/home/ubuntu/work/retr_calib_v7c.npz")
        else:
            cache = Path("/home/ubuntu/work/retr_calib_v4.npz")
        feats = None
        cache_bytes_match = False
        cache_shape_match = False
        if cache is not None and cache.exists():
            z = np.load(cache)
            cand = np.asarray(z["feats"], dtype=np.float32)
            same_bytes = True
            if "bytes" in z.files:
                zb = np.asarray(z["bytes"], dtype=np.uint8)
                if zb.shape != calib.shape or not np.array_equal(zb, calib):
                    same_bytes = False
            cache_bytes_match = same_bytes
            cache_shape_match = (cand.shape[:2] == calib.shape
                                 and cand.shape[2] == R)
            if same_bytes and cache_shape_match:
                feats = cand
        if feats is None:
            if R == 56:
                feats = build_v8_rich_features(
                    calib, raw_path=a.wiki_train,
                    mask_path=a.mask_corpus, cal_lo=a.cal_offset,
                    cal_hi=a.cal_hi, holdout_bytes=a.holdout_bytes)
            elif R == 40:
                feats = build_v7d_features(
                    calib, raw_path=a.wiki_train,
                    mask_path=a.mask_corpus, cal_lo=a.cal_offset,
                    cal_hi=a.cal_hi, holdout_bytes=a.holdout_bytes)
            else:
                orders = [int(x) for x in str(a.retrieval_orders).split(",") if x.strip()]
                ctx_alphas = [float(x) for x in str(a.retrieval_ctx_alphas).split(",") if x.strip()]
                feats = compute_retrieval_feats(
                    a.wiki_train, calib, a.cal_offset, a.cal_hi, a.holdout_bytes,
                    orders, ctx_alphas, a.retrieval_wb_beta)
            can_write_cache = (cache is not None
                               and (not cache.exists()
                                    or (cache_bytes_match and cache_shape_match)))
            if can_write_cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache, bytes=calib, feats=feats)
        retr = torch.from_numpy(feats).to(device)
    bpb, segs = evaluate_train_calib_bpb(
        model, calib, device=device, retr_logits=retr,
        online_bayes=bool(a.online_bayes),
        bayes_prior_full=float(a.bayes_prior_full),
        bayes_alpha=float(a.bayes_alpha),
        bayes_gamma=float(a.bayes_gamma),
        online_residual=bool(a.online_residual),
        online_residual_lr=float(a.online_residual_lr),
        online_residual_buckets=int(a.online_residual_buckets),
        online_residual_mask=res_mask,
        online_residual_rich_ppm=bool(a.online_residual_rich_ppm),
        online_residual_extra_channels=extra_channels,
        online_residual_base_lr_mult=float(a.online_residual_base_lr_mult),
        online_residual_bias_lr_mult=float(a.online_residual_bias_lr_mult),
        online_residual_grad_decay=float(a.online_residual_grad_decay))
    out = {
        "checkpoint": a.checkpoint,
        "format": CHECKPOINT_FORMAT,
        "train_calib_bpb": bpb,
        "train_calib_segments": segs,
        "online_bayes": bool(a.online_bayes),
        "bayes_prior_full": float(a.bayes_prior_full),
        "bayes_alpha": float(a.bayes_alpha),
        "bayes_gamma": float(a.bayes_gamma),
        "online_residual": bool(a.online_residual),
        "online_residual_lr": float(a.online_residual_lr),
        "online_residual_buckets": int(a.online_residual_buckets),
        "online_residual_mask": res_mask,
        "online_residual_rich_ppm": bool(a.online_residual_rich_ppm),
        "online_residual_extra_channels": extra_channels,
        "online_residual_base_lr_mult": float(a.online_residual_base_lr_mult),
        "online_residual_bias_lr_mult": float(a.online_residual_bias_lr_mult),
        "online_residual_grad_decay": float(a.online_residual_grad_decay),
        "params": param_count(model),
        "param_breakdown": param_breakdown(model),
        "meta": meta,
    }
    print("EVAL", json.dumps(out), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
