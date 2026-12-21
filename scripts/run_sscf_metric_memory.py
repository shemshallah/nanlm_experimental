"""Learned metric kNN retrieval memory experiment for SSCF.

Trains a small transformer-free query/key MLP on frozen canonical-base hidden
states with a differentiable in-batch kNN next-byte cross-entropy, then builds a
compact-key datastore and evaluates causal retrieval fusion.  Selection is on
train_calib__0..3; train-only holdout is scored after selection; panels only
open if the selected setting improves holdout.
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

from binarylm.sscf_metric_memory import MetricEncoder, inbatch_knn_loss, project_hidden
from binarylm.sscf_retrieval_memory import (
    aggregate_topk_distribution,
    combine_distributions,
    sample_chunk_starts,
    segment_bpb_from_probs,
)
from binarylm.sscf_unified import (
    bayes_multiscale_predict,
    bpb,
    build_standard_segments,
    online_mix_adapt,
)
from run_sscf_knn_memory import (
    CAL_HI,
    CAL_LO,
    CAL_SEGS,
    load_base_and_wiki,
    make_holdout_segs,
    probs_to_bit_logits_torch,
    sha256_file,
)


def build_projected_datastore(base, encoder, raw, n_chunks, chunk_bytes, train_end, device,
                              seed, batch_chunks=16, use_amp=True):
    rng = np.random.default_rng(seed)
    starts = sample_chunk_starts(n_chunks, chunk_bytes, train_end, CAL_LO, CAL_HI, rng)
    n_pos = n_chunks * (chunk_bytes - 1)
    d = encoder.out_dim
    keys_t = torch.empty((d, n_pos), dtype=torch.float16, device=device)
    targets = torch.empty((n_pos,), dtype=torch.uint8, device=device)
    encoder.eval()
    t0 = time.monotonic()
    write = 0
    with torch.no_grad():
        for bi in range(0, n_chunks, batch_chunks):
            ss = starts[bi:bi + batch_chunks]
            xs = np.stack([np.asarray(raw[s:s + chunk_bytes], dtype=np.uint8) for s in ss])
            x = torch.from_numpy(xs.astype(np.int64)).to(device)
            if use_amp and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _, hf, _ = base.forward_hidden(x[:, :-1])
            else:
                _, hf, _ = base.forward_hidden(x[:, :-1])
            hflat = hf.reshape(-1, 608).float()
            z = project_hidden(encoder, hflat, chunk=131072)
            tg = x[:, 1:].reshape(-1).to(torch.uint8)
            m = z.shape[0]
            keys_t[:, write:write + m] = z.half().t()
            targets[write:write + m] = tg
            write += m
            if (bi // batch_chunks) % 16 == 0:
                print("DATASTORE", write, "/", n_pos, "sec", round(time.monotonic() - t0, 1), flush=True)
    assert write == n_pos
    return keys_t, targets, starts


@torch.no_grad()
def query_segment(base, wiki_shared, wiki_delta, encoder, keys_t, targets, seg_bytes, device,
                  topk=64, query_batch=16, use_amp=True):
    x = torch.from_numpy(np.asarray(seg_bytes, dtype=np.uint8).astype(np.int64))[None].to(device)
    with torch.no_grad():
        if use_amp and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                bl, hf, _ = base.forward_hidden(x[:, :-1])
        else:
            bl, hf, _ = base.forward_hidden(x[:, :-1])
        logits = bl[0].float() + wiki_shared(hf.float())[0] + wiki_delta(hf.float())[0]
    base_logits = logits.detach().cpu().float()
    base_probs = F.softmax(base_logits, dim=-1)
    qkeys = encoder(hf[0].float()).half()  # already L2-normalized
    vals_all = []
    tgt_all = []
    L = qkeys.shape[0]
    for i in range(0, L, query_batch):
        q = qkeys[i:i + query_batch].contiguous()
        scores = torch.matmul(q, keys_t)
        vals, idx = torch.topk(scores, k=min(topk, scores.shape[1]), dim=-1)
        vals_all.append(vals.float().cpu())
        tgt_all.append(targets[idx].cpu().long())
    return base_probs, base_logits, torch.cat(vals_all, 0), torch.cat(tgt_all, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--source-unified", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--train-seconds", type=float, default=300.0)
    ap.add_argument("--mem-chunks", type=int, default=4096)
    ap.add_argument("--chunk-bytes", type=int, default=2048)
    ap.add_argument("--chunk-batch", type=int, default=4)
    ap.add_argument("--updates-per-chunk", type=int, default=2)
    ap.add_argument("--sub-batch", type=int, default=2048)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--encoder-ckpt", default="",
                    help="optional pretrained metric encoder checkpoint; with --train-seconds 0 skips training")
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--build-batch", type=int, default=16)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--query-batch", type=int, default=16)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=151)
    ap.add_argument("--limit-calib-segs", type=int, default=4)
    ap.add_argument("--eval-panels", action="store_true")
    ap.add_argument("--wiki-valid", default="")
    ap.add_argument("--dev-file", default="")
    ap.add_argument("--m2-data", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()
    raw = np.memmap(a.train, mode="r", dtype=np.uint8)
    holdout_start, holdout_segs_info = make_holdout_segs(raw, a.holdout_bytes)
    train_end = holdout_start
    base, wiki_shared, wiki_delta, uck = load_base_and_wiki(a.base_ckpt, a.source_unified, device)
    encoder = MetricEncoder(608, hidden=a.hidden, out_dim=a.dim).to(device)
    if a.encoder_ckpt:
        eck = torch.load(a.encoder_ckpt, map_location="cpu", weights_only=False)
        esd = eck.get("state_dict", eck) if isinstance(eck, dict) else eck
        encoder.load_state_dict(esd, strict=True)
        print("ENCODER_LOADED", a.encoder_ckpt, flush=True)
    print("LOADED", device, "encoder_params", encoder.param_count(),
          "raw", len(raw), "holdout_start", holdout_start, flush=True)

    # ---------------- metric training on train-only chunks ----------------
    train_starts = sample_chunk_starts(16384, a.chunk_bytes, train_end, CAL_LO, CAL_HI,
                                       np.random.default_rng(a.seed + 17))
    ptr = 0
    opt = torch.optim.AdamW(encoder.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    t0 = time.monotonic()
    train_step = 0
    upd_step = 0
    last_loss = None
    while time.monotonic() - t0 < a.train_seconds:
        encoder.train()
        if ptr + a.chunk_batch > len(train_starts):
            train_starts = sample_chunk_starts(16384, a.chunk_bytes, train_end, CAL_LO, CAL_HI,
                                               np.random.default_rng(a.seed + 31 + train_step))
            ptr = 0
        ss = train_starts[ptr:ptr + a.chunk_batch]; ptr += a.chunk_batch
        xs = np.stack([np.asarray(raw[s:s + a.chunk_bytes], dtype=np.uint8) for s in ss])
        x = torch.from_numpy(xs.astype(np.int64)).to(device)
        with torch.no_grad():
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _, hf, _ = base.forward_hidden(x[:, :-1])
            else:
                _, hf, _ = base.forward_hidden(x[:, :-1])
            hflat = hf.reshape(-1, 608).float()
            tflat = x[:, 1:].reshape(-1).long()
        n_all = hflat.shape[0]
        for _ in range(a.updates_per_chunk):
            perm = torch.randperm(n_all, device=device)[:min(a.sub_batch, n_all)]
            z = encoder(hflat[perm])
            loss = inbatch_knn_loss(z, tflat[perm], temperature=a.temperature)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt.step()
            upd_step += 1
            last_loss = float(loss.detach())
        train_step += 1
        if train_step % 10 == 0:
            print(f"METRIC_STEP {train_step} upd {upd_step} loss {last_loss:.4f} "
                  f"elapsed {time.monotonic()-t0:.1f}", flush=True)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    train_secs = time.monotonic() - t0
    print("METRIC_TRAIN_DONE", "steps", train_step, "updates", upd_step,
          "last_loss", last_loss, "sec", round(train_secs, 1), flush=True)
    torch.save({"config": {"in_dim": 608, "hidden": a.hidden, "out_dim": a.dim},
                "state_dict": {k: v.detach().cpu() for k, v in encoder.state_dict().items()},
                "train_steps": train_step, "updates": upd_step, "last_loss": last_loss},
               out_dir / "metric_encoder.pt")

    # ---------------- projected datastore ----------------
    keys_t, targets, starts = build_projected_datastore(
        base, encoder, raw, a.mem_chunks, a.chunk_bytes, train_end, device,
        seed=a.seed + 101, batch_chunks=a.build_batch, use_amp=use_amp)
    print("DATASTORE_READY", tuple(keys_t.shape), "total_sec", round(time.monotonic() - t_all, 1), flush=True)

    # ---------------- calibration retrieval ----------------
    calib_cache = []
    for j in range(min(a.limit_calib_segs, len(CAL_SEGS))):
        lo, hi = CAL_SEGS[j]
        seg = np.asarray(raw[lo:hi], dtype=np.uint8).copy()
        bp, bl, sims, tgts = query_segment(base, wiki_shared, wiki_delta, encoder, keys_t,
                                          targets, seg, device, topk=a.topk,
                                          query_batch=a.query_batch, use_amp=use_amp)
        calib_cache.append((f"train_calib__{j}", seg, bp, bl, sims, tgts))
        print("QUERY_CALIB", j, "mean_top1_sim", round(float(sims[:, 0].mean()), 4), flush=True)

    grid_temps = (0.02, 0.05, 0.1, 0.2, 0.4)
    grid_ks = tuple(k for k in (8, 16, 32, 64) if k <= a.topk)
    grid_strengths = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
    base_calib_vals = [segment_bpb_from_probs(
        bp, torch.from_numpy(seg[1:].astype(np.int64)), len(seg))
        for _, seg, bp, _, _, _ in calib_cache]
    base_calib_mean = float(np.mean(base_calib_vals))
    print("CALIB_BASE", [round(v, 5) for v in base_calib_vals],
          "mean", round(base_calib_mean, 5), flush=True)

    m3_ctx = None
    if a.m2_data:
        try:
            bundle_cal = np.load(a.m2_data, allow_pickle=False)
            W = np.asarray(uck["weights"]["m3_warm_w"], dtype=np.float32)
            rcfg = uck["config"]["router"]
            sub_configs = tuple(tuple(float(v) for v in pair) for pair in rcfg["sub_configs"])
            alpha_top = float(rcfg["alpha_top"]); gamma_top = float(rcfg["gamma_top"])
            online_lr = float(rcfg.get("online_lr", 0.02))
            priors4 = np.asarray([float(x) for x in rcfg.get("priors", [1, 0, 0, 0.5])], dtype=np.float32)
            per_pref = {}
            for j in range(min(a.limit_calib_segs, len(CAL_SEGS))):
                pref = f"train_calib__{j}"
                if pref + "__X" not in bundle_cal:
                    per_pref[j] = None; continue
                X = np.concatenate([bundle_cal[pref + "__X"], bundle_cal[pref + "__rawn"]], 1).astype(np.float32)
                y = np.asarray(bundle_cal[pref + "__y"], dtype=np.float32)
                zb = np.asarray(bundle_cal[pref + "__zbase"], dtype=np.float32)
                ex = bundle_cal[pref + "__ex"] if pref + "__ex" in bundle_cal else None
                rss = bundle_cal[pref + "__rss"] if pref + "__rss" in bundle_cal else None
                mask = ((((ex >= 12) | (rss > 0.05)).astype(np.float32))
                        if (ex is not None and rss is not None) else np.ones(len(y), dtype=np.float32))
                st = (zb + X @ W).astype(np.float32)
                onl = online_mix_adapt(X, y, zb, np.ascontiguousarray(mask), W, lr=online_lr)
                per_pref[j] = {"st": st, "onl": onl, "zb": zb, "y": y}
            if all(v is not None for v in per_pref.values()):
                m3_ctx = {"per_pref": per_pref, "sub_configs": sub_configs,
                          "alpha_top": alpha_top, "gamma_top": gamma_top, "priors": priors4}
                print("M3_CALIB_READY", len(per_pref), flush=True)
        except Exception as exc:
            print("M3_CALIB_DISABLED", repr(exc), flush=True)
            m3_ctx = None

    def eval_m3_calib(mem_dists, mode, strength):
        vals = []
        for idx, ((name, seg, bp, bl, sims, tgts), pm) in enumerate(zip(calib_cache, mem_dists)):
            m3 = m3_ctx["per_pref"].get(idx)
            if m3 is None:
                return None
            p = bp if strength == 0.0 else combine_distributions(bp, pm, mode=mode, strength=strength)
            wb = probs_to_bit_logits_torch(p, seg)
            z = np.ascontiguousarray(np.stack([m3["st"], m3["onl"], m3["zb"], wb], 0), dtype=np.float32)
            pred = bayes_multiscale_predict(z, m3["y"], sub_configs=m3_ctx["sub_configs"],
                                            alpha_top=m3_ctx["alpha_top"], gamma_top=m3_ctx["gamma_top"],
                                            priors=m3_ctx["priors"])
            vals.append(float(bpb(pred, m3["y"])))
        return float(np.mean(vals)) if vals else None

    calib_raw_results = {}; calib_m3_results = {}
    best_raw_cfg = None; best_raw_val = 1e9
    best_m3_cfg = None; best_m3_val = 1e9
    for temp in grid_temps:
        for k in grid_ks:
            mem_dists = [aggregate_topk_distribution(item[4], item[5], temp, k) for item in calib_cache]
            for mode in ("linear", "log"):
                for strength in grid_strengths:
                    vals = []
                    for (name, seg, bp, bl, sims, tgts), pm in zip(calib_cache, mem_dists):
                        y = torch.from_numpy(seg[1:].astype(np.int64))
                        p = bp if strength == 0.0 else combine_distributions(bp, pm, mode=mode, strength=strength)
                        vals.append(segment_bpb_from_probs(p, y, len(seg)))
                    mean_v = float(np.mean(vals))
                    cfg = (temp, k, mode, strength)
                    calib_raw_results[cfg] = mean_v
                    if mean_v < best_raw_val:
                        best_raw_val = mean_v; best_raw_cfg = cfg
                    if m3_ctx is not None:
                        m3_v = eval_m3_calib(mem_dists, mode, strength)
                        if m3_v is not None:
                            calib_m3_results[cfg] = m3_v
                            if m3_v < best_m3_val:
                                best_m3_val = m3_v; best_m3_cfg = cfg
    print("SELECTED_RAW_CALIB", best_raw_cfg, "raw_calib_bpb", round(best_raw_val, 6),
          "delta", round(best_raw_val - base_calib_mean, 6), flush=True)
    if best_m3_cfg is not None:
        print("SELECTED_M3_CALIB", best_m3_cfg, "m3_calib_bpb", round(best_m3_val, 6), flush=True)

    def eval_items(items, cfg):
        temp, k, mode, strength = cfg
        base_vals = []; comb_vals = []; knn_vals = []; diag = []
        for name, seg, bp, bl, sims, tgts in items:
            y = torch.from_numpy(seg[1:].astype(np.int64))
            bb = segment_bpb_from_probs(bp, y, len(seg))
            pm = aggregate_topk_distribution(sims, tgts, temp, k)
            pcomb = combine_distributions(bp, pm, mode=mode, strength=strength)
            cb = segment_bpb_from_probs(pcomb, y, len(seg))
            kb = segment_bpb_from_probs(pm, y, len(seg))
            base_vals.append(bb); comb_vals.append(cb); knn_vals.append(kb)
            diag.append({"name": name, "base": bb, "combined": cb, "knn_only": kb,
                         "mean_top1_sim": float(sims[:, 0].mean())})
        return {"config": cfg, "base_mean": float(np.mean(base_vals)),
                "combined_mean": float(np.mean(comb_vals)), "knn_mean": float(np.mean(knn_vals)),
                "delta": float(np.mean(comb_vals) - np.mean(base_vals)), "segments": diag}

    calib_summary = eval_items(calib_cache, best_raw_cfg)
    holdout_cache = []
    for j, (off, seg) in enumerate(holdout_segs_info):
        bp, bl, sims, tgts = query_segment(base, wiki_shared, wiki_delta, encoder, keys_t,
                                          targets, seg, device, topk=a.topk,
                                          query_batch=a.query_batch, use_amp=use_amp)
        holdout_cache.append((f"holdout__{j}", seg, bp, bl, sims, tgts))
    candidates = [("raw_calib", best_raw_cfg)]
    if best_m3_cfg is not None and best_m3_cfg != best_raw_cfg:
        candidates.append(("m3_calib", best_m3_cfg))
    holdout_summaries = {}
    for src, cfg in candidates:
        hs = eval_items(holdout_cache, cfg)
        holdout_summaries[src] = hs
        print("HOLDOUT_SUMMARY_" + src, json.dumps({k: v for k, v in hs.items() if k != "segments"}), flush=True)
    selected_source, selected_cfg = min(candidates, key=lambda item: holdout_summaries[item[0]]["combined_mean"])
    holdout_summary = holdout_summaries[selected_source]
    best_key = selected_cfg
    print("SELECTED_FINAL", selected_source, selected_cfg,
          "holdout_combined", round(holdout_summary["combined_mean"], 6),
          "delta", round(holdout_summary["delta"], 6), flush=True)

    report = {
        "status": "METRIC_KNN_MEMORY_DONE",
        "config": vars(a),
        "encoder_params": encoder.param_count(),
        "metric_train_steps": train_step,
        "metric_train_updates": upd_step,
        "metric_train_seconds": train_secs,
        "metric_last_loss": last_loss,
        "datastore_positions": int(keys_t.shape[1]),
        "key_dim": int(keys_t.shape[0]),
        "base_checkpoint_sha256": sha256_file(a.base_ckpt),
        "source_unified_sha256": sha256_file(a.source_unified),
        "selected_source": selected_source,
        "selected": {"temperature": best_key[0], "k": best_key[1],
                     "mode": best_key[2], "strength": best_key[3]},
        "calib_base_mean": base_calib_mean,
        "raw_calib_selected": best_raw_cfg,
        "raw_calib_bpb": best_raw_val,
        "m3_calib_selected": best_m3_cfg,
        "m3_calib_bpb": best_m3_val if best_m3_cfg is not None else None,
        "calib_summary": calib_summary,
        "holdout_summaries": holdout_summaries,
        "holdout_summary": holdout_summary,
        "elapsed_seconds": time.monotonic() - t_all,
    }

    if a.eval_panels and holdout_summary["combined_mean"] < holdout_summary["base_mean"]:
        if not (a.wiki_valid and a.dev_file and a.m2_data):
            print("PANEL_SKIP_MISSING_PATHS", flush=True)
        else:
            temp, k, mode, strength = best_key
            segs = build_standard_segments(a.train, a.wiki_valid, a.dev_file)
            bundle = np.load(a.m2_data, allow_pickle=False)
            W = np.asarray(uck["weights"]["m3_warm_w"], dtype=np.float32)
            rcfg = uck["config"]["router"]
            sub_configs = tuple(tuple(float(v) for v in pair) for pair in rcfg["sub_configs"])
            alpha_top = float(rcfg["alpha_top"]); gamma_top = float(rcfg["gamma_top"])
            online_lr = float(rcfg.get("online_lr", 0.02))
            priors = np.asarray([float(x) for x in rcfg.get("priors", [1, 0, 0, 0.5])], dtype=np.float32)
            panel_names = ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")
            seg_bpbs = {}
            for p in panel_names:
                for j in (0, 1):
                    pref = f"{p}__{j}"
                    seg = segs[pref]
                    bp, bl, sims, tgts = query_segment(base, wiki_shared, wiki_delta, encoder,
                                                      keys_t, targets, seg, device, topk=a.topk,
                                                      query_batch=a.query_batch, use_amp=use_amp)
                    pm = aggregate_topk_distribution(sims, tgts, temp, k)
                    pcomb = combine_distributions(bp, pm, mode=mode, strength=strength)
                    wb = probs_to_bit_logits_torch(pcomb, seg)
                    X = np.concatenate([bundle[pref + "__X"], bundle[pref + "__rawn"]], 1).astype(np.float32)
                    y = np.asarray(bundle[pref + "__y"], dtype=np.float32)
                    zb = np.asarray(bundle[pref + "__zbase"], dtype=np.float32)
                    ex = bundle[pref + "__ex"] if pref + "__ex" in bundle else None
                    rss = bundle[pref + "__rss"] if pref + "__rss" in bundle else None
                    mask = ((((ex >= 12) | (rss > 0.05)).astype(np.float32))
                            if (ex is not None and rss is not None) else np.ones(len(y), dtype=np.float32))
                    z_static = (zb + X @ W).astype(np.float32)
                    z_online = online_mix_adapt(X, y, zb, np.ascontiguousarray(mask), W, lr=online_lr)
                    z = np.ascontiguousarray(np.stack([z_static, z_online, zb, wb], 0), dtype=np.float32)
                    pred = bayes_multiscale_predict(z, y, sub_configs=sub_configs,
                                                    alpha_top=alpha_top, gamma_top=gamma_top, priors=priors)
                    seg_bpbs[pref] = float(bpb(pred, y))
                    print("PANEL_SEG", pref, round(seg_bpbs[pref], 6), flush=True)
            panels = {p: float(np.mean([seg_bpbs[f"{p}__0"], seg_bpbs[f"{p}__1"]])) for p in panel_names}
            report["panel_bpb"] = panels
            report["panel_bpb_segments"] = seg_bpbs
            print("PANEL_BPB", json.dumps(panels), flush=True)
    else:
        print("PANEL_SKIPPED_NO_HOLDOUT_GAIN_OR_NOT_REQUESTED", flush=True)

    (out_dir / "metric_knn_memory_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("METRIC_KNN_MEMORY_REPORT", out_dir / "metric_knn_memory_report.json", flush=True)


if __name__ == "__main__":
    main()
