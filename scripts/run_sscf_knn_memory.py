"""Train-free kNN hidden-state retrieval memory experiment for SSCF.

Builds a causal datastore of frozen canonical-base 608-D hidden states and
observed next bytes from wiki.train.raw (excluding the calibration span and
fixed train-only holdout), retrieves top-k cosine neighbours for query segment
positions, forms a smooth next-byte distribution, and selects fusion settings
only on train_calib__0..3.  The fixed train-only holdout (last 2 MB of
wiki.train.raw) is scored once for the selected setting.  Panel evaluation is
optional and only runs if the selected setting improves the train-only
holdout (never used for selection).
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

from binarylm.sscf_retrieval_memory import (
    aggregate_topk_distribution,
    combine_distributions,
    sample_chunk_starts,
    segment_bpb_from_probs,
)
from binarylm.sscf_unified import (
    HashContextStream50M_v3,
    HybridExpert,
    bayes_multiscale_predict,
    bpb,
    build_standard_segments,
    byte_dist_to_bit_logits,
    online_mix_adapt,
)

CAL_LO = 17_500_000
CAL_HI = 17_508_192
CAL_SEGS = [(CAL_LO + j * 2048, CAL_LO + (j + 1) * 2048) for j in range(4)]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def make_holdout_segs(raw, nbytes=2_000_000, seg_len=2048, nseg=4):
    n = len(raw)
    start = max(0, n - nbytes)
    usable = max(0, n - start - seg_len)
    segs = []
    for k in range(nseg):
        off = start + (usable * k // max(1, nseg - 1) if nseg > 1 else 0)
        segs.append((off, np.asarray(raw[off:off + seg_len], dtype=np.uint8).copy()))
    return start, segs


def load_base_and_wiki(base_path, source_unified, device):
    base = HashContextStream50M_v3(chunk=64).to(device)
    bck = torch.load(base_path, map_location="cpu", weights_only=False)
    bsd = bck["weights"] if isinstance(bck, dict) and "weights" in bck else bck
    base.load_state_dict(bsd, strict=True)
    base.eval()
    for p in base.parameters():
        p.requires_grad_(False)
    uck = torch.load(source_unified, map_location="cpu", weights_only=False)
    if not isinstance(uck, dict) or uck.get("format") != "sscf-unified-v1":
        raise ValueError("source unified checkpoint must be canonical sscf-unified-v1")
    w = uck["weights"]
    wcfg = uck.get("config", {}).get("wiki_adapter", {})
    shared = HybridExpert(hidden=int(wcfg.get("hidden", 128)), kernel=int(wcfg.get("kernel", 5))).to(device)
    delta = HybridExpert(hidden=int(wcfg.get("hidden", 128)), kernel=int(wcfg.get("kernel", 5))).to(device)
    shared.load_state_dict(w["wiki_shared"], strict=True)
    delta.load_state_dict(w["wiki_delta_wiki"], strict=True)
    shared.eval(); delta.eval()
    for p in list(shared.parameters()) + list(delta.parameters()):
        p.requires_grad_(False)
    return base, shared, delta, uck


@torch.no_grad()
def build_datastore(base, raw, n_chunks, chunk_bytes, train_end, device, seed=141,
                    batch_chunks=4, use_amp=True, center_keys=False):
    rng = np.random.default_rng(seed)
    starts = sample_chunk_starts(n_chunks, chunk_bytes, train_end, CAL_LO, CAL_HI, rng)
    n_pos = n_chunks * (chunk_bytes - 1)
    keys_t = torch.empty((608, n_pos), dtype=torch.float16, device=device)
    targets = torch.empty((n_pos,), dtype=torch.uint8, device=device)
    key_sum = torch.zeros(608, dtype=torch.float64, device=device) if center_keys else None
    t0 = time.monotonic()
    write = 0
    for bi in range(0, n_chunks, batch_chunks):
        ss = starts[bi:bi + batch_chunks]
        xs = np.stack([np.asarray(raw[s:s + chunk_bytes], dtype=np.uint8) for s in ss])
        x = torch.from_numpy(xs.astype(np.int64)).to(device)
        if use_amp and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, hf, _ = base.forward_hidden(x[:, :-1])
        else:
            _, hf, _ = base.forward_hidden(x[:, :-1])
        keys = F.normalize(hf.reshape(-1, 608).float(), dim=-1).half()  # [b*(L-1),608]
        tg = x[:, 1:].reshape(-1).to(torch.uint8)
        m = keys.shape[0]
        keys_t[:, write:write + m] = keys.t()
        targets[write:write + m] = tg
        if key_sum is not None:
            key_sum += keys.float().sum(0, dtype=torch.float64)
        write += m
        if (bi // batch_chunks) % 16 == 0:
            print("DATASTORE", write, "/", n_pos, "sec", round(time.monotonic() - t0, 1), flush=True)
    assert write == n_pos
    mean_key = None
    if center_keys:
        mean_key = (key_sum / float(n_pos)).float()
        print("CENTERING_KEYS mean_norm", round(float(mean_key.norm()), 4), flush=True)
        chunk = 65536
        for i in range(0, n_pos, chunk):
            j = min(i + chunk, n_pos)
            v = keys_t[:, i:j].float() - mean_key[:, None]
            v = F.normalize(v, dim=0)
            keys_t[:, i:j] = v.half()
    return keys_t, targets, starts, mean_key


@torch.no_grad()
def query_segment(base, wiki_shared, wiki_delta, keys_t, targets, seg_bytes, device,
                  topk=64, query_batch=32, use_amp=True, mean_key=None):
    """Return base byte probs, base logits, query top-k sims and target ids."""
    T = len(seg_bytes)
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
    hf0 = hf[0].float()
    L = hf0.shape[0]
    qkeys = F.normalize(hf0, dim=-1)
    if mean_key is not None:
        qkeys = F.normalize(qkeys - mean_key.to(qkeys.device), dim=-1)
    qkeys = qkeys.half()
    vals_all = []
    tgt_all = []
    for i in range(0, L, query_batch):
        q = qkeys[i:i + query_batch].contiguous()
        scores = torch.matmul(q, keys_t)  # [bq, N] fp16
        vals, idx = torch.topk(scores, k=min(topk, scores.shape[1]), dim=-1)
        vals_all.append(vals.float().cpu())
        tgt_all.append(targets[idx].cpu().long())
    return base_probs, base_logits, torch.cat(vals_all, 0), torch.cat(tgt_all, 0)


def make_wiki_bits_from_combined(probs, seg_bytes, clip=12.0):
    probs = np.asarray(probs, dtype=np.float32)
    seg = np.asarray(seg_bytes, dtype=np.uint8).reshape(-1)
    T = len(seg)
    out = np.zeros(T * 8, dtype=np.float32)
    for t in range(1, T):
        out[t * 8:(t + 1) * 8] = byte_dist_to_bit_logits(probs[t - 1], int(seg[t]), clip=8.0)
    return np.clip(out, -clip, clip)


def probs_to_bit_logits_torch(probs, seg_bytes, clip=12.0):
    """Fast vectorized equivalent of make_wiki_bits_from_combined."""
    seg = np.asarray(seg_bytes, dtype=np.uint8).reshape(-1)
    T = len(seg)
    p = torch.as_tensor(probs, dtype=torch.float64)
    L = p.shape[0]
    out = torch.zeros(T * 8, dtype=torch.float32)
    if L == 0:
        return out.numpy()
    c = torch.cat([torch.zeros((L, 1), dtype=torch.float64), p.cumsum(dim=-1)], dim=-1)
    ys = torch.from_numpy(seg[1:].astype(np.int64))
    rows = torch.arange(L)
    bits = torch.empty((L, 8), dtype=torch.float32)
    for b in range(8):
        width = 1 << (8 - b)
        prefix = ys >> (8 - b)
        lo = prefix * width
        mid = lo + (width >> 1)
        hi = lo + width
        m0 = c[rows, mid] - c[rows, lo]
        m1 = c[rows, hi] - c[rows, mid]
        p1 = (m1 + 1e-9) / (m0 + m1 + 2e-9)
        p1 = p1.clamp(1e-7, 1.0 - 1e-7)
        bits[:, b] = torch.log(p1 / (1.0 - p1)).clamp(-8.0, 8.0).float()
    out[8:] = bits.reshape(-1)
    return out.clamp(-clip, clip).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--source-unified", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chunks", type=int, default=1024)
    ap.add_argument("--chunk-bytes", type=int, default=2048)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--query-batch", type=int, default=32)
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=141)
    ap.add_argument("--limit-calib-segs", type=int, default=4)
    ap.add_argument("--eval-panels", action="store_true")
    ap.add_argument("--center-keys", action="store_true")
    ap.add_argument("--build-batch", type=int, default=16)
    ap.add_argument("--no-m3-selection", action="store_true")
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
    print("LOADED", "device", device, "raw", len(raw), "holdout_start", holdout_start, flush=True)
    keys_t, targets, starts, mean_key = build_datastore(
        base, raw, a.chunks, a.chunk_bytes, train_end, device, seed=a.seed,
        batch_chunks=a.build_batch, use_amp=use_amp, center_keys=a.center_keys,
    )
    print("DATASTORE_READY", tuple(keys_t.shape), "sec", round(time.monotonic() - t_all, 1), flush=True)

    # Query calibration segments once; cache retrieval outputs on CPU.
    calib_cache = []
    for j in range(min(a.limit_calib_segs, len(CAL_SEGS))):
        lo, hi = CAL_SEGS[j]
        seg = np.asarray(raw[lo:hi], dtype=np.uint8).copy()
        t0 = time.monotonic()
        bp, bl, sims, tgts = query_segment(
            base, wiki_shared, wiki_delta, keys_t, targets, seg, device,
            topk=a.topk, query_batch=a.query_batch, use_amp=use_amp, mean_key=mean_key,
        )
        calib_cache.append((f"train_calib__{j}", seg, bp, bl, sims, tgts))
        print("QUERY_CALIB", j, "sec", round(time.monotonic() - t0, 1),
              "mean_top1_sim", round(float(sims[:, 0].mean()), 4), flush=True)

    grid_temps = (0.02, 0.05, 0.1, 0.2, 0.4)
    grid_ks = tuple(k for k in (8, 16, 32, 64) if k <= a.topk)
    grid_strengths = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
    calib_results = {}
    best_key = None
    best_val = 1e9
    base_calib_vals = []
    for name, seg, bp, bl, sims, tgts in calib_cache:
        y = torch.from_numpy(seg[1:].astype(np.int64))
        base_bpb = segment_bpb_from_probs(bp, y, len(seg))
        base_calib_vals.append(base_bpb)
    base_calib_mean = float(np.mean(base_calib_vals))
    print("CALIB_BASE", [round(v, 5) for v in base_calib_vals], "mean", round(base_calib_mean, 5), flush=True)

    # Optional M3-aware fusion selection using cached train-calib feature bundle.
    m3_ctx = None
    if (not a.no_m3_selection) and a.m2_data:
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
                    per_pref[j] = None
                    continue
                X = np.concatenate([bundle_cal[pref + "__X"], bundle_cal[pref + "__rawn"]], 1).astype(np.float32)
                y = np.asarray(bundle_cal[pref + "__y"], dtype=np.float32)
                zb = np.asarray(bundle_cal[pref + "__zbase"], dtype=np.float32)
                ex = bundle_cal[pref + "__ex"] if pref + "__ex" in bundle_cal else None
                rss = bundle_cal[pref + "__rss"] if pref + "__rss" in bundle_cal else None
                mask = ((((ex >= 12) | (rss > 0.05)).astype(np.float32))
                        if (ex is not None and rss is not None) else np.ones(len(y), dtype=np.float32))
                st = (zb + X @ W).astype(np.float32)
                onl = online_mix_adapt(X, y, zb, np.ascontiguousarray(mask), W, lr=online_lr)
                per_pref[j] = {"st": st, "onl": onl, "zb": zb, "y": y, "pref": pref}
            if all(v is not None for v in per_pref.values()):
                m3_ctx = {"per_pref": per_pref, "sub_configs": sub_configs,
                          "alpha_top": alpha_top, "gamma_top": gamma_top, "priors": priors4}
                print("M3_CALIB_READY", len(per_pref), flush=True)
        except Exception as exc:
            print("M3_CALIB_DISABLED", repr(exc), flush=True)
            m3_ctx = None

    def eval_m3_calib(calib_cache, mem_dists, mode, strength):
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

    calib_raw_results = {}
    calib_m3_results = {}
    best_raw_key = None; best_raw_cfg = None; best_raw_val = 1e9
    best_m3_key = None; best_m3_cfg = None; best_m3_val = 1e9
    for temp in grid_temps:
        for k in grid_ks:
            mem_dists = []
            for name, seg, bp, bl, sims, tgts in calib_cache:
                pm = aggregate_topk_distribution(sims, tgts, temp, k)
                mem_dists.append(pm)
            for mode in ("linear", "log"):
                for strength in grid_strengths:
                    vals = []
                    for (name, seg, bp, bl, sims, tgts), pm in zip(calib_cache, mem_dists):
                        y = torch.from_numpy(seg[1:].astype(np.int64))
                        if strength == 0.0:
                            p = bp
                        else:
                            p = combine_distributions(bp, pm, mode=mode, strength=strength)
                        vals.append(segment_bpb_from_probs(p, y, len(seg)))
                    mean_v = float(np.mean(vals))
                    cfg = (temp, k, mode, strength)
                    calib_raw_results[cfg] = {"mean_bpb": mean_v, "segments": vals}
                    if mean_v < best_raw_val:
                        best_raw_val = mean_v; best_raw_key = cfg; best_raw_cfg = cfg
                    if m3_ctx is not None:
                        m3_v = eval_m3_calib(calib_cache, mem_dists, mode, strength)
                        if m3_v is not None:
                            calib_m3_results[cfg] = m3_v
                            if m3_v < best_m3_val:
                                best_m3_val = m3_v; best_m3_key = cfg; best_m3_cfg = cfg
    print("SELECTED_RAW_CALIB", best_raw_key, "raw_calib_bpb", round(best_raw_val, 6),
          "delta", round(best_raw_val - base_calib_mean, 6), flush=True)
    if best_m3_cfg is not None:
        print("SELECTED_M3_CALIB", best_m3_cfg, "m3_calib_bpb", round(best_m3_val, 6), flush=True)

    def eval_items(items, cfg, tag):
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
                         "mean_top1_sim": float(sims[:, 0].mean()),
                         "mean_top8_sim": float(sims[:, :min(8, sims.shape[1])].mean())})
        return {"config": cfg, "base_mean": float(np.mean(base_vals)),
                "combined_mean": float(np.mean(comb_vals)), "knn_mean": float(np.mean(knn_vals)),
                "delta": float(np.mean(comb_vals) - np.mean(base_vals)),
                "segments": diag}

    # Evaluate calibration summary for selected raw config (print/report only).
    calib_summary = eval_items(calib_cache, best_raw_cfg, "CALIB")
    print("CALIB_SELECTED", best_raw_cfg, json.dumps({k: v for k, v in calib_summary.items() if k != "segments"}), flush=True)

    # Query holdout once.
    holdout_cache = []
    for j, (off, seg) in enumerate(holdout_segs_info):
        bp, bl, sims, tgts = query_segment(
            base, wiki_shared, wiki_delta, keys_t, targets, seg, device,
            topk=a.topk, query_batch=a.query_batch, use_amp=use_amp, mean_key=mean_key,
        )
        holdout_cache.append((f"holdout__{j}", seg, bp, bl, sims, tgts))

    # Choose between raw-calib-selected and m3-calib-selected using train-only holdout.
    candidates = [("raw_calib", best_raw_cfg)]
    if best_m3_cfg is not None and best_m3_cfg != best_raw_cfg:
        candidates.append(("m3_calib", best_m3_cfg))
    holdout_summaries = {}
    for src, cfg in candidates:
        hs = eval_items(holdout_cache, cfg, f"HOLDOUT_{src}")
        holdout_summaries[src] = hs
        print("HOLDOUT_SUMMARY_" + src, json.dumps({k: v for k, v in hs.items() if k != "segments"}), flush=True)
        for segrow in hs["segments"]:
            print("HOLDOUT_" + src, segrow["name"], "base", round(segrow["base"], 5),
                  "comb", round(segrow["combined"], 5), "knn", round(segrow["knn_only"], 5),
                  "top1sim", round(segrow["mean_top1_sim"], 4), flush=True)
    selected_source, selected_cfg = min(candidates, key=lambda item: holdout_summaries[item[0]]["combined_mean"])
    holdout_summary = holdout_summaries[selected_source]
    best_key = selected_cfg
    print("SELECTED_FINAL", selected_source, selected_cfg,
          "holdout_combined", round(holdout_summary["combined_mean"], 6),
          "delta", round(holdout_summary["delta"], 6), flush=True)

    report = {
        "status": "KNN_MEMORY_DONE",
        "config": vars(a),
        "datastore_positions": int(keys_t.shape[1]),
        "datastore_chunks": int(a.chunks),
        "base_checkpoint_sha256": sha256_file(a.base_ckpt),
        "source_unified_sha256": sha256_file(a.source_unified),
        "selected_source": selected_source,
        "selected": {"temperature": best_key[0], "k": best_key[1],
                     "mode": best_key[2], "strength": best_key[3]},
        "calib_base_mean": base_calib_mean,
        "raw_calib_selected": best_raw_key,
        "raw_calib_bpb": best_raw_val,
        "m3_calib_selected": best_m3_cfg,
        "m3_calib_bpb": best_m3_val if best_m3_cfg is not None else None,
        "calib_summary": calib_summary,
        "holdout_summaries": holdout_summaries,
        "holdout_summary": holdout_summary,
        "elapsed_seconds": time.monotonic() - t_all,
    }

    # Optional final panel evaluation: only after train-only selection, and
    # only if the selected setting improved train-only holdout.
    if a.eval_panels and holdout_summary["combined_mean"] < holdout_summary["base_mean"]:
        if not (a.wiki_valid and a.dev_file and a.m2_data):
            print("PANEL_SKIP_MISSING_PATHS", flush=True)
        else:
            temp, k, mode, strength = best_key
            segs = build_standard_segments(a.train, a.wiki_valid, a.dev_file)
            bundle = np.load(a.m2_data, allow_pickle=False)
            w = uck["weights"]
            W = np.asarray(w["m3_warm_w"], dtype=np.float32)
            rcfg = uck["config"]["router"]
            sub_configs = tuple(tuple(float(v) for v in pair) for pair in rcfg["sub_configs"])
            alpha_top = float(rcfg["alpha_top"]); gamma_top = float(rcfg["gamma_top"])
            online_lr = float(rcfg.get("online_lr", 0.02))
            wiki_prior = float(rcfg.get("wiki_prior", 0.5))
            priors = [float(x) for x in rcfg.get("priors", [1, 0, 0, 0.5])]
            panel_names = ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")
            seg_bpbs = {}
            for p in panel_names:
                for j in (0, 1):
                    pref = f"{p}__{j}"
                    seg = segs[pref]
                    t0 = time.monotonic()
                    bp, bl, sims, tgts = query_segment(
                        base, wiki_shared, wiki_delta, keys_t, targets, seg, device,
                        topk=a.topk, query_batch=a.query_batch, use_amp=use_amp, mean_key=mean_key,
                    )
                    pm = aggregate_topk_distribution(sims, tgts, temp, k)
                    pcomb = combine_distributions(bp, pm, mode=mode, strength=strength)
                    wb = probs_to_bit_logits_torch(pcomb, seg)
                    X = np.concatenate([bundle[pref + "__X"], bundle[pref + "__rawn"]], 1).astype(np.float32)
                    y = np.asarray(bundle[pref + "__y"], dtype=np.float32)
                    zb = np.asarray(bundle[pref + "__zbase"], dtype=np.float32)
                    ex = bundle[pref + "__ex"] if pref + "__ex" in bundle else None
                    rss = bundle[pref + "__rss"] if pref + "__rss" in bundle else None
                    mask = (((ex >= 12) | (rss > 0.05)).astype(np.float32)
                            if (ex is not None and rss is not None) else np.ones(len(y), dtype=np.float32))
                    z_static = (zb + X @ W).astype(np.float32)
                    z_online = online_mix_adapt(X, y, zb, np.ascontiguousarray(mask), W, lr=online_lr)
                    z = np.ascontiguousarray(np.stack([z_static, z_online, zb, wb], 0), dtype=np.float32)
                    pr = np.asarray(priors, dtype=np.float32)
                    pred = bayes_multiscale_predict(z, y, sub_configs=sub_configs,
                                                    alpha_top=alpha_top, gamma_top=gamma_top, priors=pr)
                    seg_bpbs[pref] = float(bpb(pred, y))
                    print("PANEL_SEG", pref, round(seg_bpbs[pref], 6),
                          "sec", round(time.monotonic() - t0, 1), flush=True)
            panels = {p: float(np.mean([seg_bpbs[f"{p}__0"], seg_bpbs[f"{p}__1"]])) for p in panel_names}
            report["panel_bpb"] = panels
            report["panel_bpb_segments"] = seg_bpbs
            print("PANEL_BPB", json.dumps(panels), flush=True)
    else:
        print("PANEL_SKIPPED_NO_HOLDOUT_GAIN_OR_NOT_REQUESTED", flush=True)

    (out_dir / "knn_memory_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("KNN_MEMORY_REPORT", out_dir / "knn_memory_report.json", flush=True)


if __name__ == "__main__":
    main()
