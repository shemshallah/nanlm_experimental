#!/usr/bin/env python3
"""Recompute cached shard experts/router on the exact portable shared-backbone distribution.

Existing shards already contain canonical/NT/fusion/y bits; this updates the
bytelm-dependent experts and static_warm view from the shared portable
checkpoint (bytelm56 external, bytelm64 static) and recomputes the causal
Bayesian router bits.  Only Wiki-source shards are reconstructible from meta
offsets; public_mix shards lack filenames in their meta and are skipped.
"""
from __future__ import annotations
import argparse, glob, json, os, time
from pathlib import Path
import numpy as np
import torch
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem
from binarylm.sscf_retrieval_unified import probs_to_bit_logits
from binarylm.sscf_unified import bayes_tier_router


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--wiki-train", required=True)
    ap.add_argument("--reuse-shard-dirs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.monotonic(); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    system = SSCFUnifiedExternalByteSystem(a.checkpoint, base_checkpoint=None, device=a.device,
                                           verbose=True, load_external=True, external_weights_dir=None)
    model = system._backbones["bytelm"][1]
    ek = system._backbones["bytelm"][0]
    cfg = system.external_config
    fusions = {f["name"]: f for f in (cfg.get("fusion_experts") or [])}
    syn = fusions["syn20"]
    views_sorted = sorted(e["id"] for e in __import__("binarylm.sscf_external_unified", fromlist=["external_view_specs"]).external_view_specs(cfg))
    fusions_sorted = sorted(fusions.keys())
    route_cfg = cfg["router"]
    def cache_idx(name):
        if name in ("static_warm", "st"): return 0
        if name == "canonical_bits": return 1
        if name in ("fusion", "wb"): return 9 + fusions_sorted.index("syn20")
        if name in fusions_sorted: return 9 + fusions_sorted.index(name)
        if name in views_sorted: return 2 + views_sorted.index(name)
        raise ValueError(name)
    route_idx = [cache_idx(n) for n in route_cfg["experts"]]
    priors = np.asarray(route_cfg.get("priors") or [0.0] * len(route_idx), dtype=np.float32)
    priors = priors - np.max(priors)
    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
    files = []
    for d in a.reuse_shard_dirs:
        for p in sorted(glob.glob(str(Path(d) / "*.npz"))):
            z = np.load(p, allow_pickle=False); meta = json.loads(str(z["meta"]))
            if meta.get("source") == "wiki_train": files.append((p, meta))
    if a.limit:
        files = files[:a.limit]
    print("WIKI_SHARDS", len(files), flush=True)
    written = 0
    for p, meta in files:
        offset = int(meta["offset"])
        seg = np.asarray(raw[offset:offset + 2048]).copy()
        with torch.no_grad():
            x = torch.from_numpy(seg[None].astype(np.int64)).to(a.device)
            system._apply_external_view(model, {"kind": ek, "local_window": 64})
            lg64 = model._byte_logits(x)[0].float().cpu()[1:]
            b64 = probs_to_bit_logits(torch.softmax(1.2 * lg64, dim=-1), seg).reshape(2048, 8).astype(np.float32)
            system._apply_external_view(model, {"kind": ek, "local_window": 56})
            lg56 = model._byte_logits(x)[0].float().cpu()[1:]
            b56 = probs_to_bit_logits(torch.softmax(1.2 * lg56, dim=-1), seg).reshape(2048, 8).astype(np.float32)
        z = np.load(p, allow_pickle=False)
        e = np.asarray(z["expert_bits"], dtype=np.float32).copy()
        y = np.asarray(z["y_bits"], dtype=np.float32)
        e[0] = b64
        by_idx = 2 + views_sorted.index("bytelm56")
        e[by_idx] = b56
        # recompute syn20 fusion with updated bytelm
        syn_idx = 9 + fusions_sorted.index("syn20")
        canb = e[1]
        fb = float(syn.get("canonical_weight", 0.0)) * canb
        for vid, w in (syn.get("external_weights") or {}).items():
            vidx = 2 + views_sorted.index(vid)
            fb = fb + float(w) * e[vidx]
        e[syn_idx] = fb
        # recompute router bits causally with the actual shared config
        zlist = [e[i].reshape(-1) for i in route_idx]
        rbits = bayes_tier_router(np.stack(zlist, 0), y.reshape(-1),
                                  alpha=float(route_cfg["alpha"]), gamma=float(route_cfg["gamma"]),
                                  priors=priors).reshape(2048, 8).astype(np.float32)
        meta2 = dict(meta); meta2["portable_aligned"] = True; meta2["portable_window_external"] = 56; meta2["portable_window_static"] = 64
        np.savez_compressed(out / Path(p).name, router_bits=rbits, expert_bits=e, y_bits=y,
                            meta=np.array(json.dumps(meta2)))
        written += 1
        if written % 10 == 0:
            print("UPGRADED", written, "sec", round(time.monotonic() - t0, 1), flush=True)
    (out / "portable_shard_report.json").write_text(json.dumps({"status": "PORTABLE_SHARDS_UPGRADED",
        "written": written, "elapsed": time.monotonic() - t0, "checkpoint": a.checkpoint}, indent=2) + "\n")
    print("DONE", written, "sec", round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
