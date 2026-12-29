#!/usr/bin/env python3
"""Build portable-aligned mixed/reasoning bit-feature shards for the shared portable unified checkpoint."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
from binarylm.sscf_retrieval_unified import probs_to_bit_logits
from binarylm.sscf_unified import bayes_tier_router


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--wiki-train", required=True)
    ap.add_argument("--mix-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-chunks", type=int, default=100)
    ap.add_argument("--mix-prob-general", type=float, default=0.55)
    ap.add_argument("--time-limit", type=float, default=150.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=7500)
    a = ap.parse_args()
    t0 = time.monotonic(); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    system = SSCFUnifiedExternalByteSystem(a.checkpoint, base_checkpoint=None, device=a.device,
                                           verbose=True, load_external=True, external_weights_dir=None)
    cfg = system.external_config
    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
    files = {}
    for name, fn in [("code_extra", "train_code_extra.raw"), ("code", "train_code.raw"),
                     ("openwebmath", "train_openwebmath.raw"), ("finemath", "train_finemath.raw"),
                     ("ultrachat", "train_ultrachat.raw"), ("fineweb_edu", "train_fineweb_edu.raw"),
                     ("fineweb", "train_fineweb.raw")]:
        fp = Path(a.mix_dir) / fn
        if fp.exists():
            files[name] = np.memmap(fp, mode="r", dtype=np.uint8)
    weights = {"code_extra": 0.15, "code": 0.10, "openwebmath": 0.10, "finemath": 0.10,
               "ultrachat": 0.08, "fineweb_edu": 0.07, "fineweb": 0.05}
    names = [n for n in weights if n in files]
    tw = sum(weights[n] for n in names)
    names = [n for n in names if weights[n] > 0]
    probs_files = {n: weights[n] / tw * a.mix_prob_general for n in names}
    view_temps = {e["id"]: float(e.get("bit_temperature", 1.0)) for e in external_view_specs(cfg)}
    views_sorted = sorted(view_temps)
    fusions = {f["name"]: f for f in (cfg.get("fusion_experts") or [])}
    fusions_sorted = sorted(fusions)
    can_temp = float(cfg.get("canonical", {}).get("bit_temperature", 1.0))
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
    rng = np.random.default_rng(a.seed)
    written = 0
    for ci in range(a.n_chunks):
        if time.monotonic() - t0 > a.time_limit:
            print("TIME_LIMIT at", ci, flush=True); break
        if names and rng.random() < a.mix_prob_general:
            dom = names[int(rng.integers(0, len(names)))] if False else None
            u = rng.random(); acc = 0.0
            for n in names:
                acc += probs_files[n] / a.mix_prob_general
                if u <= acc:
                    dom = n; break
            arr = files[dom or names[0]]
            off = int(rng.integers(0, max(1, len(arr) - 2048)))
            seg = np.asarray(arr[off:off + 2048]).copy(); src = dom or names[0]
        else:
            while True:
                off = int(rng.integers(0, len(raw) - 2_000_000 - 2048))
                if off + 2048 <= 17_500_000 or off >= 17_508_192:
                    seg = np.asarray(raw[off:off + 2048]).copy(); break
            src = "wiki_train"
        y = np.unpackbits(seg).astype(np.float32).reshape(2048, 8)
        with torch.no_grad():
            can = system.canonical_byte_logits_from_segment(seg)
            ext = system.external_logits_for_segment(seg)
            lg64 = system._portable_static_view_logits(seg)[1:].float().cpu().numpy()
        def bits_from_logits(logits, temp):
            return probs_to_bit_logits(torch.softmax(float(temp) * torch.from_numpy(np.asarray(logits, dtype=np.float32)), -1), seg).reshape(2048, 8).astype(np.float32)
        canb = bits_from_logits(can, can_temp)
        view_bits = {vid: bits_from_logits(arr, view_temps[vid]) for vid, arr in ext.items()}
        b64 = bits_from_logits(lg64, 1.2)
        fusion_bits = {}
        for fname, fe in fusions.items():
            fb = float(fe.get("canonical_weight", 0.0)) * canb
            for vid, w in (fe.get("external_weights") or {}).items():
                fb = fb + float(w) * view_bits[vid]
            fusion_bits[fname] = fb.astype(np.float32)
        experts = [b64, canb] + [view_bits[k] for k in views_sorted] + [fusion_bits[k] for k in fusions_sorted]
        e = np.stack(experts, 0).astype(np.float32)
        zlist = [e[i].reshape(-1) for i in route_idx]
        rbits = bayes_tier_router(np.stack(zlist, 0), y.reshape(-1),
                                  alpha=float(route_cfg["alpha"]), gamma=float(route_cfg["gamma"]),
                                  priors=priors).reshape(2048, 8).astype(np.float32)
        meta = json.dumps({"source": src, "offset": int(off), "seed": int(a.seed), "chunk_index": ci,
                           "portable_aligned": True, "mix_prob_general": a.mix_prob_general})
        np.savez_compressed(out / f"shard_{ci:05d}.npz", router_bits=rbits, expert_bits=e,
                            y_bits=y, meta=np.array(meta))
        written += 1
        if written % 10 == 0:
            print("SHARD", ci, src, "sec", round(time.monotonic() - t0, 1), flush=True)
    (out / "portable_build_report.json").write_text(json.dumps({
        "status": "PORTABLE_SHARDS_BUILT", "written": written, "out_dir": str(out),
        "elapsed": time.monotonic() - t0}, indent=2) + "\n")
    print("DONE", written, "sec", round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
