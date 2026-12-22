#!/usr/bin/env python3
"""Precompute bit-feature shards for v6 self-extension training on GPU/CPU.

This is the compute-multiplier front-end: run the expensive frozen unified
feeders once per training chunk, cache the bit-first router/expert logits and
bit labels, then train/retrain the tiny v6 self extension cheaply on the cache
without re-running the 570M backbone.

Proxy mode (default) uses the ``syn20`` fusion of canonical + NoTokenLM + bytelm
bits as router_bits, because the cached M3 static-arm feature bundle only
exists for the fixed train_calib/panel segments.  All expert bits (canonical,
six NoTokenLM views, bytelm, syn20) are stored for the extension.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


def _bits_from_logits(logits: np.ndarray, temp: float, seg: np.ndarray) -> np.ndarray:
    from binarylm.sscf_retrieval_unified import probs_to_bit_logits
    logits = np.asarray(logits, dtype=np.float32)
    probs = torch.softmax(float(temp) * torch.from_numpy(logits), dim=-1)
    return probs_to_bit_logits(probs, seg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--train", required=True, help="wiki.train.raw")
    ap.add_argument("--mix-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-chunks", type=int, default=16)
    ap.add_argument("--mix-prob-public", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=7001)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--holdout-bytes", type=int, default=2_000_000)
    ap.add_argument("--cal-lo", type=int, default=17_500_000)
    ap.add_argument("--cal-hi", type=int, default=17_508_192)
    ap.add_argument("--no-external-load", action="store_true")
    ap.add_argument("--no-count-memory", action="store_true",
                    help="disable the domain-agnostic causal suffix count-memory expert bits")
    a = ap.parse_args()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
    from binarylm.sscf_self_v6 import CausalCountMemory
    system = SSCFUnifiedExternalByteSystem(
        a.checkpoint, base_checkpoint=None, device=a.device, verbose=True,
        load_external=not a.no_external_load, external_weights_dir=None)
    raw = np.memmap(a.train, mode="r", dtype=np.uint8)
    mix = []
    if a.mix_dir:
        for fp in sorted(Path(a.mix_dir).glob("train_*.raw")):
            mix.append(np.memmap(str(fp), mode="r", dtype=np.uint8))
    view_temps = {e["id"]: float(e["bit_temperature"]) for e in external_view_specs(system.external_config)}
    can_temp = float(system.external_config.get("canonical", {}).get("bit_temperature", 0.65))
    fusions = system.external_config.get("fusion_experts") or []
    syn_cfg = next((f for f in fusions if f.get("name") == "syn20"), fusions[-1] if fusions else None)
    if syn_cfg is None:
        raise ValueError("checkpoint external config lacks fusion experts for proxy bit source")
    rng = np.random.default_rng(a.seed)
    t0 = time.monotonic(); written = 0
    for ci in range(a.n_chunks):
        if a.time_limit and time.monotonic() - t0 > a.time_limit:
            print("TIME_LIMIT at chunk", ci, flush=True); break
        if mix and rng.random() < a.mix_prob_public:
            arr = mix[int(rng.integers(0, len(mix)))]
            off = int(rng.integers(0, max(1, len(arr) - 2048)))
            seg = np.asarray(arr[off:off + 2048], dtype=np.uint8).copy(); src = "public_mix"
        else:
            while True:
                off = int(rng.integers(0, len(raw) - a.holdout_bytes - 2048))
                if off + 2048 <= a.cal_lo or off >= a.cal_hi:
                    seg = np.asarray(raw[off:off + 2048], dtype=np.uint8).copy(); break
            src = "wiki_train"
        with torch.no_grad():
            can = system.canonical_byte_logits_from_segment(seg)
            ext = system.external_logits_for_segment(seg)
        T = len(seg)
        yb = np.unpackbits(seg).astype(np.float32).reshape(T, 8)
        canb = _bits_from_logits(can, can_temp, seg)
        view_bits = {k: _bits_from_logits(v, view_temps.get(k, 1.0), seg) for k, v in ext.items()}
        router = np.ascontiguousarray(
            float(syn_cfg.get("canonical_weight", 0.0)) * canb, dtype=np.float32)
        for vid, w in (syn_cfg.get("external_weights") or {}).items():
            router = router + float(w) * view_bits[vid]
        exp_list = [canb] + [view_bits[k] for k in sorted(view_bits)] + [router]
        if not a.no_count_memory:
            gm = CausalCountMemory().forward_bits(seg)
            exp_list.append(gm.reshape(-1).astype(np.float32))
        expert_bits = np.stack([x.reshape(T, 8) for x in exp_list], axis=0).astype(np.float32)
        router_bits = router.reshape(T, 8).astype(np.float32)
        meta = json.dumps({
            "source": src, "offset": int(off), "seed": int(a.seed),
            "proxy_router": "syn20", "count_memory": (not a.no_count_memory), "chunk_index": ci,
        })
        path = out_dir / f"shard_{ci:05d}.npz"
        np.savez_compressed(path, router_bits=router_bits, expert_bits=expert_bits,
                            y_bits=yb, meta=np.array(meta))
        written += 1
        print("SHARD", ci, src, "T", T, "E", len(exp_list), "sec", round(time.monotonic() - t0, 1), flush=True)
    report = {"status": "BIT_FEATURE_CACHE_DONE", "written": written, "out_dir": str(out_dir),
              "proxy_router": "syn20", "count_memory": (not a.no_count_memory), "mix_prob_public": a.mix_prob_public,
              "elapsed": time.monotonic() - t0}
    (out_dir / "cache_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("DONE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
