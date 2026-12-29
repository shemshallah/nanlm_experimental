#!/usr/bin/env python3
"""Fast batched train-calib evaluation for v6 SelfExtension on cached actual bits.

The cache is produced from the frozen v5 unified pipeline on train_calib__0..3
only; it is used for selection, never for training.  Each extension payload is
evaluated in one batched forward over the four segments (same 2048-byte state
carry as the full score_segment path).
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.sscf_self_v6 import SelfExtension


def load_cache(path):
    z = np.load(path, allow_pickle=False)
    prefs = [f"train_calib__{j}" for j in range(4)]
    rb = np.stack([z[p + "__router"] for p in prefs]).astype(np.float32)
    eb = np.stack([z[p + "__expert"] for p in prefs]).astype(np.float32)
    yb = np.stack([z[p + "__y"] for p in prefs]).astype(np.float32)
    return prefs, rb, eb, yb


def bpb(out, y):
    return float(F.binary_cross_entropy_with_logits(out, y).item() / math.log(2.0) * 8.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--extension", action="append", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-persistent", action="store_true",
                    help="seed self-state from zeros/trained parameters instead of checkpoint persistent buffers")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    prefs, rb_np, eb_np, yb_np = load_cache(a.cache)
    dev = a.device
    rb = torch.from_numpy(rb_np).to(dev); eb = torch.from_numpy(eb_np).to(dev); yb = torch.from_numpy(yb_np).to(dev)
    base = bpb(rb, yb)
    report = {"status": "SELF_V6_CALIB_CACHE_EVAL", "router_bpb": base, "candidates": []}
    print("ROUTER", round(base, 6), flush=True)
    for ep in a.extension:
        t0 = time.monotonic()
        payload = torch.load(ep, map_location="cpu", weights_only=False)
        if "state_dict" not in payload and "weights" in payload:
            payload = payload["weights"]["self_extension"]
        ext = SelfExtension.from_payload(payload).to(dev).eval()
        with torch.no_grad():
            out, info = ext.forward_bits(rb, eb, yb, use_persistent=not a.no_persistent)
        per = {}
        for j, p in enumerate(prefs):
            per[p] = bpb(out[j], yb[j])
        mean = float(np.mean(list(per.values())))
        rec = {"extension": ep, "mean_bpb": mean, "delta_vs_router": base - mean,
               "segments": per, "gate": float(ext.self_gate.detach()),
               "sec": time.monotonic() - t0}
        report["candidates"].append(rec)
        print(json.dumps(rec), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
