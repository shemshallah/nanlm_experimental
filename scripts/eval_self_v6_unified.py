#!/usr/bin/env python3
"""Evaluate a unified v5/v6 checkpoint with optional self-extension on cached M3 segments.

By default evaluates only train_calib__0..3 (selection-safe). Pass --panels
explicitly once a configuration is fixed to open the held-out panels.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem
from binarylm.sscf_self_v6 import SelfExtension
from binarylm.sscf_unified import build_standard_segments, bpb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--m2-data", required=True)
    ap.add_argument("--wiki-train", required=True)
    ap.add_argument("--wiki-valid", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--extension", default="", help="optional saved SelfExtension payload .pt")
    ap.add_argument("--panels", action="store_true", help="explicitly open held-out panels after config is fixed")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.monotonic()
    system = SSCFUnifiedExternalByteSystem(
        a.checkpoint, base_checkpoint=None, device=a.device, verbose=True,
        load_external=True, external_weights_dir=None)
    ext = SelfExtension.from_payload(torch.load(a.extension, map_location="cpu", weights_only=False)) if a.extension else None
    if ext is not None:
        ext.to(a.device).eval()
    prefs = [f"train_calib__{j}" for j in range(4)]
    if a.panels:
        prefs += [f"{p}__{j}" for p in ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise") for j in (0, 1)]
    segs = build_standard_segments(a.wiki_train, a.wiki_valid, a.dev)
    Z = np.load(a.m2_data, allow_pickle=False)
    out = {"status": "SELF_V6_UNIFIED_EVAL", "checkpoint": a.checkpoint, "extension": a.extension or None,
           "prefixes": prefs, "segments": {}}
    for pref in prefs:
        seg = segs[pref]
        X = np.asarray(Z[pref + "__X"], dtype=np.float32)
        rawn = np.asarray(Z[pref + "__rawn"], dtype=np.float32)
        y = np.asarray(Z[pref + "__y"], dtype=np.float32)
        zb = np.asarray(Z[pref + "__zbase"], dtype=np.float32)
        can = system.canonical_byte_logits_from_segment(seg)
        extl = system.external_logits_for_segment(seg)
        r5 = system.score_segment(seg, X, y, zb, rawn=rawn, canonical_logits=can, external_logits=extl)
        rec = {"v5_bpb": float(r5["bpb"])}
        if ext is not None:
            system.set_self_extension(ext)
            r6 = system.score_segment(seg, X, y, zb, rawn=rawn, canonical_logits=can, external_logits=extl)
            rec["v6_bpb"] = float(r6["bpb"])
            rec["self_info"] = r6["extras"].get("self_v6")
            system.set_self_extension(None)
        out["segments"][pref] = rec
        print(pref, json.dumps(rec), "sec", round(time.monotonic() - t0, 1), flush=True)
    cal = [out["segments"][f"train_calib__{j}"]["v5_bpb"] for j in range(4)]
    out["calib_v5_mean"] = float(np.mean(cal))
    if ext is not None:
        out["calib_v6_mean"] = float(np.mean([out["segments"][f"train_calib__{j}"]["v6_bpb"] for j in range(4)]))
    if a.panels:
        out["panels"] = {p: float(np.mean([out["segments"][f"{p}__{j}"][("v6_bpb" if ext is not None else "v5_bpb")] for j in (0, 1)]))
                         for p in ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")}
    print("SUMMARY", json.dumps({k: v for k, v in out.items() if k != "segments"}), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
