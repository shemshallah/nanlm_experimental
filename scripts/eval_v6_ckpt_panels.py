#!/usr/bin/env python3
"""Evaluate a unified v6 checkpoint on train-calib and (explicitly) held-out panels.

Base v5 bit logits/expert bits are computed once per segment, then the v6
SelfExtension is evaluated in one batch over all segments (memory writes are
per-example independent, so batched scores equal single-segment scores).
Panels are only opened when --panels is passed.
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem
from binarylm.sscf_self_v6 import SelfExtension, pack_expert_bits_for_self
from binarylm.sscf_unified import build_standard_segments


def bpb_t(out, y):
    return float(F.binary_cross_entropy_with_logits(out, y).item() / math.log(2.0) * 8.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--m2-data", required=True)
    ap.add_argument("--wiki-train", required=True)
    ap.add_argument("--wiki-valid", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--extension", default="", help="optional external SelfExtension payload override")
    ap.add_argument("--panels", action="store_true", help="explicitly open held-out panels once config is fixed")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.monotonic()
    system = SSCFUnifiedExternalByteSystem(
        a.checkpoint, base_checkpoint=None, device=a.device, verbose=True,
        load_external=True, external_weights_dir=None)
    # Extension to evaluate: explicit payload or embedded in checkpoint.
    if a.extension:
        ext_payload = torch.load(a.extension, map_location="cpu", weights_only=False)
        if "state_dict" not in ext_payload and "weights" in ext_payload:
            ext_payload = ext_payload["weights"]["self_extension"]
    else:
        raw = torch.load(a.checkpoint, map_location="cpu", weights_only=False) if isinstance(a.checkpoint, str) else a.checkpoint
        ext_payload = ((raw.get("weights") or {}).get("self_extension"))
        if ext_payload is None:
            raise SystemExit("checkpoint has no embedded self_extension; pass --extension")
    ext = SelfExtension.from_payload(ext_payload).to(a.device).eval()
    system.set_self_extension(None)  # compute base v5 predictions explicitly

    segs = build_standard_segments(a.wiki_train, a.wiki_valid, a.dev)
    Z = np.load(a.m2_data, allow_pickle=False)
    prefs = [f"train_calib__{j}" for j in range(4)]
    panel_names = ()
    if a.panels:
        panel_names = ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")
        prefs += [f"{p}__{j}" for p in panel_names for j in (0, 1)]
    rbs, ebs, ybs, v5_preds = [], [], [], []
    seg_meta = {}
    for pref in prefs:
        seg = segs[pref]
        X = np.asarray(Z[pref + "__X"], dtype=np.float32)
        rawn = np.asarray(Z[pref + "__rawn"], dtype=np.float32)
        y = np.asarray(Z[pref + "__y"], dtype=np.float32)
        zb = np.asarray(Z[pref + "__zbase"], dtype=np.float32)
        can = system.canonical_byte_logits_from_segment(seg)
        extl = system.external_logits_for_segment(seg)
        res = system.score_segment(seg, X, y, zb, rawn=rawn, canonical_logits=can, external_logits=extl)
        pred = np.asarray(res["bit_logits"], dtype=np.float32).reshape(-1)
        rb, eb, yb = pack_expert_bits_for_self(res["extras"], y, pred, len(seg))
        rbs.append(rb[0]); ebs.append(eb[0]); ybs.append(yb[0]); v5_preds.append(pred)
        seg_meta[pref] = {"v5_bpb": float(res["bpb"]), "T_bytes": len(seg), "E": int(eb.shape[1])}
        print("BASE", pref, json.dumps(seg_meta[pref]), "sec", round(time.monotonic() - t0, 1), flush=True)
    rb_b = torch.from_numpy(np.stack(rbs)).to(a.device)
    eb_b = torch.from_numpy(np.stack(ebs)).to(a.device)
    yb_b = torch.from_numpy(np.stack(ybs)).to(a.device)
    with torch.no_grad():
        out, info = ext.forward_bits(rb_b, eb_b, yb_b, use_persistent=True)
    out = out.detach().cpu().numpy()
    report = {"status": "SELF_V6_CKPT_EVAL", "checkpoint": a.checkpoint,
              "panels_opened": bool(a.panels), "gate": float(ext.self_gate.detach()),
              "segments": {}, "elapsed": None}
    for i, pref in enumerate(prefs):
        v6 = bpb_t(torch.from_numpy(out[i]), torch.from_numpy(ybs[i]))
        rec = dict(seg_meta[pref]); rec["v6_bpb"] = v6
        report["segments"][pref] = rec
        print("V6", pref, round(v6, 6), "delta", round(rec["v5_bpb"] - v6, 6), flush=True)
    cal5 = [report["segments"][f"train_calib__{j}"]["v5_bpb"] for j in range(4)]
    cal6 = [report["segments"][f"train_calib__{j}"]["v6_bpb"] for j in range(4)]
    report["calib_v5_mean"] = float(np.mean(cal5))
    report["calib_v6_mean"] = float(np.mean(cal6))
    if a.panels:
        report["panels"] = {}
        for p in panel_names:
            report["panels"][p] = {
                "v5": float(np.mean([report["segments"][f"{p}__{j}"]["v5_bpb"] for j in (0, 1)])),
                "v6": float(np.mean([report["segments"][f"{p}__{j}"]["v6_bpb"] for j in (0, 1)])),
            }
    report["elapsed"] = time.monotonic() - t0
    print("SUMMARY", json.dumps({k: v for k, v in report.items() if k != "segments"}), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
