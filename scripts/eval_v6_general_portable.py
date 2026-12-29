#!/usr/bin/env python3
"""Held-out general/coding domain evaluation of the M3-free portable v5/v6 path.

Evaluates the unified checkpoint on valid_*.raw files from public_mix using the
portable syn20 static-warm surrogate (no M3 cached features required), reporting
per-domain BPB for the v5 portable router and the v6 self-extension.
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem
from binarylm.sscf_self_v6 import SelfExtension, pack_expert_bits_for_self


def bpb_t(out, y):
    return float(F.binary_cross_entropy_with_logits(out, y).item() / math.log(2.0) * 8.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--valid-dir", required=True)
    ap.add_argument("--extension", default="", help="optional extension payload override")
    ap.add_argument("--domains", default="code,fineweb,fineweb_edu,finemath,openwebmath,ultrachat")
    ap.add_argument("--segments-per-domain", type=int, default=8)
    ap.add_argument("--segment-bytes", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--static-warm-proxy", default="syn20")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-cache", default="")
    ap.add_argument("--load-cache", default="", help="evaluate extension from a previously saved portable bit cache")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.monotonic()
    system = SSCFUnifiedExternalByteSystem(
        a.checkpoint, base_checkpoint=None, device=a.device, verbose=True,
        load_external=True, external_weights_dir=None)
    raw_ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False) if isinstance(a.checkpoint, str) else a.checkpoint
    if a.extension:
        payload = torch.load(a.extension, map_location="cpu", weights_only=False)
        if "state_dict" not in payload and "weights" in payload:
            payload = payload["weights"]["self_extension"]
    else:
        payload = ((raw_ck.get("weights") or {}).get("self_extension"))
    if payload is None:
        raise SystemExit("no extension payload found (embedded or --extension)")
    ext = SelfExtension.from_payload(payload).to(a.device).eval()
    system.set_self_extension(None)

    domains = [d.strip() for d in a.domains.split(",") if d.strip()]
    T = int(a.segment_bytes)
    segs = []; seg_domains = []; base_rbs = []; base_ebs = []; base_ybs = []; v5_preds = []
    if a.load_cache:
        Z = np.load(a.load_cache, allow_pickle=False)
        base_rbs = [Z["router_bits"][i] for i in range(Z["router_bits"].shape[0])]
        base_ebs = [Z["expert_bits"][i] for i in range(Z["expert_bits"].shape[0])]
        base_ybs = [Z["y_bits"][i] for i in range(Z["y_bits"].shape[0])]
        seg_domains = [str(x) for x in Z["domains"]]
        v5_preds = [Z["router_bits"][i].reshape(-1) for i in range(Z["router_bits"].shape[0])]
        if not a.save_cache:
            pass
        print("LOADED_CACHE", len(seg_domains), "segments", flush=True)
    for dom in ([] if a.load_cache else domains):
        fp = Path(a.valid_dir) / f"valid_{dom}.raw"
        if not fp.exists():
            raise FileNotFoundError(fp)
        raw = np.memmap(fp, mode="r", dtype=np.uint8)
        n = int(a.segments_per_domain)
        max_start = len(raw) - T
        if max_start < 0:
            raise ValueError(f"{fp} shorter than {T} bytes")
        offsets = np.unique(np.linspace(0, max_start, num=n, dtype=np.int64))
        for k, off in enumerate(offsets):
            seg = np.asarray(raw[int(off):int(off) + T], dtype=np.uint8).copy()
            y = np.unpackbits(seg).astype(np.float32)
            with torch.no_grad():
                can = system.canonical_byte_logits_from_segment(seg)
                extl = system.external_logits_for_segment(seg)
            pred, extras = system.compute_portable_bits_and_pred(
                seg, y, canonical_logits=can, external_logits=extl,
                static_warm_proxy=a.static_warm_proxy)
            pred = np.asarray(pred, dtype=np.float32).reshape(-1)
            rb, eb, yb = pack_expert_bits_for_self(extras, y, pred, T)
            base_rbs.append(rb[0]); base_ebs.append(eb[0]); base_ybs.append(yb[0])
            v5_preds.append(pred); seg_domains.append(dom)
            print("BASE", dom, k, "offset", int(off), "sec", round(time.monotonic() - t0, 1), flush=True)
        if a.save_cache:
            # checkpoint partial cache after each domain so a timeout cannot lose work
            np.savez_compressed(a.save_cache, router_bits=np.stack(base_rbs),
                                expert_bits=np.stack(base_ebs), y_bits=np.stack(base_ybs),
                                domains=np.asarray(seg_domains))
    rb = torch.from_numpy(np.stack(base_rbs)).to(a.device)
    eb = torch.from_numpy(np.stack(base_ebs)).to(a.device)
    yb = torch.from_numpy(np.stack(base_ybs)).to(a.device)
    v6_out = []
    bs = int(a.batch_size)
    with torch.no_grad():
        for s in range(0, rb.shape[0], bs):
            out, _ = ext.forward_bits(rb[s:s + bs], eb[s:s + bs], yb[s:s + bs], use_persistent=True)
            v6_out.append(out.detach().cpu())
    v6_out = torch.cat(v6_out, 0)
    yb_cpu = torch.from_numpy(np.stack(base_ybs))
    v6_vals = []; v5_vals = []
    for i in range(rb.shape[0]):
        v6_vals.append(bpb_t(v6_out[i], yb_cpu[i]))
        v5_vals.append(bpb_t(torch.from_numpy(v5_preds[i]).reshape(T, 8), yb_cpu[i]))
    report = {"status": "V6_GENERAL_PORTABLE_EVAL", "checkpoint": a.checkpoint,
              "portable_static_warm_proxy": a.static_warm_proxy, "gate": float(ext.self_gate.detach()),
              "segments_per_domain": int(a.segments_per_domain), "segment_bytes": T,
              "domains": {}, "elapsed": None}
    for dom in domains:
        idx = [i for i, d in enumerate(seg_domains) if d == dom]
        report["domains"][dom] = {
            "n_segments": len(idx),
            "v5_portable_bpb": float(np.mean([v5_vals[i] for i in idx])),
            "v6_portable_bpb": float(np.mean([v6_vals[i] for i in idx])),
            "delta": float(np.mean([v5_vals[i] - v6_vals[i] for i in idx])),
        }
    report["mean_v5_portable_bpb"] = float(np.mean(v5_vals))
    report["mean_v6_portable_bpb"] = float(np.mean(v6_vals))
    report["elapsed"] = time.monotonic() - t0
    print("SUMMARY", json.dumps({k: v for k, v in report.items() if k != "domains"}), flush=True)
    for dom, rec in report["domains"].items():
        print("DOMAIN", dom, json.dumps(rec), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
