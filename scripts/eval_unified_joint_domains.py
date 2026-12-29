#!/usr/bin/env python3
"""Evaluate a unified joint checkpoint on held-out general/coding domains (reporting only).

Uses the same exact portable path as training/eval-calib: all configured
NoTokenLM views, dual bytelm decoder views, trained bit-head config and a
CUDA-graphed stateful self-extension over each 2048-byte segment.  Official
2KB panels are never opened by this script; these are held-out general-domain
valid files used for post-training reporting.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
from binarylm.sscf_joint_diff import JointBitHead
import scripts.train_unified_joint_1h as JT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--valid-dir", default="/home/ubuntu/data/public_mix_valid")
    ap.add_argument("--domains", default="code,fineweb_edu,finemath,openwebmath,ultrachat")
    ap.add_argument("--segments-per-domain", type=int, default=4)
    ap.add_argument("--segment-bytes", type=int, default=2048)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.monotonic()
    system = SSCFUnifiedExternalByteSystem(a.checkpoint, device="cuda", verbose=True, load_external=True)
    head = JointBitHead(system.external_config, system.portable_static_config).cuda().eval()
    cfg = system.external_config
    nt_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "notokenlm"]
    bytm_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "bytelm_local64"]
    static_window = int(system.portable_static_config.get("local_window", 64))
    ext_keys = sorted([str(v["id"]) for v in external_view_specs(cfg)])
    from binarylm.sscf_external_unified import _fusion_experts_from_config
    fusion_keys = sorted([str(fe.get("name", "wb")) for fe in _fusion_experts_from_config(cfg)])
    n_slots = 2 + len(ext_keys) + len(fusion_keys)
    ext_graph = JT.ExtEvalStatefulGraph(system.self_extension, batch=4, n_experts=n_slots, chunk=256)
    T = int(a.segment_bytes)
    report = {"status": "UNIFIED_JOINT_GENERAL_EVAL", "checkpoint": a.checkpoint,
              "domains": {}, "segments_per_domain": a.segments_per_domain,
              "segment_bytes": T, "elapsed": None}
    for dom in [d.strip() for d in a.domains.split(",") if d.strip()]:
        fp = Path(a.valid_dir) / f"valid_{dom}.raw"
        if not fp.exists():
            print("SKIP_MISSING", fp, flush=True); continue
        raw = np.fromfile(fp, dtype=np.uint8)
        if len(raw) < T:
            print("SKIP_SHORT", fp, len(raw), flush=True); continue
        offs = np.unique(np.linspace(0, len(raw) - T, int(a.segments_per_domain), dtype=np.int64))
        # evaluate in batches of 4; pad by repeating last segment if needed
        per_r, per_e = [], []
        for s in range(0, len(offs), 4):
            batch_offs = list(offs[s:s + 4])
            while len(batch_offs) < 4:
                batch_offs.append(batch_offs[-1])
            segs = np.stack([raw[int(o):int(o) + T].copy() for o in batch_offs])
            seg_t = torch.from_numpy(segs.astype(np.int64)).cuda()
            ev = JT.evaluate_unified(system, head, ext_graph, seg_t, nt_views, bytm_views,
                                     static_window, n_slots)
            take = min(4, len(offs) - s)
            per_r.extend(ev["router_segments"][:take])
            per_e.extend(ev["extension_segments"][:take])
        rec = {"n": len(per_r), "router_bpb": float(np.mean(per_r)),
               "extension_bpb": float(np.mean(per_e)), "router_segments": per_r,
               "extension_segments": per_e}
        report["domains"][dom] = rec
        print("DOMAIN", dom, json.dumps({k: v for k, v in rec.items() if not isinstance(v, list)}), flush=True)
    if report["domains"]:
        report["mean_router_bpb"] = float(np.mean([r["router_bpb"] for r in report["domains"].values()]))
        report["mean_extension_bpb"] = float(np.mean([r["extension_bpb"] for r in report["domains"].values()]))
    report["elapsed"] = time.monotonic() - t0
    print("SUMMARY", json.dumps({k: v for k, v in report.items() if k != "domains"}), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
