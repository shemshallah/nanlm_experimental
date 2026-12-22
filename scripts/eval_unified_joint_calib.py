#!/usr/bin/env python3
"""Fast GPU evaluation of a unified external-byte checkpoint on train_calib__0..3 only.

Uses all configured NoTokenLM views, both bytelm decoder windows, the trained
bit-head values stored in checkpoint config, and a CUDA-graphed stateful
self-extension pass over the full 2048-byte calibration segments.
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
    ap.add_argument("--wiki-train", default="/home/ubuntu/data/v3data/wiki.train.raw")
    ap.add_argument("--cal-offset", type=int, default=17_500_000)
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
    fusion_keys = sorted([str(fe.get("name", "wb")) for fe in (cfg.get("fusion_experts") or [])])
    if not fusion_keys:
        from binarylm.sscf_external_unified import _fusion_experts_from_config
        fusion_keys = sorted([str(fe.get("name", "wb")) for fe in _fusion_experts_from_config(cfg)])
    n_slots = 2 + len(ext_keys) + len(fusion_keys)
    raw = np.memmap(a.wiki_train, mode="r", dtype=np.uint8)
    T = int(a.segment_bytes)
    calib = np.stack([np.asarray(raw[a.cal_offset + j * T:a.cal_offset + (j + 1) * T], dtype=np.uint8).copy()
                      for j in range(4)])
    calib_seg = torch.from_numpy(calib.astype(np.int64)).cuda()
    ext_graph = JT.ExtEvalStatefulGraph(system.self_extension, batch=4, n_experts=n_slots, chunk=256)
    print("EVAL_GRAPH_READY", round(time.monotonic() - t0, 2), flush=True)
    ev = JT.evaluate_unified(system, head, ext_graph, calib_seg, nt_views, bytm_views, static_window, n_slots)
    ev["checkpoint"] = a.checkpoint
    ev["elapsed_sec"] = time.monotonic() - t0
    print("EVAL", json.dumps(ev), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(ev, indent=2) + "\n")


if __name__ == "__main__":
    main()
