#!/usr/bin/env python3
"""Temporary: evaluate several stream-context configurations with one model load."""
import json, time, sys
import numpy as np, torch
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
from binarylm.sscf_joint_diff import JointBitHead
from binarylm.sscf_unified import normalize_backbone_stream_context_config
import scripts.train_unified_joint_1h as JT

CKPT = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/data/ckpt/sscf_unified_stream_best/sscf_unified_external_byte_joint_best.pt"
WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"
T = 2048
CONFIGS = json.loads(sys.argv[2]) if len(sys.argv) > 2 else [
    {"name": "align_only", "cfg": {"enabled": True, "full_byte_alignment": True}},
]
system = SSCFUnifiedExternalByteSystem(CKPT, device="cuda", verbose=False, load_external=True)
head = JointBitHead(system.external_config, system.portable_static_config).cuda().eval()
cfg = system.external_config
nt_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "notokenlm"]
bytm_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "bytelm_local64"]
static_window = int(system.portable_static_config.get("local_window", 64))
ext_keys = sorted([str(v["id"]) for v in external_view_specs(cfg)])
fusion_keys = sorted([str(fe.get("name", "wb")) for fe in (cfg.get("fusion_experts") or [])])
n_slots = 2 + len(ext_keys) + len(fusion_keys)
raw = np.memmap(WIKI, mode="r", dtype=np.uint8)
calib = np.stack([np.asarray(raw[17_500_000 + j * T:17_500_000 + (j + 1) * T], dtype=np.uint8).copy() for j in range(4)])
calib_seg = torch.from_numpy(calib.astype(np.int64)).cuda()
ext_graph = JT.ExtEvalStatefulGraph(system.self_extension, batch=4, n_experts=n_slots, chunk=256)
for c in CONFIGS:
    system.backbone_stream_context = normalize_backbone_stream_context_config(c["cfg"])
    t0 = time.monotonic()
    ev = JT.evaluate_unified(system, head, ext_graph, calib_seg, nt_views, bytm_views, static_window, n_slots)
    print("RESULT", c.get("name", ""), json.dumps(ev), "sec", round(time.monotonic() - t0, 1), flush=True)
