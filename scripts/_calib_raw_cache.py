#!/usr/bin/env python3
"""Temporary: cache raw calib expert logits + retrieval pack under a stream config."""
import argparse, json, time
import numpy as np, torch
from pathlib import Path
from binarylm.sscf_external_unified import SSCFUnifiedExternalByteSystem, external_view_specs
from binarylm.sscf_unified import normalize_backbone_stream_context_config

CKPT = "/home/ubuntu/data/ckpt/sscf_unified_stream_best/sscf_unified_external_byte_joint_best.pt"
WIKI = "/home/ubuntu/data/v3data/wiki.train.raw"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=CKPT)
    ap.add_argument("--stream-cfg", default='{"enabled":true,"full_byte_alignment":true}')
    ap.add_argument("--out", default="/home/ubuntu/data/calib_raw_cache.pt")
    a = ap.parse_args()
    t0 = time.monotonic()
    system = SSCFUnifiedExternalByteSystem(a.checkpoint, device="cuda", verbose=False, load_external=True)
    bsc = normalize_backbone_stream_context_config(json.loads(a.stream_cfg))
    system.backbone_stream_context = bsc
    cfg = system.external_config
    nt_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "notokenlm"]
    bytm_views = [dict(v) for v in external_view_specs(cfg) if v.get("kind") == "bytelm_local64"]
    static_window = int(system.portable_static_config.get("local_window", 64))
    extra_views = getattr(system, "extra_router_views", None) or []
    raw = np.memmap(WIKI, mode="r", dtype=np.uint8)
    T = 2048
    seg_np = np.stack([np.asarray(raw[17_500_000 + j * T:17_500_000 + (j + 1) * T], dtype=np.uint8).copy() for j in range(4)])
    seg_t = torch.from_numpy(seg_np.astype(np.int64)).cuda()
    can_logits, nt_map, dual_all, extra_map = system.stream_backbone_logits(
        seg_t, nt_views, bytm_views, static_window, extra_views=extra_views)
    pack = (system.corpus_memory.scan_stream(seg_np, use_cache=False)
            if bsc.get("full_stream_retrieval", False) else system.corpus_memory.scan(seg_np, use_cache=False))
    out = {
        "stream_cfg": bsc,
        "static_window": static_window,
        "seg_np": torch.from_numpy(seg_np),
        "can_logits": can_logits.detach().cpu().half(),
        "nt_logits": {k: v.detach().cpu().half() for k, v in nt_map.items()},
        "dual_logits": {str(k): v.detach().cpu().half() for k, v in dual_all.items()},
        "extra_logits": {k: v.detach().cpu().half() for k, v in extra_map.items()},
        "ctx_bits": torch.from_numpy(np.asarray(pack[0], dtype=np.float16)),
        "ctx_meta": torch.from_numpy(np.asarray(pack[1], dtype=np.int32)),
        "word_bits": torch.from_numpy(np.asarray(pack[2], dtype=np.float16)),
        "word_meta": torch.from_numpy(np.asarray(pack[3], dtype=np.int32)),
    }
    torch.save(out, a.out)
    print("SAVED", a.out, "sec", round(time.monotonic() - t0, 1), "shapes",
          tuple(can_logits.shape), {k: tuple(v.shape) for k, v in nt_map.items()},
          {k: tuple(v.shape) for k, v in dual_all.items()}, flush=True)


if __name__ == "__main__":
    main()
