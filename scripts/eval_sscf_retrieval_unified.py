"""Final panel evaluation for the promoted unified retrieval-memory hybrid."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from binarylm.sscf_retrieval_unified import SSCFUnifiedRetrievalMemorySystem
from binarylm.sscf_unified import build_standard_segments

PANELS = ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")
CALIB = tuple(f"train_calib__{j}" for j in range(4))
ALL_PREFIXES = CALIB + tuple(f"{p}__{j}" for p in PANELS for j in (0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--wiki-valid", required=True)
    ap.add_argument("--dev-file", required=True)
    ap.add_argument("--m2-data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--index", default="")
    a = ap.parse_args()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sysm = SSCFUnifiedRetrievalMemorySystem(
        a.checkpoint, base_checkpoint=a.base_ckpt, device=device, verbose=True,
        index_path=a.index or None, train_path=a.train,
    )
    segs = build_standard_segments(a.train, a.wiki_valid, a.dev_file)
    bundle = np.load(a.m2_data, allow_pickle=False)
    seg_bpb = {}
    for pref in ALL_PREFIXES:
        X = np.asarray(bundle[pref + "__X"], dtype=np.float32)
        y = np.asarray(bundle[pref + "__y"], dtype=np.float64)
        zbase = np.asarray(bundle[pref + "__zbase"], dtype=np.float32)
        rawn = np.asarray(bundle[pref + "__rawn"], dtype=np.float32)
        ex = bundle[pref + "__ex"] if pref + "__ex" in bundle else None
        rss = bundle[pref + "__rss"] if pref + "__rss" in bundle else None
        res = sysm.score_segment(segs[pref], X, y, zbase, rawn=rawn, ex=ex, rss=rss,
                                 use_wiki_expert=True)
        seg_bpb[pref] = float(res["bpb"])
        print("SEG", pref, round(seg_bpb[pref], 9), flush=True)
    panels = {p: float(np.mean([seg_bpb[f"{p}__0"], seg_bpb[f"{p}__1"]])) for p in PANELS}
    report = {
        "status": "RETRIEVAL_UNIFIED_PANEL_DONE",
        "total_params": sysm.param_count(),
        "retrieval_config": sysm.retrieval_config,
        "panel_bpb": panels,
        "panel_bpb_segments": {k: v for k, v in seg_bpb.items() if not k.startswith("train_calib")},
        "calib_bpb": {k: seg_bpb[k] for k in CALIB},
        "calib_mean_bpb": float(np.mean([seg_bpb[k] for k in CALIB])),
        "checkpoint": str(a.checkpoint),
    }
    (out_dir / "retrieval_unified_panel_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("RETRIEVAL_UNIFIED_PANELS", json.dumps(panels), flush=True)


if __name__ == "__main__":
    main()
