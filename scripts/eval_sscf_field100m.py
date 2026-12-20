"""Final unified four-panel evaluation for the OctoField-100M candidate.

Only run after train-only holdout selection.  The canonical M3 feature bundle
and router are unchanged; the field ensemble's causal bit logits replace
the canonical wiki-bit expert.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from binarylm.sscf_field100m_unified import (
    SSCFUnifiedField100MSystem,
    make_unified_field100m_checkpoint,
)
from binarylm.sscf_unified import build_standard_segments

PANELS = ("wiki_valid_clean", "wiki_valid_noise", "dev_clean", "dev_noise")
CALIB = tuple(f"train_calib__{j}" for j in range(4))
ALL_PREFIXES = CALIB + tuple(f"{p}__{j}" for p in PANELS for j in (0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field-checkpoint", required=True)
    ap.add_argument("--source-unified", required=True)
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--wiki-valid", required=True)
    ap.add_argument("--dev-file", required=True)
    ap.add_argument("--m2-data", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ensemble-mode", choices=("geom", "prob"), default="geom")
    ap.add_argument("--write-unified", default="")
    ap.add_argument("--unified-metrics", default="")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    unified_path = Path(a.write_unified) if a.write_unified else (out_dir / "sscf_unified_field100m.pt")
    metrics = json.loads(Path(a.unified_metrics).read_text()) if a.unified_metrics else {}
    ckpt = make_unified_field100m_checkpoint(
        a.field_checkpoint, a.source_unified, unified_path,
        ensemble_mode=a.ensemble_mode,
        metrics=metrics,
        meta={
            "train_report": str(Path(a.field_checkpoint).with_name("field100m_train_report.json")),
            "base_checkpoint": str(a.base_ckpt),
        },
    )
    print("UNIFIED_CHECKPOINT", unified_path, "format", ckpt["format"],
          "bytes", Path(unified_path).stat().st_size, flush=True)
    sysm = SSCFUnifiedField100MSystem(
        unified_path, base_checkpoint=a.base_ckpt, device=device, verbose=True
    )
    segs = build_standard_segments(a.train, a.wiki_valid, a.dev_file)
    bundle = np.load(a.m2_data, allow_pickle=False)
    seg_bpb = {}
    panel = {}
    for pref in ALL_PREFIXES:
        X = np.asarray(bundle[pref + "__X"], dtype=np.float32)
        y = np.asarray(bundle[pref + "__y"], dtype=np.float64)
        zbase = np.asarray(bundle[pref + "__zbase"], dtype=np.float32)
        rawn = np.asarray(bundle[pref + "__rawn"], dtype=np.float32)
        ex = bundle[pref + "__ex"] if pref + "__ex" in bundle else None
        rss = bundle[pref + "__rss"] if pref + "__rss" in bundle else None
        res = sysm.score_segment(
            segs[pref], X, y, zbase, rawn=rawn, ex=ex, rss=rss,
            use_wiki_expert=True,
        )
        seg_bpb[pref] = float(res["bpb"])
        print("SEG", pref, round(seg_bpb[pref], 9), flush=True)
    for p in PANELS:
        panel[p] = float(np.mean([seg_bpb[f"{p}__0"], seg_bpb[f"{p}__1"]]))
    calib_mean = float(np.mean([seg_bpb[k] for k in CALIB]))
    report = {
        "status": "FIELD100M_PANEL_DONE",
        "ensemble_mode": a.ensemble_mode,
        "total_params": sysm.param_count(),
        "panel_bpb": panel,
        "panel_bpb_segments": {k: v for k, v in seg_bpb.items() if not k.startswith("train_calib")},
        "calib_bpb": {k: seg_bpb[k] for k in CALIB},
        "calib_mean_bpb": calib_mean,
        "unified_checkpoint": str(unified_path),
    }
    (out_dir / "field100m_panel_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("FIELD100M_PANELS", json.dumps(panel), flush=True)


if __name__ == "__main__":
    main()
