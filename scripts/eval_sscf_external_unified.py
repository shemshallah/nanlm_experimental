"""Final panel evaluation for the promoted unified external-byte hybrid."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from binarylm.sscf_external_unified import (
    SSCFUnifiedExternalByteSystem,
    external_view_specs,
)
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
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--external-weights-dir", default="")
    ap.add_argument("--precomputed-cache", default="",
                    help="optional npz of cached <prefix>_can/_nt/_by logits for offline checks")
    ap.add_argument("--assert-metrics", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sysm = SSCFUnifiedExternalByteSystem(
        a.checkpoint, base_checkpoint=a.base_ckpt, device=device, verbose=True,
        cache_dir=a.cache_dir or None, load_external=not bool(a.precomputed_cache),
        external_weights_dir=a.external_weights_dir or None)
    segs = build_standard_segments(a.train, a.wiki_valid, a.dev_file)
    bundle = np.load(a.m2_data, allow_pickle=False)
    cache = np.load(a.precomputed_cache) if a.precomputed_cache else None

    seg_bpb = {}
    for pref in ALL_PREFIXES:
        seg = segs[pref]
        X = np.asarray(bundle[pref + "__X"], dtype=np.float32)
        y = np.asarray(bundle[pref + "__y"], dtype=np.float32)
        zbase = np.asarray(bundle[pref + "__zbase"], dtype=np.float32)
        rawn = np.asarray(bundle[pref + "__rawn"], dtype=np.float32)
        can_log = ext_log = None
        if cache is not None:
            can_log = cache[f"{pref}_can"].astype(np.float32)
            ext_log = {}
            for e in external_view_specs(sysm.external_config):
                eid = e["id"]
                key = f"{pref}_{eid}"
                if key not in cache:
                    if eid.startswith("notokenlm"):
                        key = f"{pref}_nt"
                    elif eid.startswith("bytelm"):
                        key = f"{pref}_by"
                ext_log[eid] = cache[key].astype(np.float32)
        res = sysm.score_segment(seg, X, y, zbase, rawn=rawn,
                                 canonical_logits=can_log, external_logits=ext_log)
        seg_bpb[pref] = float(res["bpb"])
        print("SEG", pref, round(seg_bpb[pref], 9), flush=True)

    panels = {p: float(np.mean([seg_bpb[f"{p}__0"], seg_bpb[f"{p}__1"]])) for p in PANELS}
    report = {
        "status": "EXTERNAL_UNIFIED_PANEL_DONE",
        "format": sysm.FORMAT,
        "total_params": sysm.param_count(),
        "canonical_params": sysm.canonical_param_count(),
        "external_params": sysm.external_param_count(),
        "external_config": sysm.external_config,
        "panel_bpb": panels,
        "panel_bpb_segments": {k: v for k, v in seg_bpb.items() if not k.startswith("train_calib")},
        "calib_bpb": {k: seg_bpb[k] for k in CALIB},
        "calib_mean_bpb": float(np.mean([seg_bpb[k] for k in CALIB])),
        "checkpoint": str(a.checkpoint),
        "precomputed_cache": str(a.precomputed_cache) if a.precomputed_cache else None,
    }
    (out_dir / "external_unified_panel_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("EXTERNAL_UNIFIED_PANELS", json.dumps(panels), flush=True)
    if a.assert_metrics:
        expected = sysm.checkpoint_meta.get("metrics", {}).get("panel_bpb") or {}
        bad = {k: (panels[k], expected[k]) for k in panels
               if k in expected and abs(panels[k] - expected[k]) > 1e-3}
        if bad:
            raise AssertionError(f"panel metric mismatch: {bad}")
        print("ASSERT_METRICS_PASS", flush=True)


if __name__ == "__main__":
    main()
